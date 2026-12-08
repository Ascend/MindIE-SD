#!/usr/bin/env bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
set -euo pipefail

usage() {
    echo "Usage: bash $0 --device-id N [--dtype all|fp16|mixed] [--stage all|build|repro|bsnd-accuracy|sparse-repro|accuracy|perf] [--resume RUN_DIR]"
    echo "Uses the committed checkout, an isolated venv, and the supplied process-visible NPU ordinal."
}
die() { echo "ERROR: $*" >&2; exit 1; }

device= stage=all dtype=all resume=
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --device-id|--dtype|--stage|--resume)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 requires a value"
            case "$1" in
                --device-id) device=$2 ;;
                --dtype) dtype=$2 ;;
                --stage) stage=$2 ;;
                --resume) resume=$2 ;;
            esac
            shift 2 ;;
        *) die "Unknown argument: $1" ;;
    esac
done
[[ "$device" =~ ^[0-9]+$ ]] || die "Pass --device-id with the allocated visible logical ordinal"
case "$stage" in all|build|repro|bsnd-accuracy|sparse-repro|accuracy|perf) ;; *) die "Invalid stage: $stage" ;; esac
case "$dtype" in all|fp16|mixed) ;; *) die "Invalid dtype: $dtype" ;; esac

repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify HEAD)
if [[ -n "$resume" ]]; then
    run=$(cd "$resume" && pwd)
    [[ "$stage" != build ]] || die "Use a fresh directory for a build"
    [[ -f "$run/commit.txt" && "$(cat "$run/commit.txt")" == "$rev" ]] || die "Run and checkout commits differ"
else
    run=$(mktemp -d "${TMPDIR:-/tmp}/adabsa-v2.XXXXXXXX")
    run=$(cd "$run" && pwd)
    printf '%s\n' "$rev" > "$run/commit.txt"
fi
echo "RUN_DIR=$run"
mkdir -p "$run/evidence"
logs=$(mktemp -d "$run/evidence/attempt.XXXXXXXX")
echo "EVIDENCE=$logs"
printf 'step\texit_code\n' > "$logs/steps.tsv"
archive_evidence() {
    local rc=$? archive="$run/adabsa-evidence-${logs##*/}.tar.gz"
    local files=(commit.txt evidence)
    [[ ! -f "$run/wheel.sha256" ]] || files+=(wheel.sha256)
    printf '%s\n' "$rc" > "$logs/exit-code.txt"
    tar -czf "$archive" -C "$run" "${files[@]}" || exit 1
    echo "Evidence archive: $archive (exit=$rc)"
    exit "$rc"
}
trap archive_evidence EXIT
step() {
    local label=$1 rc=0
    shift
    "$@" 2>&1 | tee "$logs/$label.log" || rc=$?
    printf '%s\t%d\n' "$label" "$rc" >> "$logs/steps.tsv"
    return "$rc"
}
src="$run/src"
export MINDIE_TEST_DEVICE_ID="$device"
export MINDIE_TEST_MODE=NPU
cd "$run"
if [[ -z "$resume" ]]; then
    mkdir -p "$src" wheels runtime
    git -C "$repo" archive "$rev" | tar -xf - -C "$src"
    # Pytest inserts the package root into sys.path. Keep test files outside the build tree.
    cp -R "$src/tests" runtime/
    [[ -f runtime/tests/ops/plugin/run_adabsa_v2_validation.sh ]] || die "This commit does not contain the validation tests"
    step venv python3 -m venv --system-site-packages "$run/venv"
fi
source "$run/venv/bin/activate"
py="$run/venv/bin/python"
# Use the wheel from this venv ahead of external Python packages, while retaining CANN's Python modules.
export PYTHONPATH="$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')${PYTHONPATH:+:$PYTHONPATH}"

step device "$py" - "$device" <<'PY'
import os, sys, torch, torch_npu
npu, device = torch_npu.npu, int(sys.argv[1])
if not npu.is_available() or device >= npu.device_count():
    raise SystemExit(f"Assigned visible NPU {device} is unavailable")
npu.set_device(device)
name, soc = npu.get_device_name(device), npu.get_soc_version()
if npu.current_device() != device or not (220 <= soc <= 225 or 250 <= soc <= 256):
    raise SystemExit(f"Expected selected 910B/910C ordinal {device}; got {name}, SoC {soc}")
print("device", device, name, soc, "visibility", os.getenv("ASCEND_RT_VISIBLE_DEVICES"))
print("python", sys.version, "torch", torch.__version__, "torch_npu", torch_npu.__version__)
PY
for toolkit in "${ASCEND_TOOLKIT_HOME:-}" "${ASCEND_HOME_PATH:-}" /usr/local/Ascend/ascend-toolkit/latest; do
    [[ -d "$toolkit" ]] || continue
    for version in "$toolkit/version.info" "$toolkit/$(uname -m)-linux/ascend_toolkit_install.info"; do
        if [[ -r "$version" ]]; then cp "$version" "$logs/cann-version.txt"; break 2; fi
    done
done
if command -v npu-smi >/dev/null; then npu-smi info > "$logs/npu-smi.txt" 2>&1 || true; fi

check_registration_source() {
    "$py" - "$src" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for file in (root/'build/compile_commands_ascendc.json', root/'build/build/compile_commands.json', root/'compile_commands.json'):
    if file.is_file():
        paths = [row["file"] for row in json.loads(file.read_text()) if Path(row["file"]).name == "ada_block_sparse_attention_register.cpp"]
        print("compilation database:", file, "registration TU:", paths)
        sys.exit(0 if paths else 1)
sys.exit("No compile_commands.json captured")
PY
}
if [[ -z "$resume" ]]; then
    build_wheel() (
        cd "$src" || exit 1
        unset MINDIESD_SKIP_OPS_BUILD SKIP_ALL_OPS_PLUGIN_BUILD MINDIESD_WHEEL_MODE
        "$py" setup.py bdist_wheel --dist-dir "$run/wheels"
    )
    build_rc=0
    step build build_wheel || build_rc=$?
    step registration-source check_registration_source || echo "Registration source diagnostic recorded; see first-call.log after installation."
    ((build_rc == 0)) || exit "$build_rc"
    shopt -s nullglob
    wheels=(wheels/mindiesd-*.whl)
    [[ ${#wheels[@]} == 1 ]] || die "Expected exactly one newly built wheel"
    sha256sum "${wheels[0]}" > wheel.sha256
    step install "$py" -m pip install --no-deps --force-reinstall "${wheels[0]}"
    touch install.ok
else
    [[ -f install.ok ]] || die "The previous run did not complete installation"
    sha256sum -c wheel.sha256
fi
# An older third-party operator vendor must not satisfy the runtime checks.
unset ASCEND_CUSTOM_OPP_PATH
cd "$run/runtime"
step wheel-origin "$py" - "$run/wheel.sha256" "$run/wheel-vendor.txt" <<'PY'
import importlib.metadata, importlib.util, json, sys
from pathlib import Path
root = Path(importlib.util.find_spec("mindiesd").origin).resolve().parent
direct = json.loads(importlib.metadata.distribution("mindiesd").read_text("direct_url.json"))
sha = Path(sys.argv[1]).read_text().split()[0]
details = direct["archive_info"]
if details.get("hashes", {}).get("sha256") != sha and details.get("hash") != "sha256=" + sha:
    raise SystemExit("Installed distribution does not match the captured wheel digest")
vendor = root / "ops/vendors/aie_ascendc"
if not root.is_relative_to(Path(sys.prefix)) or not vendor.is_dir():
    raise SystemExit(f"Expected MindIE-SD and its vendor inside {sys.prefix}; found {root}")
Path(sys.argv[2]).write_text(str(vendor))
print("wheel sha256", sha, "installed package", root)
PY
# Point the pytest bootstrap at the installed OPP; the isolated runtime contains only tests.
export ASCEND_CUSTOM_OPP_PATH="$(cat "$run/wheel-vendor.txt")"

failed=0
step import "$py" - "$device" <<'PY' || failed=1
import os, sys
from pathlib import Path
import torch, torch_npu
torch_npu.npu.set_device(int(sys.argv[1]))
import mindiesd
from mindiesd.layers.register_ops import _load_mindie_ops_library
root = Path(mindiesd.__file__).resolve().parent
print("module", root, "OPP", os.environ.get("ASCEND_CUSTOM_OPP_PATH"), flush=True)
_load_mindie_ops_library()
print("entries", torch.ops.mindiesd.ada_block_sparse_attention, torch.ops.mindiesd.sparse_block_estimate, flush=True)
PY

if [[ "$stage" == repro ]]; then
    ((failed == 0)) || exit 1
    export ASCEND_LAUNCH_BLOCKING=1
    suite=tests/ops/plugin/test_ada_block_sparse_attention.py::TestAdaBsaV2BitmapAccuracy
    methods=(test_fp16_bnsd_all_empty test_fp16_bnsd_single_active_task test_fp16_bnsd_multiple_index_tiles
             test_fp16_bnsd_empty_one_token_tail test_fp16_bsnd_all_empty_tail)
    for method in "${methods[@]}"; do
        step "$method" "$py" -m pytest --test-mode=NPU -vv -s -x "${suite}::${method}" --junitxml="$logs/$method.xml"
    done
    exit 0
fi

testfile=tests/ops/plugin/test_ada_block_sparse_attention.py
if [[ "$stage" == sparse-repro ]]; then
    ((failed == 0)) || exit 1
    export ASCEND_LAUNCH_BLOCKING=1
    for suite in TestAdaBsaV2BitmapAccuracy TestAdaBsaV2IndexAccuracy; do
        step "sparse-$suite" "$py" -m pytest --test-mode=NPU -vv -s "$testfile::$suite::test_fp16_bnsd_sparse_eight_heads_8192" \
            --junitxml="$logs/sparse-$suite.xml" || failed=1
    done
    step "bitmap-repeated-rows" "$py" -m pytest --test-mode=NPU -vv -s \
        "$testfile::TestAdaBsaV2BitmapAccuracy::test_fp16_bnsd_repeated_bitmap_rows" \
        --junitxml="$logs/bitmap-repeated-rows.xml" || failed=1
    exit "$failed"
fi
if [[ "$stage" == bsnd-accuracy ]]; then
    ((failed == 0)) || exit 1
    export ASCEND_LAUNCH_BLOCKING=1
    compatibility=TestAdaBsaV2Compatibility
    nodes=("$compatibility::test_bsnd_one_head_empty_index" "$compatibility::test_legacy_8192_all_bf16_bitmap"
           "$compatibility::test_bsnd_one_head_empty_bitmap")
    for suite in TestAdaBsaV2BitmapAccuracy TestAdaBsaV2IndexAccuracy; do
        nodes+=("$suite::test_fp16_bsnd_causal" "$suite::test_mixed_bsnd_head_specific_ids"
                "$suite::test_fp16_bnsd_causal_across_index_tiles" "$suite::test_bf16_bsnd_grouped_heads_value_range"
                "$suite::test_fp16_bsnd_causal_partial_diagonal" "$suite::test_fp16_bsnd_grouped_heads_empty_head_tail")
    done
    for node in "${nodes[@]}"; do
        name="accuracy-${node//::/-}"
        step "$name" "$py" -m pytest --test-mode=NPU -vv -s "$testfile::$node" --junitxml="$logs/$name.xml" || failed=1
    done
    exit "$failed"
fi

profile=("$py" tests/ops/plugin/profile_adabsa_v2.py --device-id "$device" --seed 10)
if ! step first-call "${profile[@]}" --case legacy --path bitmap --dtype fp16 --single; then
    failed=1
    if grep -iqE 'no tiling (function|implementation)|tiling.{0,80}(not registered|unregistered)' "$logs/first-call.log"; then
        die "The actual operator launch reported missing tiling registration; see first-call.log"
    fi
fi
if [[ "$stage" == all || "$stage" == accuracy ]]; then
    collect_rc=0
    step collect "$py" -m pytest --test-mode=NPU -q --collect-only "$testfile" || collect_rc=$?
    if ((collect_rc == 0)); then
        mapfile -t nodes < <(grep -F "$testfile::" "$logs/collect.log" | grep -E '^[^ ]+::[^ ]+$')
        ((${#nodes[@]} > 0)) || die "No accuracy test nodes collected"
        for node in "${nodes[@]}"; do
            suffix=${node#*::}
            name="accuracy-${suffix//::/-}"
            step "$name" "$py" -m pytest --test-mode=NPU -q -s -ra "$node" --junitxml="$logs/$name.xml" || failed=1
        done
    else
        failed=1
    fi
    ((failed == 0)) || exit "$failed"
fi
if [[ "$stage" == all || "$stage" == perf ]]; then
    ((failed == 0)) || exit "$failed"
    step perf bash tests/ops/plugin/run_ada_block_sparse_attention_msprof_op.sh \
        --device-id "$device" --dtype "$dtype" --output-dir "$logs" || failed=1
fi
echo "Validation exit=$failed; logs: $logs"
exit "$failed"
