#!/usr/bin/env bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
set -euo pipefail

usage() {
    echo "Usage: $0 --device-id N [--dtype all|fp16|mixed] [--runs N] [--output-dir DIR]"
    echo "Profile legacy, sparse and dense cases on the allocated process-visible NPU."
    echo "Defaults: both dtypes, two passes per encoding, 100 warm-ups, one captured kernel."
}
die() { echo "ERROR: $*" >&2; exit 1; }

device= dtype=all runs=2 output_dir="${TMPDIR:-/tmp}"
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --device-id|--dtype|--runs|--output-dir)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 requires a value"
            case "$1" in
                --device-id) device=$2 ;;
                --dtype) dtype=$2 ;;
                --runs) runs=$2 ;;
                --output-dir) output_dir=$2 ;;
            esac
            shift 2 ;;
        *) die "Unknown argument: $1" ;;
    esac
done
[[ "$device" =~ ^[0-9]+$ ]] || die "Pass --device-id with the allocated visible logical ordinal"
[[ "$runs" =~ ^[1-9][0-9]*$ ]] || die "--runs must be a positive integer"
case "$dtype" in all|fp16|mixed) ;; *) die "Invalid dtype: $dtype" ;; esac
command -v msprof >/dev/null || die "msprof is required; load the CANN environment"

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
py=$(command -v python3)
profile=("$py" "$script_dir/profile_adabsa_v2.py" --device-id "$device" --seed 10)
mkdir -p "$output_dir"
logs=$(mktemp -d "$(cd "$output_dir" && pwd)/adabsa-msprof.XXXXXXXX")
echo "EVIDENCE=$logs"
step() {
    local label=$1
    shift
    "$@" 2>&1 | tee "$logs/$label.log"
}

failed=0
dtypes=("$dtype")
[[ "$dtype" != all ]] || dtypes=(fp16 mixed)
printf 'dtype\tcase\tpass\tpath\tvalidation\ttask_duration_us\n' > "$logs/msprof-times.tsv"
for dt in "${dtypes[@]}"; do
    for scenario in legacy sparse dense; do
        args=(--case "$scenario" --dtype "$dt")
        validation=sampled-accuracy-passed
        if ! step "event-$dt-$scenario" "${profile[@]}" "${args[@]}" --path both --warmup 100 --rounds 2 --iterations 20; then
            failed=1
            continue
        fi
        for ((pass = 1; pass <= runs; ++pass)); do
            paths=(bitmap index)
            ((pass % 2)) || paths=(index bitmap)
            for path in "${paths[@]}"; do
                dest="$logs/msprof/$dt/$scenario/$pass-$path"
                mkdir -p "$dest"
                name="msprof-$dt-$scenario-$pass-$path"
                if step "$name" msprof op --kernel-name=AdaBlockSparseAttention --warm-up=100 --launch-count=1 \
                    --output="$dest" "${profile[@]}" "${args[@]}" --path "$path" --single; then
                    step "duration-$dt-$scenario-$pass-$path" "$py" - "$logs/$name.log" "$dest" "$logs/msprof-times.tsv" "$dt" "$scenario" "$pass" "$path" "$validation" <<'PY' || failed=1
from pathlib import Path
import csv, math, re, sys
log, dest, output, *case = sys.argv[1:]
text = re.sub(r"\x1b\[[0-9;]*m", "", Path(log).read_text(errors="replace"))
values = re.findall(r"Task\s+Duration\s*\(us\)\s*:\s*([^\r\n]*)", text)
if not values:
    for report in Path(dest).rglob("*.csv"):
        with report.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = {re.sub(r"\s+", "", key).lower(): key for key in reader.fieldnames or ()}
            duration = fields.get("taskduration(us)")
            op_type = fields.get("optype")
            name = fields.get("kernelname") or fields.get("opname")
            if duration and (op_type or name):
                for row in reader:
                    if op_type:
                        match = row[op_type].strip().replace("_", "").lower() == "adablocksparseattention"
                    else:
                        match = re.fullmatch(r"(AdaBlockSparseAttention|ada_block_sparse_attention)(?:_.*)?", row[name].strip(), re.I)
                    if match:
                        values.append(row[duration])
if len(values) != 1 or not math.isfinite(float(values[0])) or float(values[0]) <= 0:
    sys.exit(f"Expected one positive kernel Task Duration in {log}: {values}")
with open(output, "a") as f:
    print(*case, values[0].strip(), sep="\t", file=f)
PY
                else
                    failed=1
                fi
            done
        done
    done
done
exit "$failed"
