#!/usr/bin/env bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# Fused: msprof op. Composed: msprof with complete-call NPU Events.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON="${PYTHON:-python3}"
DEVICE_ID="${DEVICE_ID:-}"
ITERATIONS=10
RUNS=""
FUSED_RUNS_950=3
FUSED_RUNS_910B=20
SEED=20261017
MSPROF_WARMUP="${MSPROF_WARMUP:-100}"
OUTPUT_DIR=""
USE_MSPROF=1
PATH_SELECTION=""
ROPE_TYPE=all
CACHE_WIDTH=all
OUTPUT_LAYOUT=all
ROTARY_DIM=all
DRY_RUN=0
MX_FORMAT=""
NORM_SELECTION=""
SHAPE_FILTER=""
SUMMARY_ARGS=()
while (($#)); do
    case "$1" in
        --mx-format)
            [[ "$#" -ge 2 && "$2" =~ ^mxfp[48]$ ]] || { echo "Expected mxfp4 or mxfp8" >&2; exit 2; }
            MX_FORMAT="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --norm-out-fp32|--no-norm-out-fp32)
            [[ -z "$NORM_SELECTION" ]] || { echo "Specify only one Norm precision selector" >&2; exit 2; }
            NORM_SELECTION="$1"; shift ;;
        --shape)
            [[ $# -ge 5 ]] || { echo "--shape requires four dimensions" >&2; exit 2; }
            SHAPE_FILTER="$2 $3 $4 $5"
            [[ "$SHAPE_FILTER" == '1 5672 168 64' || "$SHAPE_FILTER" == '1 5672 168 128' || "$SHAPE_FILTER" == '1 5672 257 128' ]] || { echo "Unsupported performance shape" >&2; exit 2; }
            shift 5 ;;
        --no-msprof) USE_MSPROF=0; shift ;;
        --device-id|--iterations|--runs|--seed|--output|--path|--rope-type|--cache-width|--output-layout|--rotary-dim)
            [[ $# -ge 2 && -n "$2" ]] || { echo "Missing value for $1" >&2; exit 2; }
            case "$1" in
                --device-id) DEVICE_ID="$2" ;;
                --iterations) ITERATIONS="$2" ;;
                --runs) RUNS="$2" ;;
                --seed) SEED="$2" ;;
                --output) OUTPUT_DIR="$2" ;;
                --path)
                    [[ -z "$PATH_SELECTION" ]] || { echo "Specify --path only once" >&2; exit 2; }
                    [[ "$2" == fused || "$2" == composed ]] || { echo "Invalid --path: $2; use fused or composed, or omit --path to run both" >&2; exit 2; }
                    PATH_SELECTION="$2" ;;
                --rope-type) ROPE_TYPE="$2" ;;
                --cache-width) CACHE_WIDTH="$2" ;;
                --output-layout) OUTPUT_LAYOUT="$2" ;;
                --rotary-dim) ROTARY_DIM="$2" ;;
            esac
            shift 2 ;;
        -h|--help)
            echo "--mx-format mxfp4|mxfp8 selects only Ascend950 BF16 SND [2304,40,128], heads 32/4/4, R=128, FP32 Norm, Q/K/V enabled."
            echo "Usage: $0 [--device-id N] [--path fused|composed] [--shape B S Htotal D] [--dry-run]"
            echo "Shapes: 1 5672 168 64 (910B/A3/950, 2 tokens per group), 1 5672 168 128, heads 56 56 56 (910B/A3/950); 1 5672 257 128, heads 1 128 128 (950 only). BF16 BSND input."
            echo "Selectors: --rope-type all|half|interleave --cache-width all|full|half --output-layout all|bsnd|bnsd --rotary-dim all|48|96|128"
            echo "Default: fused + composed. Captures per case for both paths: Ascend950=3, A3=2, 910B=20."
            echo "Fused defaults to both Norm modes. Use --norm-out-fp32 or --no-norm-out-fp32 to profile only FP32 or BF16 Norm output."
            echo "--runs N overrides captures for every selected path; --seed 20261017 --output DIR; MSPROF_WARMUP=100."
            echo "D=64 includes BSND and BNSD outputs on all three architectures. Explicit --shape selects one input geometry."
            echo "Every capture uses normal inputs and one target call; msprof performs warmup/replay."
            echo "Composed uses five Event warmups and --iterations 10 samples; --no-msprof requires --path composed."
            echo "A3 requires --device-id with the allocated Chip Logic ID. On unmasked A2/950, omitting it selects an idle NPU."
            echo "msprof op and msprof require an environment with ASCEND_RT_VISIBLE_DEVICES unset and a directly addressable allocated device."
            echo "With a visibility mask, use --path composed --no-msprof and supply --device-id (A3 Chip Logic ID, A2/950 visible ordinal)."
            echo "--dry-run previews all three architectures without device access or files."
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
KERNEL_NAME=EagleSplitNormRopeConcat
if [[ -n "$MX_FORMAT" ]]; then
    [[ "$ROPE_TYPE/$CACHE_WIDTH/$OUTPUT_LAYOUT/$ROTARY_DIM" == all/all/all/all ]] || {
        echo "MX uses fixed HALF, compact cache, SND output and R=128" >&2; exit 2;
    }
    [[ -z "$SHAPE_FILTER" && "$PATH_SELECTION" != composed && "$NORM_SELECTION" != --no-norm-out-fp32 ]] || {
        echo "MX requires fixed geometry, fused path and FP32 Norm" >&2; exit 2;
    }
    NORM_SELECTION=--norm-out-fp32
    KERNEL_NAME=EagleSplitNormRopeConcatMxQuant
fi
if [[ -n "$NORM_SELECTION" ]]; then
    [[ "$PATH_SELECTION" != composed ]] || { echo "$NORM_SELECTION applies only to the fused operator" >&2; exit 2; }
    PATH_SELECTION=fused
fi
SELECTED_PATHS=()
if [[ "$PATH_SELECTION" != composed ]]; then
    [[ "$NORM_SELECTION" == --norm-out-fp32 ]] || SELECTED_PATHS+=(fused-bf16)
    [[ "$NORM_SELECTION" == --no-norm-out-fp32 ]] || SELECTED_PATHS+=(fused-fp32)
fi
[[ "$PATH_SELECTION" == fused ]] || SELECTED_PATHS+=(composed)
[[ "$ROPE_TYPE" =~ ^(all|half|interleave)$ && "$CACHE_WIDTH" =~ ^(all|full|half)$ && "$OUTPUT_LAYOUT" =~ ^(all|bsnd|bnsd)$ && "$ROTARY_DIM" =~ ^(all|48|96|128)$ ]] || {
    echo "Invalid RoPE/cache/layout/R selection; see --help" >&2; exit 2;
}
SELECTED_CASES=()
for scenario in half-bsnd half-bnsd-r128 interleave-bsnd-r128 interleave-bnsd half-bsnd-compact-r128 half-bnsd-compact interleave-bsnd-compact interleave-bnsd-compact-r128 half-bsnd-asymmetric half-bnsd-r48 half-bsnd-r48; do
    case_shape='1 5672 168 128'; case_heads='56 56 56'
    if [[ "$scenario" == half-bsnd-asymmetric ]]; then case_shape='1 5672 257 128'; case_heads='1 128 128'; fi
    if [[ "$scenario" == *-r48 ]]; then
        case_shape='1 5672 168 64'
    fi
    [[ -z "$SHAPE_FILTER" || "$SHAPE_FILTER" == "$case_shape" ]] || continue
    rope="${scenario%%-*}"
    layout="${scenario#*-}"; layout="${layout%%-*}"
    width=full; [[ "$scenario" != *-compact* ]] || width=half
    rotary=96; [[ "$scenario" != *-r128 ]] || rotary=128
    [[ "$scenario" != *-r48 ]] || rotary=48
    [[ "$ROPE_TYPE" == all || "$ROPE_TYPE" == "$rope" ]] || continue
    [[ "$CACHE_WIDTH" == all || "$CACHE_WIDTH" == "$width" ]] || continue
    [[ "$OUTPUT_LAYOUT" == all || "$OUTPUT_LAYOUT" == "$layout" ]] || continue
    [[ "$ROTARY_DIM" == all || "$ROTARY_DIM" == "$rotary" ]] || continue
    SELECTED_CASES+=("$scenario")
done
(("${#SELECTED_CASES[@]}" > 0)) || { echo "No selected representative scenario; relax RoPE/layout/cache/R filters" >&2; exit 2; }
(("${#SELECTED_CASES[@]}" <= 11 && "${#SELECTED_CASES[@]}" * "${#SELECTED_PATHS[@]}" <= 33)) || { echo "Performance scenario budget exceeded" >&2; exit 2; }
COMPOSED_PATHS=()
for path in "${SELECTED_PATHS[@]}"; do
    if [[ "$path" == fused-* ]]; then
        ((USE_MSPROF)) || { echo "Fused requires msprof op; --no-msprof is only for composed paths" >&2; exit 2; }
    else
        COMPOSED_PATHS+=("$path")
    fi
done
[[ "$MSPROF_WARMUP" =~ ^(0|[1-9][0-9]*)$ ]] && ((MSPROF_WARMUP <= 500)) || { echo "Invalid MSPROF_WARMUP (0..500)" >&2; exit 2; }
[[ "$ITERATIONS" =~ ^[1-9][0-9]*$ && ( -z "$RUNS" || "$RUNS" =~ ^[1-9][0-9]*$ ) ]] || { echo "Invalid counts" >&2; exit 2; }
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "Invalid seed" >&2; exit 2; }
[[ -z "$DEVICE_ID" || "$DEVICE_ID" =~ ^[0-9]+$ ]] || { echo "Invalid device ID" >&2; exit 2; }
[[ -z "$MX_FORMAT" ]] || SELECTED_CASES=("half-snd-$MX_FORMAT-compact-r128")
CANDIDATE_CASES=("${SELECTED_CASES[@]}")
resolve_plan() {
    local architecture="$1" scenario path count
    SELECTED_CASES=()
    [[ -z "$MX_FORMAT" || "$architecture" == ascend950 ]] || { echo "MX requires Ascend950" >&2; exit 2; }
    for scenario in "${CANDIDATE_CASES[@]}"; do
        [[ "$architecture" == ascend950 || "$scenario" != half-bsnd-asymmetric ]] || continue
        SELECTED_CASES+=("$scenario")
    done
    FUSED_RUNS="${RUNS:-$FUSED_RUNS_910B}"
    [[ "$architecture" != ascend950 ]] || FUSED_RUNS="${RUNS:-$FUSED_RUNS_950}"
    [[ "$architecture" != ascend910_93 ]] || FUSED_RUNS="${RUNS:-2}"
    COMPOSED_RUNS="$FUSED_RUNS"
    PERFORMANCE_RECORDS=0
    for path in "${SELECTED_PATHS[@]}"; do
        count="$FUSED_RUNS"; [[ "$path" == fused-* ]] || count="$COMPOSED_RUNS"
        PERFORMANCE_RECORDS=$((PERFORMANCE_RECORDS + ${#SELECTED_CASES[@]} * count))
    done
}
print_plan() {
    echo "architecture=$1 dtype=bf16 selected=${#SELECTED_CASES[@]} performance_records=$PERFORMANCE_RECORDS paths=${SELECTED_PATHS[*]} fused_runs=$FUSED_RUNS composed_runs=$COMPOSED_RUNS fused_warmup=$MSPROF_WARMUP"
    for scenario in "${SELECTED_CASES[@]}"; do
        rope="${scenario%%-*}"
        layout="${scenario#*-}"; layout="${layout%%-*}"
        rotary=96; [[ "$scenario" != *-r128 ]] || rotary=128
        [[ "$scenario" != *-r48 ]] || rotary=48
        width=$rotary; [[ "$scenario" != *-compact* ]] || width=$((rotary / 2))
        case_shape='1 5672 168 128'; case_heads='56 56 56'
        if [[ "$scenario" == half-bsnd-asymmetric ]]; then case_shape='1 5672 257 128'; case_heads='1 128 128'; fi
        [[ "$scenario" != *-r48 ]] || case_shape='1 5672 168 64'
        if [[ -n "$MX_FORMAT" ]]; then case_shape='2304 40 128'; case_heads='32 4 4'; fi
        echo "case=$scenario shape=$case_shape heads=$case_heads rope=$rope output=$layout cos/sin_width=$width R=$rotary"
    done
}
if ((DRY_RUN)); then
    for architecture in ascend910b ascend910_93 ascend950; do
        [[ -z "$MX_FORMAT" || "$architecture" == ascend950 ]] || continue
        [[ "$architecture" != ascend910_93 ]] || echo "A3 Chip Logic ID -> NPU ID / Chip ID pending hardware lookup"
        resolve_plan "$architecture"
        print_plan "$architecture"
    done
    exit 0
fi
if [[ -n "${ASCEND_RT_VISIBLE_DEVICES+x}" ]]; then
    if ((USE_MSPROF)); then
        echo "CANN profiling (msprof op and msprof) requires ASCEND_RT_VISIBLE_DEVICES to be unset." >&2
        echo "Use a profiling environment with a directly addressable allocated device/die, or use --path composed --no-msprof for Event timing." >&2
        exit 2
    fi
    [[ -n "$ASCEND_RT_VISIBLE_DEVICES" ]] || { echo "Empty ASCEND_RT_VISIBLE_DEVICES; expected a list of visible IDs." >&2; exit 2; }
    [[ -n "$DEVICE_ID" ]] || { echo "With a visibility mask, supply --device-id for the allocated A3 Chip Logic ID or A2/950 visible ordinal." >&2; exit 2; }
fi
command -v "$PYTHON" >/dev/null
if ((USE_MSPROF)); then
    command -v msprof >/dev/null
    TIMING_FILE=profiled_timing.json
else
    TIMING_FILE=timing.json
    SUMMARY_ARGS=(--no-msprof)
fi
if [[ -z "$OUTPUT_DIR" ]]; then
    mkdir -p "${REPO_ROOT}/log/eagle_split_norm_rope_concat"
    OUTPUT_DIR="${REPO_ROOT}/log/eagle_split_norm_rope_concat/perf_$(date +%Y%m%d_%H%M%S)"
    mkdir "$OUTPUT_DIR" || { echo "Use a fresh output directory or retry in a new second" >&2; exit 2; }
else
    mkdir -p "$OUTPUT_DIR"
    [[ -z "$(ls -A -- "$OUTPUT_DIR")" ]] || { echo "Output directory must be empty" >&2; exit 2; }
fi
OUTPUT_DIR="$(cd -- "$OUTPUT_DIR" && pwd)"
if [[ -z "$DEVICE_ID" ]]; then
    soc_version="$("$PYTHON" -c 'import torch_npu; print(torch_npu._C._npu_get_soc_version())')"
    case "$soc_version" in
        22[0-5]|260) ;;
        25[0-6]) echo "A3 requires --device-id for the allocated Chip Logic ID" >&2; exit 2 ;;
        *) echo "Unsupported SoC version for automatic device selection: $soc_version" >&2; exit 2 ;;
    esac
    "$PYTHON" "${REPO_ROOT}/tests/tools/select_npu_device.py" --format=report | tee "${OUTPUT_DIR}/npu_select.log"
    DEVICE_ID="$(sed -n 's/^Selected NPU: //p' "${OUTPUT_DIR}/npu_select.log")"
fi
[[ "$DEVICE_ID" =~ ^[0-9]+$ ]] || { echo "No valid physical device selected" >&2; exit 2; }
EAGLE_TEST_DEVICE_RECORD="$("$PYTHON" "$REPO_ROOT/tests/ops/a3_device.py" --device-id "$DEVICE_ID")"
export EAGLE_TEST_DEVICE_RECORD
printf '%s\n' "$EAGLE_TEST_DEVICE_RECORD" > "$OUTPUT_DIR/device.json"
soc_version="$("$PYTHON" -c 'import json,sys; print(json.load(sys.stdin)["soc_version"])' <<<"$EAGLE_TEST_DEVICE_RECORD")"
case "$soc_version" in
    25[0-6]) architecture=ascend910_93 ;;
    260) architecture=ascend950 ;;
    22[0-5]) architecture=ascend910b ;;
    *) echo "Unsupported SoC version: $soc_version; expected A2, A3 or A5" >&2; exit 2 ;;
esac
resolve_plan "$architecture"
((${#SELECTED_CASES[@]})) || { echo "The asymmetric case requires Ascend950" >&2; exit 2; }
print_plan "$architecture"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
COMMON=(--device-id "$DEVICE_ID" --iterations "$ITERATIONS" --seed "$SEED")
echo "Selected device=$DEVICE_ID distribution=normal; composed warmup=5 iterations=$ITERATIONS; output=$OUTPUT_DIR"
# Complete all scenarios of one path before starting the next path.
for path in "${SELECTED_PATHS[@]}"; do
    precision_args=()
    [[ "$path" != fused-fp32 ]] || precision_args+=(--norm-out-fp32)
    PATH_RUNS="$FUSED_RUNS"; [[ "$path" == fused-* ]] || PATH_RUNS="$COMPOSED_RUNS"
    for case_id in "${SELECTED_CASES[@]}"; do
        FUSED_DURATIONS=()
        for ((run = 1; run <= PATH_RUNS; run++)); do
            printf -v run_dir '%s/%s/normal/run_%02d/%s' "$OUTPUT_DIR" "$case_id" "$run" "$path"
            mkdir -p "$run_dir"
            echo "Path=$path case=$case_id distribution=normal Test=$run/$PATH_RUNS"
            if [[ "$path" == fused-* ]]; then
                if [[ -n "$MX_FORMAT" ]]; then
                    target=(-m tests.ops.eagle_split_norm_rope_concat.eagle_split_norm_rope_concat_mx_quant_prod
                        --mode profile --mx-format "$MX_FORMAT")
                else
                    target=("${SCRIPT_DIR}/profile_eagle_split_norm_rope_concat_prod.py" --case "$case_id"
                        --msprof-mode "${precision_args[@]}")
                fi
                msprof op --kernel-name="$KERNEL_NAME" --warm-up="$MSPROF_WARMUP" \
                    --launch-count=1 --kill=off --output="$run_dir" \
                    "$PYTHON" "${target[@]}" --device-id "$DEVICE_ID" --seed "$SEED" 2>&1 | tee "${run_dir}/msprof.log"
                duration="$(awk '
                    { gsub(/\033\[[0-9;]*m/, ""); sub(/\r$/, "") }
                    /Task[[:space:]]+Duration[[:space:]]*\(us\)[[:space:]]*:/ {
                        count++; sub(/^.*Task[[:space:]]+Duration[[:space:]]*\(us\)[[:space:]]*:[[:space:]]*/, "")
                        sub(/[[:space:]]*$/, ""); value=$0
                    }
                    END {
                        if (count != 1 || value !~ /^[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$/ || value+0 <= 0) exit 1
                        print value
                    }' "${run_dir}/msprof.log")" || { echo "Expected one positive Task Duration(us) in $run_dir" >&2; exit 1; }
                printf '%s\n' "$duration" > "${run_dir}/task_duration_us.txt"
                FUSED_DURATIONS+=("$duration")
                continue
            elif ((USE_MSPROF)); then
                msprof --output="$run_dir" --task-time=on --ascendcl=on --runtime-api=on \
                    "$PYTHON" -m tests.ops.eagle_split_norm_rope_concat.profile_eagle_split_norm_rope_concat_layer "${COMMON[@]}" \
                    --path "$path" --case "$case_id" --msprof-mode \
                    --output "${run_dir}/${TIMING_FILE}" 2>&1 | tee "${run_dir}/msprof.log"
            else
                "$PYTHON" -m tests.ops.eagle_split_norm_rope_concat.profile_eagle_split_norm_rope_concat_layer "${COMMON[@]}" \
                    --path "$path" --case "$case_id" \
                    --output "${run_dir}/${TIMING_FILE}" 2>&1 | tee "${run_dir}/timing.log"
            fi
            [[ -s "${run_dir}/${TIMING_FILE}" && -s "${run_dir}/event_samples.csv" ]] || {
                echo "Missing timing results in $run_dir" >&2; exit 1;
            }
            if ((USE_MSPROF)); then
                mapfile -t profiles < <(find "$run_dir" -maxdepth 1 -type d -name 'PROF_*')
                [[ ${#profiles[@]} -eq 1 ]] || { echo "Expected exactly one PROF directory" >&2; exit 1; }
                for pattern in 'op_summary*.csv' 'msprof_*.json'; do
                    artifact="$(find "${profiles[0]}" -type f -name "$pattern" -size +0c -print -quit)"
                    [[ -n "$artifact" ]] || { echo "Missing $pattern in $run_dir" >&2; exit 1; }
                done
            fi
        done
        if [[ "$path" == fused-* ]]; then
            printf '%s\n' "${FUSED_DURATIONS[@]}" | awk -v kernel="$KERNEL_NAME" -v warmup="$MSPROF_WARMUP" -v case_id="$case_id" '
                BEGIN { print "Fused " kernel " " case_id "/normal: msprof op Task Duration(us)"; print "Test Task Duration(us)" }
                NR == 1 { minimum=$1; maximum=$1 }
                { print NR, $1; if ($1 < minimum) minimum=$1; if ($1 > maximum) maximum=$1 }
                END {
                        printf "Warmup=%s (default 100); captures=%d (Ascend950 default 3; A3 default 2; 910B default 20)\n", warmup, NR
                    printf "Min Task Duration(us): %s; Max Task Duration(us): %s\n", minimum, maximum
                    print "NOTICE: if spread exceeds 10%, consider more warmups and a fresh complete set in a new directory on the same device/inputs; retain warnings if variation persists."
                    if (NR < 2) {
                        print "WARNING: cannot assess spread with fewer than two samples."
                    } else {
                        spread=(maximum-minimum)/minimum*100
                        printf "Spread ((max-min)/min): %.2f%%\n", spread
                        if (spread > 10+1e-9) print "WARNING: spread exceeds 10%. Frequency ramp-up is only a possible cause."
                    }
                    print "Note: Some hardware models may show increased latency across runs. The minimum across all groups for each scenario is reported as the best performance observed under the current test conditions; this does not mean the variation has been eliminated."
                }' > "${OUTPUT_DIR}/${case_id}/normal/${path}_task_duration_summary.txt"
        fi
    done
done
if ((${#COMPOSED_PATHS[@]})); then
    # Guard optional array expansion for older Bash versions with nounset.
    if "$PYTHON" -m tests.ops.eagle_split_norm_rope_concat.summarize_eagle_split_norm_rope_concat_layer \
        --output "$OUTPUT_DIR" --runs "$COMPOSED_RUNS" --paths "${COMPOSED_PATHS[@]}" \
        --cases "${SELECTED_CASES[@]}" ${SUMMARY_ARGS[@]+"${SUMMARY_ARGS[@]}"} > "${OUTPUT_DIR}/summary.log" 2>&1; then
        [[ -s "${OUTPUT_DIR}/summary.txt" ]] || { echo "Missing composed summary" >&2; exit 1; }
    else
        status=$?
        cat "${OUTPUT_DIR}/summary.log" >&2
        exit "$status"
    fi
fi
# Pad each column to a shared tab stop (standard eight-column terminal tabs).
format_table() {
    awk -F '\t' '
        { rows[NR]=$0; if (NR==1) columns=NF
          for (i=1; i<columns; i++) if (length($i)>width[i]) width[i]=length($i) }
        END {
            for (i=1; i<columns; i++) width[i]=int(width[i]/8)*8+7
            for (row=1; row<=NR; row++) {
                split(rows[row], cells, "\t")
                for (i=1; i<columns; i++) printf "%-*s\t", width[i], cells[i]
                print cells[columns]
            }
        }'
}
# Build one uninterrupted per-capture table, including each capture's data directory.
{
    printf 'Scenario\tTest\tMetric\tDuration(us)\tDataDir\n'
    for path in "${SELECTED_PATHS[@]}"; do
        if [[ "$path" == fused-* ]]; then
            for case_id in "${SELECTED_CASES[@]}"; do
                for ((run = 1; run <= FUSED_RUNS; run++)); do
                    printf -v run_dir '%s/%s/normal/run_%02d/%s' "$OUTPUT_DIR" "$case_id" "$run" "$path"
                    duration="$(cat "${run_dir}/task_duration_us.txt")"
                    printf '%s/%s/normal\t%d\tTask Duration\t%s\t%s\n' "$path" "$case_id" "$run" "$duration" "$run_dir"
                done
            done
        fi
    done
    if ((${#COMPOSED_PATHS[@]})); then
        awk -v expected="$(( ${#COMPOSED_PATHS[@]} * ${#SELECTED_CASES[@]} * COMPOSED_RUNS ))" '
            /^Scenario[[:space:]]+Test[[:space:]]/ { rows=1; next }
            /^Performance results:/ { rows=0 }
            rows && NF {
                scenario=$1; run=$2; duration=$3; directory=$0
                sub(/^[^[:space:]]+[[:space:]]+[0-9]+[[:space:]]+[^[:space:]]+[[:space:]]+/, "", directory)
                printf "%s\t%s\tComplete-call Event\t%s\t%s\n", scenario, run, duration, directory
                count++
            }
            END { if (count != expected) { print "Incomplete composed capture table" > "/dev/stderr"; exit 1 } }
        ' "${OUTPUT_DIR}/summary.txt"
    fi
} | format_table > "${OUTPUT_DIR}/capture_details.txt"
# Publish only after every selected capture and summary validation has succeeded.
{
    echo "=== Final performance summary: all selected paths ==="
    cat "${OUTPUT_DIR}/capture_details.txt"
    echo "=== Final performance overview (us; minimum per scenario) ==="
    {
    printf 'Scenario\tMetric\tMin Duration(us)\n'
    for path in "${SELECTED_PATHS[@]}"; do
        if [[ "$path" == fused-* ]]; then
            for case_id in "${SELECTED_CASES[@]}"; do
                awk -v path="$path" -v case_id="$case_id" '/^Min Task Duration\(us\):/ {
                    sub(/;$/, "", $4)
                    printf "%s/%s/normal\tTask Duration(us)\t%s\n", path, case_id, $4
                }' "${OUTPUT_DIR}/${case_id}/normal/${path}_task_duration_summary.txt"
            done
        fi
    done
    if ((${#COMPOSED_PATHS[@]})); then
        awk '
            /^Performance results:/ { results=1; next }
            /^Note:/ { results=0 }
            results && NF { value=$NF; NF--; printf "%s\tComplete-call Event(us)\t%s\n", $0, value }
        ' "${OUTPUT_DIR}/summary.txt"
    fi
    } | format_table
    echo "=== Measurement notes ==="
    echo "Selected device=$DEVICE_ID; fused captures=$FUSED_RUNS; composed captures=$COMPOSED_RUNS; fused warmup=$MSPROF_WARMUP; composed warmup=5 samples=$ITERATIONS; msprof=$USE_MSPROF"
    for path in "${SELECTED_PATHS[@]}"; do
        if [[ "$path" == fused-* ]]; then
            for case_id in "${SELECTED_CASES[@]}"; do
                echo "$path/$case_id/normal:"
                awk '/^Warmup=/ { notes=1 } notes' "${OUTPUT_DIR}/${case_id}/normal/${path}_task_duration_summary.txt"
            done
        fi
    done
    echo "The minimum is the best observed performance under the current conditions, not evidence that variation has disappeared."
    echo "Task Duration and complete-call Event measure different boundaries; both paths return Q/K/V; compare only corresponding configurations."
    echo "Results: $OUTPUT_DIR; combined report: $OUTPUT_DIR/final_summary.txt"
} | tee "${OUTPUT_DIR}/final_summary.txt"
