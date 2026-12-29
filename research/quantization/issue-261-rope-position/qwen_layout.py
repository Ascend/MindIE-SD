# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Compare the final Qwen RoPE/concat candidate and its actual MXFP8 chain.

Both cache conditions use one call per timed sample. Cache perturbation writes
an independent 256 MiB buffer before synchronization and before timing; it does
not establish complete eviction or measure cache-hit rates.
"""

import argparse
import importlib.metadata
import importlib.util
import inspect
import math
from pathlib import Path
import random
import statistics
import sys
import traceback

import torch

from common import DEFAULT_SAMPLES, identity, measure, save, sha, telemetry, tensor_identity


FINAL_SHA256 = '80762603156e0876bc5afa541e2e275aa5322374e16034bc402d35b01335fc6b'
SHAPES = {6079: (58, 104, 47), 6174: (58, 104, 142), 6936: (83, 83, 47), 7031: (83, 83, 142)}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument(
        '--candidate',
        type=Path,
        required=True,
        help='Archived final model_final/model/qwen_mxfp8_rope.py, verified by SHA256.',
    )
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seqs', type=int, nargs='+', default=list(SHAPES), choices=list(SHAPES))
    parser.add_argument('--seeds', type=int, nargs='+', default=[261, 262])
    parser.add_argument(
        '--cache-modes', nargs='+', default=['warm', 'cache_perturbed'], choices=['warm', 'cache_perturbed']
    )
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument(
        '--samples',
        type=int,
        default=DEFAULT_SAMPLES,
        help='Samples per configuration (default: %(default)s). Use a multiple of 4 to balance execution positions.',
    )
    parser.add_argument('--warmup', type=int, default=10)
    args = parser.parse_args()
    if args.samples < 2 or args.warmup < 0 or args.rounds < 1:
        parser.error('Require samples >= 2, warmup >= 0 and rounds >= 1.')
    for values in (args.seqs, args.seeds, args.cache_modes):
        if len(set(values)) != len(values):
            parser.error('Duplicate matrix coordinates are not allowed.')
    return args


def load_candidate(path):
    path = path.resolve()
    if sha(path) != FINAL_SHA256:
        raise ValueError(f'Expected the archived final QwenRopeConcat source: {FINAL_SHA256}')
    spec = importlib.util.spec_from_file_location('issue261_final_qwen_rope', path)
    module = importlib.util.module_from_spec(spec)
    # Triton inspects the defining Python module when compiling a decorated kernel.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.QwenRopeConcat


def records(values, names):
    return {name: tensor_identity(value) for name, value in zip(names, values)}


def equal_records(first, second):
    # Strides may differ between valid implementations; equality concerns logical
    # tensor values, shape and dtype, while both actual strides remain recorded.
    return {
        name: all(first[name][field] == second[name][field] for field in ('sha256', 'shape', 'dtype')) for name in first
    }


def check_numerics(original, optimized, quantize, consume):
    baseline, candidate = original(), optimized()
    preprocess_outputs = {'baseline': records(baseline, ('q', 'k')), 'candidate': records(candidate, ('q', 'k'))}
    preprocess_equal = equal_records(*preprocess_outputs.values())
    baseline_quantized, candidate_quantized = quantize(baseline), quantize(candidate)
    names = ('q_codes', 'q_scales', 'k_codes', 'k_scales', 'v_codes', 'v_scales')
    quantized_tensors = {
        'baseline': records(baseline_quantized, names),
        'candidate': records(candidate_quantized, names),
    }
    quantized_tensors_equal = equal_records(*quantized_tensors.values())
    baseline_attention, candidate_attention = consume(baseline_quantized), consume(candidate_quantized)
    attention_outputs = {
        'baseline': tensor_identity(baseline_attention),
        'candidate': tensor_identity(candidate_attention),
    }
    attention_output_equal = attention_outputs['baseline'] == attention_outputs['candidate']
    attention_finite = bool(torch.isfinite(baseline_attention).all() and torch.isfinite(candidate_attention).all())
    return {
        'preprocess_outputs': preprocess_outputs,
        'preprocess_equal': preprocess_equal,
        'quantized_tensors': quantized_tensors,
        'quantized_tensors_equal': quantized_tensors_equal,
        'attention_outputs': attention_outputs,
        'attention_output_equal': attention_output_equal,
        'attention_finite': attention_finite,
        'numerical_passed': (
            all(preprocess_equal.values())
            and all(quantized_tensors_equal.values())
            and attention_output_equal
            and attention_finite
        ),
    }


def paired_summary(timing, baseline, candidate):
    old = timing['summary'][baseline]['median_ms']
    new = timing['summary'][candidate]['median_ms']
    return {
        'baseline_median_ms': old,
        'candidate_median_ms': new,
        'reduction_percent': 100 * (1 - new / old),
        'paired_saving_ms': [r['ms'][baseline] - r['ms'][candidate] for r in timing['samples']],
        'paired_saving_median_ms': statistics.median(r['ms'][baseline] - r['ms'][candidate] for r in timing['samples']),
    }


def health_probe():
    try:
        x = torch.ones(8, device='npu', dtype=torch.float32)
        y = x + 1
        torch.npu.synchronize()
        if not bool((y.cpu() == 2).all()):
            return {'passed': False, 'error': 'Unexpected NPU health probe output'}
        return {'passed': True}
    except Exception:
        return {'passed': False, 'error': traceback.format_exc()}


@torch.no_grad()
def main():
    args = arguments()
    if args.out.exists():
        raise FileExistsError(f'Refusing to overwrite existing results: {args.out}')
    args.out.mkdir(parents=True)
    result_path = args.out / 'result.json'
    configs = [(seq, seed, mode) for seq in args.seqs for seed in args.seeds for mode in args.cache_modes]
    result = {
        'experiment': 'D',
        'status': 'initializing',
        'completed': False,
        'parameters': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'expected_conditions': len(configs),
        'expected_case_records': len(configs) * args.rounds,
        'scope': 'Synthetic post-norm Q/K, official Qwen multiaxis frequency generation and image/text splits; final RoPE/concat source; actual MXFP8 Q/K/V attention.',
        'method': {
            'samples': args.samples,
            'warmup': args.warmup,
            'inner': 1,
            'rounds': args.rounds,
            'reason_for_inner_one': 'Both cache conditions use the same single-call timing. Repeated calls after one perturbation would mix perturbed and warm calls.',
            'cache_perturbation': 'Fill independent 256 MiB uint8 buffer before each timed arm, then synchronize before starting the clock.',
            'interpretation': 'No cache-hit rate or complete cache eviction is inferred. Timings exclude projections, Q/K normalization, output projections, residuals and FFN.',
            'preprocess_scope': 'Four RoPE operations plus Q/K text/image concatenation, or final fused RoPE/concat.',
            'launch_validation': 'Check the first and cached launches of the same candidate before warmup and timing.',
            'chain_scope': 'RoPE/concat, separate Q/K Hadamard matmuls, Q/K channel-group MXFP8, V sequence-axis MXFP8 and actual MXFP8 attention.',
            'input_generation': 'Fresh CPU Generator(seed) for each condition; BF16 conversion before device transfer; fixed image Q,K then text Q,K then joint V generation order.',
            'case_order': 'Shuffle all conditions with seed 261 + round_index; every condition appears in each round.',
        },
        'cases': [],
    }
    save(result_path, result)
    try:
        import torch_npu
        from diffusers.models.transformers import transformer_qwenimage as qwen
        from mindiesd.quantization.utils import create_online_hadamard_rot

        Candidate = load_candidate(args.candidate)
        torch.set_num_threads(2)
        torch.npu.set_device(args.device)
        result['health_before'] = health_probe()
        if not result['health_before']['passed']:
            raise RuntimeError('Device health check failed; see health_before.')
        source_files = [
            Path(__file__),
            Path(__file__).with_name('common.py'),
            args.candidate.resolve(),
            Path(torch.__file__),
            Path(torch_npu.__file__),
            Path(inspect.getfile(qwen)),
            Path(inspect.getfile(create_online_hadamard_rot)),
        ]
        result['identity'] = identity(source_files)
        result['identity']['packages']['diffusers'] = importlib.metadata.version('diffusers')
        result['identity']['candidate_sha256'] = sha(args.candidate)
        result['telemetry_before'] = telemetry()
        rotation = create_online_hadamard_rot(128, dtype=torch.bfloat16, device='npu')
        result['rotation'] = tensor_identity(rotation)
        position = qwen.QwenEmbedRope(theta=10000, axes_dim=[16, 56, 56], scale_rope=True)
        cache_buffer = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device='npu')
        result['position_parameters'] = {'theta': 10000, 'axes_dim': [16, 56, 56], 'scale_rope': True}
        result['consumer_parameters'] = {
            'input_layout': 'TND',
            'num_query_heads': 24,
            'num_key_value_heads': 24,
            'softmax_scale': 1 / math.sqrt(128),
            'sparse_mode': 0,
            'query_quant_mode': 6,
            'key_quant_mode': 6,
            'value_quant_mode': 8,
            'query_dtype': str(torch.float8_e4m3fn),
            'key_dtype': str(torch.float8_e4m3fn),
            'value_dtype': str(torch.float8_e4m3fn),
            'dequant_scale_dtype': str(torch_npu.float8_e8m0fnu),
            'out_dtype': str(torch.bfloat16),
            'actual_seq_qlen': 'one element equal to S',
            'actual_seq_kvlen': 'one element equal to S',
        }
        result['status'] = 'running'
        save(result_path, result)
    except Exception:
        result.update(status='environment_or_setup_failed', error=traceback.format_exc())
        save(result_path, result)
        return 1

    stopped = False
    for round_index in range(args.rounds):
        ordered = configs[:]
        random.Random(261 + round_index).shuffle(ordered)  # nosec B311 - reproducible benchmark order
        # Each closure is consumed synchronously within the case that creates it.
        # pylint: disable=cell-var-from-loop
        for order_index, (seq, seed, cache_mode) in enumerate(ordered):
            height, width, text_length = SHAPES[seq]
            row = {
                'round': round_index + 1,
                'order_index': order_index,
                'seq': seq,
                'seed': seed,
                'cache_mode': cache_mode,
                'image_grid': [height, width],
                'text_length': text_length,
                'status': 'running',
                'inner': 1,
            }
            result['cases'].append(row)
            save(result_path, result)
            stage = 'input_preparation'
            try:
                generator = torch.Generator().manual_seed(seed)

                def make(length):
                    return torch.randn((1, length, 24, 128), generator=generator).bfloat16().npu()

                image_length = height * width
                qi, ki, qt, kt = make(image_length), make(image_length), make(text_length), make(text_length)
                value = make(seq)
                fi, ft = tuple(
                    x.npu() for x in position([[(1, height, width)]], max_txt_seq_len=text_length, device='cpu')
                )
                inputs, frequencies = (qi, ki, qt, kt), (fi, ft)
                row['inputs'] = records((*inputs, value), ('image_q', 'image_k', 'text_q', 'text_k', 'v'))
                row['frequencies'] = records(frequencies, ('image', 'text'))
                if not all(x.is_contiguous() for x in (*inputs, fi, ft)):
                    raise ValueError('The archived RoPE kernel requires contiguous Q/K and frequency tensors')
                if image_length + text_length != seq:
                    raise ValueError('The image and text lengths do not add up to the requested sequence length')
                candidate = Candidate()

                def original():
                    q = torch.cat(
                        (
                            qwen.apply_rotary_emb_qwen(qt, ft, use_real=False),
                            qwen.apply_rotary_emb_qwen(qi, fi, use_real=False),
                        ),
                        dim=1,
                    )
                    k = torch.cat(
                        (
                            qwen.apply_rotary_emb_qwen(kt, ft, use_real=False),
                            qwen.apply_rotary_emb_qwen(ki, fi, use_real=False),
                        ),
                        dim=1,
                    )
                    return q, k

                def optimized():
                    return candidate(inputs, frequencies)

                def quantize(qk):
                    q, k = qk
                    codes_q, scales_q = torch_npu.npu_dynamic_mx_quant(
                        (q @ rotation).reshape(seq, 24, 128), dst_type=torch.float8_e4m3fn, axis=-1
                    )
                    codes_k, scales_k = torch_npu.npu_dynamic_mx_quant(
                        (k @ rotation).reshape(seq, 24, 128), dst_type=torch.float8_e4m3fn, axis=-1
                    )
                    codes_v, scales_v = torch_npu.npu_dynamic_mx_quant(
                        value.reshape(seq, 24, 128), dst_type=torch.float8_e4m3fn, axis=0
                    )
                    return codes_q, scales_q, codes_k, scales_k, codes_v, scales_v

                def consume(prepared):
                    q, qs, k, ks, v, vs = prepared
                    return torch_npu.npu_fused_infer_attention_score_v2(
                        q,
                        k,
                        v,
                        input_layout='TND',
                        num_query_heads=24,
                        num_key_value_heads=24,
                        softmax_scale=1 / math.sqrt(128),
                        dequant_scale_query=qs,
                        dequant_scale_key=ks,
                        dequant_scale_value=vs,
                        actual_seq_qlen=[seq],
                        actual_seq_kvlen=[seq],
                        sparse_mode=0,
                        query_quant_mode=6,
                        key_quant_mode=6,
                        value_quant_mode=8,
                        query_dtype=torch.float8_e4m3fn,
                        key_dtype=torch.float8_e4m3fn,
                        value_dtype=torch.float8_e4m3fn,
                        dequant_scale_query_dtype=torch_npu.float8_e8m0fnu,
                        dequant_scale_key_dtype=torch_npu.float8_e8m0fnu,
                        dequant_scale_value_dtype=torch_npu.float8_e8m0fnu,
                        out_dtype=torch.bfloat16,
                    )[0]

                stage = 'numerical_validation'
                first_launch = check_numerics(original, optimized, quantize, consume)
                row.update(first_launch)
                if not first_launch['numerical_passed']:
                    raise AssertionError('First launch failed same-precision numerical checks; timing omitted.')
                # Calling the same candidate again exercises the cached launchers used by timing.
                row['numerical_passed'] = False
                cached_launch = check_numerics(original, optimized, quantize, consume)
                row['cached_launch_validation'] = cached_launch
                if not cached_launch['numerical_passed']:
                    raise AssertionError('Cached launch failed same-precision numerical checks; timing omitted.')
                row['numerical_passed'] = True
                save(result_path, result)
                stage = 'timing'
                row['telemetry_before'] = telemetry()
                perturbation_index = 0

                def perturb():
                    nonlocal perturbation_index
                    cache_buffer.fill_(perturbation_index % 256)
                    perturbation_index += 1

                row['timing'] = measure(
                    {
                        'preprocess_baseline': original,
                        'preprocess_candidate': optimized,
                        'chain_baseline': lambda: consume(quantize(original())),
                        'chain_candidate': lambda: consume(quantize(optimized())),
                    },
                    seed=seed + round_index,
                    samples=args.samples,
                    inner=1,
                    warmup=args.warmup,
                    before=perturb if cache_mode == 'cache_perturbed' else None,
                )
                row['comparisons'] = {
                    'preprocess': paired_summary(row['timing'], 'preprocess_baseline', 'preprocess_candidate'),
                    'chain': paired_summary(row['timing'], 'chain_baseline', 'chain_candidate'),
                }
                row['telemetry_after'] = telemetry()
                row['status'] = 'measured'
            except Exception:
                row.update(
                    status='validation_failed' if stage == 'numerical_validation' else 'execution_failed',
                    failed_stage=stage,
                    error=traceback.format_exc(),
                )
                row['health_after_failure'] = health_probe()
                row['unsupported_configuration_proven'] = False
                if not row['health_after_failure']['passed']:
                    stopped = True
                    result['status'] = 'stopped_after_device_failure'
            save(result_path, result)
            print(f"ROUND {round_index + 1} S {seq} SEED {seed} CACHE {cache_mode}: {row['status']}", flush=True)
            if stopped:
                break
        # pylint: enable=cell-var-from-loop
        if stopped:
            break
    result['telemetry_after'] = telemetry()
    result['unattempted_case_records'] = result['expected_case_records'] - len(result['cases'])
    result['completed'] = len(result['cases']) == result['expected_case_records'] and all(
        row['status'] == 'measured' for row in result['cases']
    )
    if not stopped:
        result['status'] = 'completed' if result['completed'] else 'completed_with_unresolved_failures'
    save(result_path, result)
    return 0 if result['completed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
