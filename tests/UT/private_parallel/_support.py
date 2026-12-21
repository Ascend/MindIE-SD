# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Load only the private Python package in CPU jobs without Ascend extensions."""

import importlib.util
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import torch

# Load the private package without importing native extensions from mindiesd.__init__.
ROOT = Path(__file__).resolve().parents[3] / "mindiesd" / "_parallel"
SPEC = importlib.util.spec_from_file_location(
    "private_parallel_under_test", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
)
pkg = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = pkg
SPEC.loader.exec_module(pkg)


def make_inputs(rank, step, rows=3):
    rng = torch.Generator().manual_seed(1000 * step + rank)
    return tuple(torch.randint(-32, 32, (1, rows, 56, 128), generator=rng).bfloat16() for _ in range(3))


def eqbsa_reference(q, kv, mask, *, scale, inner_precise, fmt):
    k, v = kv

    def decode(op, axis=-1):
        if fmt == pkg.config.QUANTIZATION_FORMATS["mxfp8"]:
            # Decode E8M0 scales along features for Q/K and along tokens for V.
            table = op.scale.transpose(-3, -2) if axis == 2 else op.scale
            steps = (table.float() - 127).exp2().flatten(-2).repeat_interleave(32, -1)
            return op.payload.float() * steps[..., : op.payload.size(axis)].movedim(-1, axis)
        if fmt != pkg.config.QUANTIZATION_FORMATS["mix"]:
            raise ValueError("unknown reference format")
        # Mix has per-channel V scales and one Q/K scale per 64 tokens.
        if axis == 2:
            return op.payload.float() * op.scale
        return op.payload.float() * op.scale.flatten().repeat_interleave(64)[: op.payload.size(2), None]

    scores = decode(q) @ decode(k).transpose(-1, -2) * scale
    selected = mask.repeat_interleave(128, -2).repeat_interleave(128, -1)
    scores.masked_fill_(~selected[..., : scores.size(-2), : scores.size(-1)].bool(), -torch.inf)
    return (scores.softmax(-1).nan_to_num() @ decode(v, 2)).bfloat16(), scores.logsumexp(-1, keepdim=True)


@contextmanager
def cpu_mxfp8():
    # Load the repository's Hadamard generator without importing Ascend extensions.
    with patch.object(sys, "path", [str(ROOT.parents[1]), *sys.path]):
        from tests.UT.parallel.cpu_support import load_functions

    names = {"_is_power_of_two", "_walsh_matrix", "_matmul_had_u", "create_online_hadamard_rot"}
    functions = load_functions(ROOT.parent / "quantization/utils.py", names, dict(torch=torch, ONLINE_FA_ROT_SEED=1234))
    with (
        patch.dict(sys.modules, {"mindiesd.quantization.utils": SimpleNamespace(**functions)}),
        patch.object(pkg._layers, "quantize_mxfp8", encode_groups),
    ):
        yield pkg._layers.hadamard_rotation(torch.device("cpu"), torch.bfloat16, 128)


def encode_groups(tensor, *, axis, payload_dtype, scale_dtype):
    data = tensor.float().movedim(axis, -1)
    groups = torch.nn.functional.pad(data, (0, -data.size(-1) % 64)).unflatten(-1, (-1, 32))
    exp = (groups.abs().amax(-1).log2().floor() - 8).clamp(-127, 127)
    encoded = (groups / exp.exp2().unsqueeze(-1)).clamp(-448, 448)
    payload = encoded.flatten(-2)[..., : data.size(-1)].movedim(-1, axis)
    scales = (exp + 127).byte().unflatten(-1, (-1, 2))
    return payload.contiguous().to(payload_dtype), scales.contiguous().view(scale_dtype)
