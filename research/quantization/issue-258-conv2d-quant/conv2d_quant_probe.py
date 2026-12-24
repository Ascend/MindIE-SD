#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Research-only synchronous binding to CANN 9.1 QuantConvolution."""

import ctypes
from dataclasses import dataclass

import torch


class AclApi:
    """Use the published acl_meta.h and aclnn_quant_convolution.h signatures."""

    def __init__(self):
        self.lib = ctypes.CDLL("libopapi.so")
        pointer = ctypes.c_void_p
        integer_pointer = ctypes.POINTER(ctypes.c_int64)
        self.lib.aclCreateTensor.restype = pointer
        self.lib.aclCreateTensor.argtypes = [
            integer_pointer,
            ctypes.c_uint64,
            ctypes.c_int,
            integer_pointer,
            ctypes.c_int64,
            ctypes.c_int,
            integer_pointer,
            ctypes.c_uint64,
            pointer,
        ]
        self.lib.aclCreateIntArray.restype = pointer
        self.lib.aclCreateIntArray.argtypes = [integer_pointer, ctypes.c_uint64]
        for name in ("aclDestroyTensor", "aclDestroyIntArray"):
            getattr(self.lib, name).argtypes = [pointer]
            getattr(self.lib, name).restype = ctypes.c_int
        self.lib.aclnnQuantConvolutionGetWorkspaceSize.argtypes = [
            pointer,
            pointer,
            pointer,
            pointer,
            pointer,
            pointer,
            pointer,
            pointer,
            ctypes.c_bool,
            pointer,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_char_p,
            pointer,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(pointer),
        ]
        self.lib.aclnnQuantConvolutionGetWorkspaceSize.restype = ctypes.c_int
        self.lib.aclnnQuantConvolution.argtypes = [pointer, ctypes.c_uint64, pointer, pointer]
        self.lib.aclnnQuantConvolution.restype = ctypes.c_int

    def tensor(self, tensor):
        if tensor is None:
            return None
        if not tensor.is_contiguous():
            raise ValueError("The research ACL adapter requires contiguous storage")
        dims = (ctypes.c_int64 * tensor.ndim)(*tensor.shape)
        strides = (ctypes.c_int64 * tensor.ndim)(*tensor.stride())
        dtype = {torch.int8: 2, torch.float32: 0, torch.float16: 1, torch.bfloat16: 27}
        if tensor.dtype not in dtype:
            raise ValueError(f"Unsupported tensor dtype for research ACL adapter: {tensor.dtype}")
        layout = {4: 0, 5: 30}.get(tensor.ndim, 2)
        handle = self.lib.aclCreateTensor(
            dims,
            tensor.ndim,
            dtype[tensor.dtype],
            strides,
            0,
            layout,
            dims,
            tensor.ndim,
            tensor.data_ptr(),
        )
        if not handle:
            raise RuntimeError("aclCreateTensor returned null")
        return handle

    def integer_array(self, values):
        array = (ctypes.c_int64 * len(values))(*values)
        handle = self.lib.aclCreateIntArray(array, len(values))
        if not handle:
            raise RuntimeError("aclCreateIntArray returned null")
        return handle


@dataclass(frozen=True)
class ConvSpec:
    stride: int = 1
    padding: int = 1
    dilation: int = 1


def quant_conv2d(args, spec, dtype):
    """Execute INT8 convolution via depth-one Conv3D, not floating emulation."""
    x, weight, bias, scale = args
    if x.dtype != torch.int8 or weight.dtype != torch.int8:
        raise ValueError("INT8 input and weight required")
    if bias is None:
        bias = torch.zeros(weight.shape[0], device=x.device, dtype=torch.float32)
    tensors = (x.contiguous().unsqueeze(2), weight.contiguous().unsqueeze(2), bias, scale)
    spatial = [
        (
            x.shape[i + 2] + 2 * spec.padding - spec.dilation * (weight.shape[i + 2] - 1) - 1
        ) // spec.stride + 1
        for i in range(2)
    ]
    output = torch.empty((x.shape[0], weight.shape[0], 1, *spatial), device=x.device, dtype=dtype)
    api = AclApi()
    handles = []
    arrays = []
    # The direct ACL call bypasses TorchNPU's dispatch queue; flush it before use.
    torch.npu.synchronize()
    try:
        for tensor in (*tensors, output):
            handles.append(api.tensor(tensor))
        for values in (
            [1, spec.stride, spec.stride],
            [0, spec.padding, spec.padding],
            [1, spec.dilation, spec.dilation],
            [0, 0, 0],
        ):
            arrays.append(api.integer_array(values))
        workspace_size = ctypes.c_uint64()
        executor = ctypes.c_void_p()
        status = api.lib.aclnnQuantConvolutionGetWorkspaceSize(
            *handles[:4],
            None,
            arrays[0],
            arrays[1],
            arrays[2],
            False,
            arrays[3],
            1,
            0,
            None,
            handles[4],
            ctypes.byref(workspace_size),
            ctypes.byref(executor),
        )
        if status:
            raise RuntimeError(f"aclnnQuantConvolutionGetWorkspaceSize failed: {status}")
        workspace = torch.empty(workspace_size.value, device=x.device, dtype=torch.uint8)
        torch.npu.synchronize()
        status = api.lib.aclnnQuantConvolution(
            workspace.data_ptr(),
            workspace_size.value,
            executor,
            torch.npu.current_stream().npu_stream,
        )
        torch.npu.synchronize()
        if status:
            raise RuntimeError(f"aclnnQuantConvolution failed: {status}")
    finally:
        for handle in handles:
            if handle:
                api.lib.aclDestroyTensor(handle)
        for handle in arrays:
            api.lib.aclDestroyIntArray(handle)
    return output.squeeze(2)
