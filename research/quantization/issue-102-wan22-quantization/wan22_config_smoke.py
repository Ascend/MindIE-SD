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

"""Build a tiny Wan2.2 transformer from a real Diffusers config."""

import argparse
import json

from diffusers import WanTransformer3DModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="Wan2.2 transformer/config.json")
    args = parser.parse_args()
    config = WanTransformer3DModel.load_config(args.config)
    # Keep the architecture fields real while shrinking only dimensions needed
    # for an offline graph-construction smoke test; no checkpoint is loaded.
    config.update(
        num_layers=1,
        num_attention_heads=2,
        attention_head_dim=16,
        ffn_dim=64,
        text_dim=32,
        in_channels=4,
        out_channels=4,
        freq_dim=16,
        rope_max_seq_len=64,
    )
    model = WanTransformer3DModel.from_config(config)
    print(json.dumps({
        "class": type(model).__name__,
        "parameters": sum(p.numel() for p in model.parameters()),
    }))


if __name__ == "__main__":
    main()
