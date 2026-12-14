# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# See http://license.coscl.org.cn/MulanPSL2 for the license text.
"""CPU-only warmup policy shared by the EQBSA performance suites."""

import argparse


MIXED_EFF_ROWS = ("uniform1-128", "uniform64-128", "q128_kv96", "q128_kv64-128")


def attention_warmup(query_seq_len, kv_seq_len):
    """Choose warmup by sqrt(Sq * Skv), using exact integer boundaries."""
    if query_seq_len <= 0 or kv_seq_len <= 0:
        raise ValueError("sequence lengths must be positive")
    area = query_seq_len * kv_seq_len
    if area < 20000**2:
        return 20
    if area < 30000**2:
        return 10
    if area < 50000**2:
        return 2
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--query-seq-len", type=int, default=2304)
    parser.add_argument("--kv-seq-len", type=int, default=30757)
    args, _ = parser.parse_known_args()
    print(attention_warmup(args.query_seq_len, args.kv_seq_len))
