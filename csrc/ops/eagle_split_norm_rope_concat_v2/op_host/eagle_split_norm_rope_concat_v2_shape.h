/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
 * MindIE-SD is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#ifndef EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_SHAPE_H
#define EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_SHAPE_H
#include <cmath>
#include <cstdint>
#include <limits>
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/tensor.h"
#include "eagle_split_norm_rope_concat_v2_sections.h"
#include "../op_kernel/eagle_split_norm_rope_concat_v2_config_950.h"

namespace eagle_snrc_v2 {
constexpr size_t ROTARY_DIM_INPUT = 6;
constexpr size_t TOKEN_INPUT = 7;
constexpr size_t WEIGHT_INDEX_INPUT = 8;
constexpr size_t K_CACHE_OUTPUT = 3;

// Attribute order follows the V2 OpDef.
enum AttrIndex : size_t {
    NORM_TYPE_ATTR,
    ROPE_TYPE_ATTR,
    EPS_ATTR,
    OUTPUT_BNSD_ATTR,
    NORM_OUT_FP32_ATTR,
    ROPE_FUSED_ATTR,
    NORM_BF16_GAIN_ATTR,
    K_CACHE_MODE_ATTR,
};

inline bool ValidPhaseTypes(ge::DataType qkv, ge::DataType cosine, ge::DataType sine) {
    return cosine == sine && (cosine == qkv || (qkv == ge::DT_BF16 && cosine == ge::DT_FLOAT));
}

inline bool ValidWeightTypes(ge::DataType qkv, ge::DataType phase, ge::DataType query, ge::DataType key, bool indexed) {
    if (indexed || query == ge::DT_FLOAT || key == ge::DT_FLOAT) {
        return qkv == ge::DT_BF16 && phase == ge::DT_FLOAT && query == ge::DT_FLOAT && key == ge::DT_FLOAT;
    }
    return (query == ge::DT_UNDEFINED || query == qkv) && (key == ge::DT_UNDEFINED || key == qkv);
}

inline const char *ResolveSectionTensor(
    const gert::Tensor *sections, const gert::Shape &packed, int64_t ropeType, int64_t &rotaryDim) {
    if (sections == nullptr || sections->GetDataType() != ge::DT_INT64 ||
        sections->GetStorageShape().GetDimNum() != 1 || packed.GetDimNum() == 0) {
        return "rotary_dim must be a one-dimensional int64 list available on the host";
    }
    return ResolveSections(sections->GetData<int64_t>(), sections->GetShapeSize(),
        packed.GetDim(packed.GetDimNum() - 1), ropeType, rotaryDim);
}

struct ShapeInfo {
    InputLayout layout;
    bool batched;
    int64_t batch;
    int64_t seq;
    int64_t heads[3];
    int64_t dim;
    int64_t rotaryDim;
    int64_t ropeBatch;
    int64_t ropeWidth;
};

inline bool ValidIndexTypes(ge::DataType tokens, ge::DataType groups, ge::DataType dtype, ge::DataType phase) {
    if (tokens == ge::DT_UNDEFINED) {
        return groups == ge::DT_UNDEFINED;
    }
    const auto valid = [](ge::DataType type) { return type == ge::DT_INT32 || type == ge::DT_INT64; };
    return valid(tokens) && (groups == ge::DT_UNDEFINED || valid(groups)) && dtype == ge::DT_BF16 &&
        phase == ge::DT_FLOAT;
}

inline bool ValidIndexedShape(const ShapeInfo &info, const gert::Shape &tokens, const gert::Shape *groups,
    const gert::Shape &cos, const gert::Tensor *sections, int64_t norm, int64_t rope, bool bnsd, const bool *fp32,
    const bool *fused, const bool *gain, const int64_t *cache) {
    const auto valid = [&](const gert::Shape &index) { return index.GetDimNum() == 1 && index.GetDim(0) == info.seq; };
    return valid(tokens) && (groups == nullptr || valid(*groups)) && info.layout == InputLayout::Packed &&
        !info.batched && info.heads[0] == INDEXED_HEADS_950 && info.heads[1] == INDEXED_HEADS_950 &&
        info.heads[2] == INDEXED_HEADS_950 && info.dim == 128 && info.rotaryDim == 96 && info.ropeWidth == 48 &&
        cos.GetDimNum() == 2 && sections != nullptr && sections->GetShapeSize() == 1 && norm == 3 && rope == 1 &&
        !bnsd && fp32 != nullptr && *fp32 && !(fused && *fused) && !(gain && *gain) && !(cache && *cache);
}

inline bool ValidWeight(const gert::Shape &weight, int64_t dim, uint32_t groups) {
    if (groups == 3) {
        return weight.GetDimNum() == 2 && weight.GetDim(0) == 3 && weight.GetDim(1) == dim;
    }
    return weight.GetDimNum() == 1 && weight.GetDim(0) == dim;
}

inline bool ValidCacheShape(const ShapeInfo &info, const gert::Tensor *sections, const gert::Shape &cos, int64_t mode,
    int64_t norm, int64_t rope, bool gain, bool bnsd) {
    return mode >= 1 && mode <= 2 && info.layout == InputLayout::SH3D && info.dim == 128 && norm == 3 && gain &&
        rope == 1 && !bnsd && cos.GetDimNum() == 2 && info.ropeWidth * 2 == info.rotaryDim && sections != nullptr &&
        IsProSections(sections->GetData<int64_t>(), sections->GetShapeSize());
}

inline bool ParseShape(const gert::Shape &packed, const gert::Tensor *counts, int64_t rotaryDim, int64_t ropeType,
    float eps, ShapeInfo &info) {
    const size_t rank = packed.GetDimNum();
    const size_t unbatchedRank = counts == nullptr ? 4 : 3;
    if ((rank != unbatchedRank && rank != unbatchedRank + 1) || (ropeType != 0 && ropeType != 1) ||
        !std::isfinite(eps) || eps <= 0) {
        return false;
    }
    int64_t size = 1;
    for (size_t i = 0; i < rank; ++i) {
        const int64_t d = packed.GetDim(i);
        if (d <= 0 || d > std::numeric_limits<int32_t>::max() / size) {
            return false;
        }
        size *= d;
    }
    info.batched = rank != unbatchedRank;
    info.batch = info.batched ? packed.GetDim(0) : 1;
    info.layout = counts != nullptr ? InputLayout::Packed : (info.batched ? InputLayout::BHS3D : InputLayout::SH3D);
    info.seq = info.layout == InputLayout::SH3D ? packed.GetDim(0) : packed.GetDim(rank - 3);
    info.dim = packed.GetDim(rank - 1);
    info.rotaryDim = rotaryDim == 0 ? info.dim : rotaryDim;
    if (!(info.dim == 64 && info.rotaryDim == 48) &&
        (info.dim != 128 || info.rotaryDim < 32 || info.rotaryDim > info.dim || info.rotaryDim % 32 != 0)) {
        return false;
    }
    if (counts == nullptr) {
        const int64_t h = packed.GetDim(1);
        if (packed.GetDim(rank - 2) != 3 || h > MAX_HEADS_950) {
            return false;
        }
        info.heads[0] = info.heads[1] = info.heads[2] = h;
        return true;
    }
    if (counts->GetDataType() != ge::DT_INT64 || counts->GetStorageShape().GetDimNum() != 1 ||
        counts->GetShapeSize() != 3 || counts->GetData<int64_t>() == nullptr) {
        return false;
    }
    const int64_t totalHeads = packed.GetDim(rank - 2);
    const auto *heads = counts->GetData<int64_t>();
    for (size_t i = 0; i < 3; ++i) {
        if (heads[i] <= 0 || heads[i] > totalHeads || heads[i] > MAX_HEADS_950) {
            return false;
        }
        info.heads[i] = heads[i];
    }
    return heads[0] + heads[1] + heads[2] == totalHeads;
}

inline bool CheckRope(const gert::Shape &cos, const gert::Shape &sin, int64_t rotaryDim, ShapeInfo &info) {
    const size_t rank = cos.GetDimNum();
    if (rank < 2 || rank > 4 || sin.GetDimNum() != rank) {
        return false;
    }
    for (size_t i = 0; i < rank; ++i) {
        if (cos.GetDim(i) != sin.GetDim(i)) {
            return false;
        }
    }
    info.ropeBatch = rank == 2 ? 1 : cos.GetDim(0);
    info.ropeWidth = cos.GetDim(rank - 1);
    const int64_t seq = cos.GetDim(rank == 2 ? 0 : 1);
    return (info.ropeBatch == 1 || info.ropeBatch == info.batch) && seq == info.seq &&
        (info.ropeWidth == rotaryDim || info.ropeWidth == rotaryDim / 2) && (rank != 4 || cos.GetDim(2) == 1);
}
} // namespace eagle_snrc_v2
#endif
