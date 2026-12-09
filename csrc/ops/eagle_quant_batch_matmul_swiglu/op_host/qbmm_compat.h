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

#pragma once

#include <sstream>
#include <string>
#include "log/log.h"
#include "log/error_code.h"

#ifndef OP_TILING_CHECK
#define OP_TILING_CHECK(condition, log, action) \
    do { \
        if (condition) { \
            log; \
            action; \
        } \
    } while (0)
#endif
#ifndef CUBE_INNER_ERR_REPORT
#define CUBE_INNER_ERR_REPORT(name, fmt, ...) OP_LOGE(name, fmt, ##__VA_ARGS__)
#endif
#ifndef OP_LOGE_WITHOUT_REPORT
#define OP_LOGE_WITHOUT_REPORT(name, fmt, ...) OP_LOGE(name, fmt, ##__VA_ARGS__)
#endif
#ifndef OP_LOGE_IF
#define OP_LOGE_IF(condition, result, name, fmt, ...) \
    do { \
        if (condition) { \
            OP_LOGE(name, fmt, ##__VA_ARGS__); \
            return result; \
        } \
    } while (0)
#endif
#ifndef OPS_CHECK_NULL_WITH_CONTEXT
#define OPS_CHECK_NULL_WITH_CONTEXT(context, pointer) \
    OP_TILING_CHECK((pointer) == nullptr, OP_LOGE(context, "Null pointer: %s", #pointer), return ge::GRAPH_FAILED)
#endif

namespace eagle_qbmm_log {
template <typename Shape> inline std::string ToString(const Shape &shape) {
    std::ostringstream out;
    out << '[';
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (i) {
            out << ',';
        }
        out << shape.GetDim(i);
    }
    out << ']';
    return out.str();
}
}
