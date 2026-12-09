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

/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

/*
获取日志级别
export ASCEND_GLOBAL_LOG_LEVEL=3
0：对应DEBUG级别。
1：对应INFO级别。
2：对应WARNING级别。
3：对应ERROR级别，默认为ERROR级别。
*/
inline int GetAscendGlobalLogLevel() {
    static int g_level = []() {
        const char *env = std::getenv("ASCEND_GLOBAL_LOG_LEVEL");
        if (!env) {
            return 3; // 未设置时默认 ERROR 级别
        }
        int val = std::atoi(env);
        // 非法值 fallback 到默认 ERROR
        return (val >= 0 && val <= 4) ? val : 3;
    }();
    return g_level;
}

#define OPS_INNER_ERR_STUB(LOG_LEVEL, ERR_CODE_STR, OPS_DESC, FMT, ...) \
    do { \
        if (GetAscendGlobalLogLevel() <= (LOG_LEVEL)) { \
            std::fprintf(stderr, "[ERROR][%s][%s] " FMT "\n", ERR_CODE_STR, OPS_DESC, ##__VA_ARGS__); \
        } \
    } while (0)

#define OPS_LOG_STUB_IF(COND, LOG_FUNC, EXPR) \
    static_assert(std::is_same<bool, std::decay<decltype(COND)>::type>::value, "condition should be bool"); \
    do { \
        if (__builtin_expect((COND), 0)) { \
            LOG_FUNC; \
            EXPR; \
        } \
    } while (0)

/* 基础报错 */
#define OPS_REPORT_VECTOR_INNER_ERR(OPS_DESC, ...) OPS_INNER_ERR_STUB(3, "E89999", OPS_DESC, __VA_ARGS__)
#define OPS_REPORT_CUBE_INNER_ERR(OPS_DESC, ...) OPS_INNER_ERR_STUB(3, "E69999", OPS_DESC, __VA_ARGS__)

/* 条件报错 */
#define OPS_ERR_IF(COND, LOG_FUNC, EXPR) OPS_LOG_STUB_IF(COND, LOG_FUNC, EXPR)
#define OPS_LOG_D(OPS_DESC, ...) OPS_INNER_ERR_STUB(0, "EZ9999", OPS_DESC, __VA_ARGS__)
#define OPS_LOG_I(OPS_DESC, ...) OPS_INNER_ERR_STUB(1, "EZ9999", OPS_DESC, __VA_ARGS__)
#define OPS_LOG_W(OPS_DESC, ...) OPS_INNER_ERR_STUB(2, "EZ9999", OPS_DESC, __VA_ARGS__)
#define OPS_LOG_E(OPS_DESC, ...) OPS_INNER_ERR_STUB(3, "EZ9999", OPS_DESC, __VA_ARGS__)
#define OPS_LOG_E_WITHOUT_REPORT(OPS_DESC, ...) OPS_INNER_ERR_STUB(3, "", OPS_DESC, __VA_ARGS__)
#define OPS_LOG_EVENT(OPS_DESC, ...) OPS_INNER_ERR_STUB(3, "", OPS_DESC, __VA_ARGS__)
