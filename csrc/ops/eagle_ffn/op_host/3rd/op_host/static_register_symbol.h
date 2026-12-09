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
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See THIRD_PARTY_LICENSES.txt in the repository root for the full text of the CANN license.
 */

/*!
 * \file static_register_symbol.h
 * \brief
 */

#define GLOBAL_REGISTER_SYMBOL_REAL(op_type, class_name, priority, counter, line) \
    [[maybe_unused]] std::string op_impl_register_template_##op_type##_##class_name##priority##counter##line = \
        std::string("op_impl_register_template_" #op_type)

#define GLOBAL_REGISTER_SYMBOL(op_type, class_name, priority, counter, line) \
    GLOBAL_REGISTER_SYMBOL_REAL(op_type, class_name, priority, counter, line)

#define GLOBAL_REGISTER_STR_SYMBOL_REAL(op_type, class_name, priority, counter, line) \
    [[maybe_unused]] std::string op_impl_register_template_##class_name##priority##counter##line = \
        std::string("op_impl_register_template_" op_type)

#define GLOBAL_REGISTER_STR_SYMBOL(op_type, class_name, priority, counter, line) \
    GLOBAL_REGISTER_STR_SYMBOL_REAL(op_type, class_name, priority, counter, line)
