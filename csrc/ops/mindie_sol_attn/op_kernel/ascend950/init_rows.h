// Generated Ascend C kernel source.
// clang-format off
#pragma once
#include "../tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void init_rows(__ubuf__ float* row_max, __ubuf__ float* row_sum)
{
    __VEC_SCOPE__
    {
        vector_f32 broadcast;  // #4150
        vbr(broadcast, (float)(-1.0000000150474662e+30f));  // #4151
        vsts((vector_u32&)broadcast, (__ubuf__ uint32_t*)row_max, 0, NORM_B32, pset_b8(PAT_ALL));  // #4152
        vector_f32 broadcast_1;  // #4153
        vbr(broadcast_1, (float)(0.0f));  // #4154
        vsts((vector_u32&)broadcast_1, (__ubuf__ uint32_t*)row_sum, 0, NORM_B32, pset_b8(PAT_ALL));  // #4155
    }
}
