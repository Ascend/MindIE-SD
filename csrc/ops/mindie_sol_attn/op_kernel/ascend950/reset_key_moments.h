// Generated Ascend C kernel source.
// clang-format off
#pragma once
#include "../tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void reset_key_moments(__ubuf__ float* moments)
{
    __VEC_SCOPE__
    {
        vector_f32 zero;  // #3620
        vbr(zero, (float)(0.0f));  // #3621
        __ubuf__ float* view = (__ubuf__ float*)moments;  // #202
        vsts((vector_u32&)zero, (__ubuf__ uint32_t*)view, 0, NORM_B32, pset_b8(PAT_ALL));  // #3622
        __ubuf__ float* view_1 = (__ubuf__ float*)((__ubuf__ uint8_t*)moments + (512));  // #204
        vsts((vector_u32&)zero, (__ubuf__ uint32_t*)view_1, 0, NORM_B32, pset_b8(PAT_ALL));  // #3623
        __ubuf__ float* view_2 = (__ubuf__ float*)moments;  // #206
        vsts((vector_u32&)zero, (__ubuf__ uint32_t*)(view_2 + (64)), 0, NORM_B32, pset_b8(PAT_ALL));  // #3624
        __ubuf__ float* view_3 = (__ubuf__ float*)((__ubuf__ uint8_t*)moments + (512));  // #208
        vsts((vector_u32&)zero, (__ubuf__ uint32_t*)(view_3 + (64)), 0, NORM_B32, pset_b8(PAT_ALL));  // #3625
    }
}
