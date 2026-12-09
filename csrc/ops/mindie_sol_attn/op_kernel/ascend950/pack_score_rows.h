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

// Generated Ascend C kernel source.
// clang-format off
#pragma once
#include "../tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void pack_score_rows(__ubuf__ float* score, __ubuf__ float* cutoffs, __ubuf__ uint64_t* bits, __ubuf__ uint16_t* indices, __ubuf__ float* lengths, int32_t local_base, int32_t rows, int32_t column_base, int32_t blocks, int32_t sink_begin, int32_t sink_end, float scale)
{
    __VEC_SCOPE__
    {
        vector_s32 arange;  // #3742
        vci(arange, (int32_t)(0), INC_ORDER);  // #3743
        vector_s32 cols;  // #3744
        vadds(cols, arange, (int32_t)(column_base), pset_b8(PAT_ALL), MODE_ZEROING);  // #3745
        vector_bool valid = pset_b32(PAT_ALL);  // #3746
        vcmps_lt(valid, cols, (int32_t)(blocks), pset_b8(PAT_ALL));  // #3747
        vector_bool above = pset_b32(PAT_ALL);  // #3748
        vcmps_ge(above, cols, (int32_t)(sink_begin), pset_b8(PAT_ALL));  // #3749
        vector_bool below = pset_b32(PAT_ALL);  // #3750
        vcmps_lt(below, cols, (int32_t)(sink_end), pset_b8(PAT_ALL));  // #3751
        vector_bool sink = pset_b32(PAT_ALL);  // #3752
        pand(sink, above, below, pset_b8(PAT_ALL));  // #3753
        vector_f32 one;  // #3754
        vbr(one, (float)(1.0f));  // #3755
        vector_f32 zero;  // #3756
        vbr(zero, (float)(0.0f));  // #3757
        if (0 < rows) {  // #467 #510
            vector_f32 load;  // #3758
            vlds(load, (__ubuf__ float*)score, 0, NORM);  // #3759
            vector_f32 score0;  // #3760
            vmuls(score0, load, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #3761
            vector_f32 cutoff0;  // #3762
            vlds(cutoff0, (__ubuf__ float*)cutoffs, 0, BRC_B32);  // #3763
            vector_bool exact0 = pset_b32(PAT_ALL);  // #3764
            vcmp_gt(exact0, score0, cutoff0, pset_b8(PAT_ALL));  // #3765
            const int32_t add = local_base + 1;  // #474
            const bool cmp_1 = add < blocks;  // #475
            vector_bool exact1_1_state = pset_b32(PAT_ALL);  // #5431
            int32_t q1_1_state = 0;  // #5432
            if (cmp_1) {  // #484
                vector_f32 load_1;  // #3766
                vlds(load_1, (__ubuf__ float*)(score + (64)), 0, NORM);  // #3767
                vector_f32 score1;  // #3768
                vmuls(score1, load_1, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #3769
                vector_f32 cutoff1;  // #3770
                vlds(cutoff1, (__ubuf__ float*)(cutoffs + (1)), 0, BRC_B32);  // #3771
                vector_bool exact1 = pset_b32(PAT_ALL);  // #3772
                vcmp_gt(exact1, score1, cutoff1, pset_b8(PAT_ALL));  // #3773
                pmov(exact1_1_state, exact1);  // #5433
                q1_1_state = add;  // #5434
            } else {
                pmov(exact1_1_state, exact0);  // #5435
                q1_1_state = local_base;  // #5436
            }
            vector_bool exact1_1 = pset_b32(PAT_ALL);  // #5437
            pmov(exact1_1, exact1_1_state);  // #5438
            const int32_t q1_1 = (int32_t)(q1_1_state);  // #5439
            vector_bool above_1 = pset_b32(PAT_ALL);  // #3774
            vcmps_ge(above_1, cols, (int32_t)(local_base - 1), pset_b8(PAT_ALL));  // #485 #3775
            vector_bool below_1 = pset_b32(PAT_ALL);  // #3776
            vcmps_lt(below_1, cols, (int32_t)(q1_1 + 2), pset_b8(PAT_ALL));  // #486 #3777
            vector_bool diag = pset_b32(PAT_ALL);  // #3778
            pand(diag, above_1, below_1, pset_b8(PAT_ALL));  // #3779
            vector_bool forced = pset_b32(PAT_ALL);  // #3780
            por(forced, sink, diag, pset_b8(PAT_ALL));  // #3781
            vector_bool mask_or = pset_b32(PAT_ALL);  // #3782
            por(mask_or, exact0, exact1_1, pset_b8(PAT_ALL));  // #3783
            vector_bool exact = pset_b32(PAT_ALL);  // #3784
            por(exact, forced, mask_or, pset_b8(PAT_ALL));  // #3785
            vector_bool mask_not = pset_b32(PAT_ALL);  // #3786
            pnot(mask_not, exact, pset_b8(PAT_ALL));  // #3787
            vector_bool approx = pset_b32(PAT_ALL);  // #3788
            pand(approx, valid, mask_not, pset_b8(PAT_ALL));  // #3789
            __ubuf__ uint64_t* view = (__ubuf__ uint64_t*)bits;  // #497
            vector_bool mask_pack = pset_b32(PAT_ALL);  // #3790
            ppack(mask_pack, approx, LOWER);  // #3791
            vector_bool mask_pack_1 = pset_b32(PAT_ALL);  // #3792
            ppack(mask_pack_1, mask_pack, LOWER);  // #3793
            psts(mask_pack_1, (__ubuf__ uint32_t*)view, 0, NORM);  // #3794
            vector_bool exact_1 = pset_b32(PAT_ALL);  // #3795
            pand(exact_1, valid, exact, pset_b8(PAT_ALL));  // #3796
            vector_s32 squeeze;  // #3797
            vsqz(squeeze, cols, exact_1, MODE_NO_STORED);  // #3798
            vector_u16 packed;  // #3799
            vpack(packed, squeeze, LOWER);  // #3800
            __ubuf__ uint16_t* view_1 = (__ubuf__ uint16_t*)indices;  // #504
            vsts((vector_u16&)packed, (__ubuf__ uint16_t*)view_1, 0, NORM_B16, pset_b8(PAT_ALL));  // #3801
            vector_f32 select;  // #3802
            vsel(select, one, zero, exact_1);  // #3803
            vector_f32 length;  // #3804
            vcadd(length, select, pset_b8(PAT_ALL), MODE_ZEROING);  // #3805
            __ubuf__ float* view_2 = (__ubuf__ float*)lengths;  // #508
            vsts((vector_u32&)length, (__ubuf__ uint32_t*)view_2, 0, ONEPT_B32, pset_b8(PAT_ALL));  // #3806
        }
        if (1 < rows) {  // #511 #554
            const int32_t q0_1 = local_base + 2;  // #512
            vector_f32 load_2;  // #3807
            vlds(load_2, (__ubuf__ float*)(score + (128)), 0, NORM);  // #3808
            vector_f32 score0_1;  // #3809
            vmuls(score0_1, load_2, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #3810
            vector_f32 cutoff0_1;  // #3811
            vlds(cutoff0_1, (__ubuf__ float*)(cutoffs + (2)), 0, BRC_B32);  // #3812
            vector_bool exact0_1 = pset_b32(PAT_ALL);  // #3813
            vcmp_gt(exact0_1, score0_1, cutoff0_1, pset_b8(PAT_ALL));  // #3814
            const int32_t add_2 = q0_1 + 1;  // #518
            const bool cmp_3 = add_2 < blocks;  // #519
            vector_bool exact1_3_state = pset_b32(PAT_ALL);  // #5440
            int32_t q1_3_state = 0;  // #5441
            if (cmp_3) {  // #528
                vector_f32 load_3;  // #3815
                vlds(load_3, (__ubuf__ float*)(score + (192)), 0, NORM);  // #3816
                vector_f32 score1_1;  // #3817
                vmuls(score1_1, load_3, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #3818
                vector_f32 cutoff1_1;  // #3819
                vlds(cutoff1_1, (__ubuf__ float*)(cutoffs + (3)), 0, BRC_B32);  // #3820
                vector_bool exact1_2 = pset_b32(PAT_ALL);  // #3821
                vcmp_gt(exact1_2, score1_1, cutoff1_1, pset_b8(PAT_ALL));  // #3822
                pmov(exact1_3_state, exact1_2);  // #5442
                q1_3_state = add_2;  // #5443
            } else {
                pmov(exact1_3_state, exact0_1);  // #5444
                q1_3_state = q0_1;  // #5445
            }
            vector_bool exact1_3 = pset_b32(PAT_ALL);  // #5446
            pmov(exact1_3, exact1_3_state);  // #5447
            const int32_t q1_3 = (int32_t)(q1_3_state);  // #5448
            vector_bool above_2 = pset_b32(PAT_ALL);  // #3823
            vcmps_ge(above_2, cols, (int32_t)(q0_1 - 1), pset_b8(PAT_ALL));  // #529 #3824
            vector_bool below_2 = pset_b32(PAT_ALL);  // #3825
            vcmps_lt(below_2, cols, (int32_t)(q1_3 + 2), pset_b8(PAT_ALL));  // #530 #3826
            vector_bool diag_1 = pset_b32(PAT_ALL);  // #3827
            pand(diag_1, above_2, below_2, pset_b8(PAT_ALL));  // #3828
            vector_bool forced_1 = pset_b32(PAT_ALL);  // #3829
            por(forced_1, sink, diag_1, pset_b8(PAT_ALL));  // #3830
            vector_bool mask_or_1 = pset_b32(PAT_ALL);  // #3831
            por(mask_or_1, exact0_1, exact1_3, pset_b8(PAT_ALL));  // #3832
            vector_bool exact_2 = pset_b32(PAT_ALL);  // #3833
            por(exact_2, forced_1, mask_or_1, pset_b8(PAT_ALL));  // #3834
            vector_bool mask_not_1 = pset_b32(PAT_ALL);  // #3835
            pnot(mask_not_1, exact_2, pset_b8(PAT_ALL));  // #3836
            vector_bool approx_1 = pset_b32(PAT_ALL);  // #3837
            pand(approx_1, valid, mask_not_1, pset_b8(PAT_ALL));  // #3838
            __ubuf__ uint64_t* view_3 = (__ubuf__ uint64_t*)((__ubuf__ uint8_t*)bits + (32));  // #541
            vector_bool mask_pack_2 = pset_b32(PAT_ALL);  // #3839
            ppack(mask_pack_2, approx_1, LOWER);  // #3840
            vector_bool mask_pack_3 = pset_b32(PAT_ALL);  // #3841
            ppack(mask_pack_3, mask_pack_2, LOWER);  // #3842
            psts(mask_pack_3, (__ubuf__ uint32_t*)view_3, 0, NORM);  // #3843
            vector_bool exact_3 = pset_b32(PAT_ALL);  // #3844
            pand(exact_3, valid, exact_2, pset_b8(PAT_ALL));  // #3845
            vector_s32 squeeze_1;  // #3846
            vsqz(squeeze_1, cols, exact_3, MODE_NO_STORED);  // #3847
            vector_u16 packed_1;  // #3848
            vpack(packed_1, squeeze_1, LOWER);  // #3849
            __ubuf__ uint16_t* view_4 = (__ubuf__ uint16_t*)((__ubuf__ uint8_t*)indices + (256));  // #548
            vsts((vector_u16&)packed_1, (__ubuf__ uint16_t*)view_4, 0, NORM_B16, pset_b8(PAT_ALL));  // #3850
            vector_f32 select_1;  // #3851
            vsel(select_1, one, zero, exact_3);  // #3852
            vector_f32 length_1;  // #3853
            vcadd(length_1, select_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #3854
            __ubuf__ float* view_5 = (__ubuf__ float*)((__ubuf__ uint8_t*)lengths + (32));  // #552
            vsts((vector_u32&)length_1, (__ubuf__ uint32_t*)view_5, 0, ONEPT_B32, pset_b8(PAT_ALL));  // #3855
        }
        if (2 < rows) {  // #555 #598
            const int32_t q0_2 = local_base + 4;  // #556
            vector_f32 load_4;  // #3856
            vlds(load_4, (__ubuf__ float*)(score + (256)), 0, NORM);  // #3857
            vector_f32 score0_2;  // #3858
            vmuls(score0_2, load_4, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #3859
            vector_f32 cutoff0_2;  // #3860
            vlds(cutoff0_2, (__ubuf__ float*)(cutoffs + (4)), 0, BRC_B32);  // #3861
            vector_bool exact0_2 = pset_b32(PAT_ALL);  // #3862
            vcmp_gt(exact0_2, score0_2, cutoff0_2, pset_b8(PAT_ALL));  // #3863
            const int32_t add_4 = q0_2 + 1;  // #562
            const bool cmp_5 = add_4 < blocks;  // #563
            vector_bool exact1_5_state = pset_b32(PAT_ALL);  // #5449
            int32_t q1_5_state = 0;  // #5450
            if (cmp_5) {  // #572
                vector_f32 load_5;  // #3864
                vlds(load_5, (__ubuf__ float*)(score + (320)), 0, NORM);  // #3865
                vector_f32 score1_2;  // #3866
                vmuls(score1_2, load_5, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #3867
                vector_f32 cutoff1_2;  // #3868
                vlds(cutoff1_2, (__ubuf__ float*)(cutoffs + (5)), 0, BRC_B32);  // #3869
                vector_bool exact1_4 = pset_b32(PAT_ALL);  // #3870
                vcmp_gt(exact1_4, score1_2, cutoff1_2, pset_b8(PAT_ALL));  // #3871
                pmov(exact1_5_state, exact1_4);  // #5451
                q1_5_state = add_4;  // #5452
            } else {
                pmov(exact1_5_state, exact0_2);  // #5453
                q1_5_state = q0_2;  // #5454
            }
            vector_bool exact1_5 = pset_b32(PAT_ALL);  // #5455
            pmov(exact1_5, exact1_5_state);  // #5456
            const int32_t q1_5 = (int32_t)(q1_5_state);  // #5457
            vector_bool above_3 = pset_b32(PAT_ALL);  // #3872
            vcmps_ge(above_3, cols, (int32_t)(q0_2 - 1), pset_b8(PAT_ALL));  // #573 #3873
            vector_bool below_3 = pset_b32(PAT_ALL);  // #3874
            vcmps_lt(below_3, cols, (int32_t)(q1_5 + 2), pset_b8(PAT_ALL));  // #574 #3875
            vector_bool diag_2 = pset_b32(PAT_ALL);  // #3876
            pand(diag_2, above_3, below_3, pset_b8(PAT_ALL));  // #3877
            vector_bool forced_2 = pset_b32(PAT_ALL);  // #3878
            por(forced_2, sink, diag_2, pset_b8(PAT_ALL));  // #3879
            vector_bool mask_or_2 = pset_b32(PAT_ALL);  // #3880
            por(mask_or_2, exact0_2, exact1_5, pset_b8(PAT_ALL));  // #3881
            vector_bool exact_4 = pset_b32(PAT_ALL);  // #3882
            por(exact_4, forced_2, mask_or_2, pset_b8(PAT_ALL));  // #3883
            vector_bool mask_not_2 = pset_b32(PAT_ALL);  // #3884
            pnot(mask_not_2, exact_4, pset_b8(PAT_ALL));  // #3885
            vector_bool approx_2 = pset_b32(PAT_ALL);  // #3886
            pand(approx_2, valid, mask_not_2, pset_b8(PAT_ALL));  // #3887
            __ubuf__ uint64_t* view_6 = (__ubuf__ uint64_t*)((__ubuf__ uint8_t*)bits + (64));  // #585
            vector_bool mask_pack_4 = pset_b32(PAT_ALL);  // #3888
            ppack(mask_pack_4, approx_2, LOWER);  // #3889
            vector_bool mask_pack_5 = pset_b32(PAT_ALL);  // #3890
            ppack(mask_pack_5, mask_pack_4, LOWER);  // #3891
            psts(mask_pack_5, (__ubuf__ uint32_t*)view_6, 0, NORM);  // #3892
            vector_bool exact_5 = pset_b32(PAT_ALL);  // #3893
            pand(exact_5, valid, exact_4, pset_b8(PAT_ALL));  // #3894
            vector_s32 squeeze_2;  // #3895
            vsqz(squeeze_2, cols, exact_5, MODE_NO_STORED);  // #3896
            vector_u16 packed_2;  // #3897
            vpack(packed_2, squeeze_2, LOWER);  // #3898
            __ubuf__ uint16_t* view_7 = (__ubuf__ uint16_t*)((__ubuf__ uint8_t*)indices + (512));  // #592
            vsts((vector_u16&)packed_2, (__ubuf__ uint16_t*)view_7, 0, NORM_B16, pset_b8(PAT_ALL));  // #3899
            vector_f32 select_2;  // #3900
            vsel(select_2, one, zero, exact_5);  // #3901
            vector_f32 length_2;  // #3902
            vcadd(length_2, select_2, pset_b8(PAT_ALL), MODE_ZEROING);  // #3903
            __ubuf__ float* view_8 = (__ubuf__ float*)((__ubuf__ uint8_t*)lengths + (64));  // #596
            vsts((vector_u32&)length_2, (__ubuf__ uint32_t*)view_8, 0, ONEPT_B32, pset_b8(PAT_ALL));  // #3904
        }
        if (3 < rows) {  // #599 #642
            const int32_t q0_3 = local_base + 6;  // #600
            vector_f32 load_6;  // #3905
            vlds(load_6, (__ubuf__ float*)(score + (384)), 0, NORM);  // #3906
            vector_f32 score0_3;  // #3907
            vmuls(score0_3, load_6, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #3908
            vector_f32 cutoff0_3;  // #3909
            vlds(cutoff0_3, (__ubuf__ float*)(cutoffs + (6)), 0, BRC_B32);  // #3910
            vector_bool exact0_3 = pset_b32(PAT_ALL);  // #3911
            vcmp_gt(exact0_3, score0_3, cutoff0_3, pset_b8(PAT_ALL));  // #3912
            const int32_t add_6 = q0_3 + 1;  // #606
            const bool cmp_7 = add_6 < blocks;  // #607
            vector_bool exact1_7_state = pset_b32(PAT_ALL);  // #5458
            int32_t q1_7_state = 0;  // #5459
            if (cmp_7) {  // #616
                vector_f32 load_7;  // #3913
                vlds(load_7, (__ubuf__ float*)(score + (448)), 0, NORM);  // #3914
                vector_f32 score1_3;  // #3915
                vmuls(score1_3, load_7, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #3916
                vector_f32 cutoff1_3;  // #3917
                vlds(cutoff1_3, (__ubuf__ float*)(cutoffs + (7)), 0, BRC_B32);  // #3918
                vector_bool exact1_6 = pset_b32(PAT_ALL);  // #3919
                vcmp_gt(exact1_6, score1_3, cutoff1_3, pset_b8(PAT_ALL));  // #3920
                pmov(exact1_7_state, exact1_6);  // #5460
                q1_7_state = add_6;  // #5461
            } else {
                pmov(exact1_7_state, exact0_3);  // #5462
                q1_7_state = q0_3;  // #5463
            }
            vector_bool exact1_7 = pset_b32(PAT_ALL);  // #5464
            pmov(exact1_7, exact1_7_state);  // #5465
            const int32_t q1_7 = (int32_t)(q1_7_state);  // #5466
            vector_bool above_4 = pset_b32(PAT_ALL);  // #3921
            vcmps_ge(above_4, cols, (int32_t)(q0_3 - 1), pset_b8(PAT_ALL));  // #617 #3922
            vector_bool below_4 = pset_b32(PAT_ALL);  // #3923
            vcmps_lt(below_4, cols, (int32_t)(q1_7 + 2), pset_b8(PAT_ALL));  // #618 #3924
            vector_bool diag_3 = pset_b32(PAT_ALL);  // #3925
            pand(diag_3, above_4, below_4, pset_b8(PAT_ALL));  // #3926
            vector_bool forced_3 = pset_b32(PAT_ALL);  // #3927
            por(forced_3, sink, diag_3, pset_b8(PAT_ALL));  // #3928
            vector_bool mask_or_3 = pset_b32(PAT_ALL);  // #3929
            por(mask_or_3, exact0_3, exact1_7, pset_b8(PAT_ALL));  // #3930
            vector_bool exact_6 = pset_b32(PAT_ALL);  // #3931
            por(exact_6, forced_3, mask_or_3, pset_b8(PAT_ALL));  // #3932
            vector_bool mask_not_3 = pset_b32(PAT_ALL);  // #3933
            pnot(mask_not_3, exact_6, pset_b8(PAT_ALL));  // #3934
            vector_bool approx_3 = pset_b32(PAT_ALL);  // #3935
            pand(approx_3, valid, mask_not_3, pset_b8(PAT_ALL));  // #3936
            __ubuf__ uint64_t* view_9 = (__ubuf__ uint64_t*)((__ubuf__ uint8_t*)bits + (96));  // #629
            vector_bool mask_pack_6 = pset_b32(PAT_ALL);  // #3937
            ppack(mask_pack_6, approx_3, LOWER);  // #3938
            vector_bool mask_pack_7 = pset_b32(PAT_ALL);  // #3939
            ppack(mask_pack_7, mask_pack_6, LOWER);  // #3940
            psts(mask_pack_7, (__ubuf__ uint32_t*)view_9, 0, NORM);  // #3941
            vector_bool exact_7 = pset_b32(PAT_ALL);  // #3942
            pand(exact_7, valid, exact_6, pset_b8(PAT_ALL));  // #3943
            vector_s32 squeeze_3;  // #3944
            vsqz(squeeze_3, cols, exact_7, MODE_NO_STORED);  // #3945
            vector_u16 packed_3;  // #3946
            vpack(packed_3, squeeze_3, LOWER);  // #3947
            __ubuf__ uint16_t* view_10 = (__ubuf__ uint16_t*)((__ubuf__ uint8_t*)indices + (768));  // #636
            vsts((vector_u16&)packed_3, (__ubuf__ uint16_t*)view_10, 0, NORM_B16, pset_b8(PAT_ALL));  // #3948
            vector_f32 select_3;  // #3949
            vsel(select_3, one, zero, exact_7);  // #3950
            vector_f32 length_3;  // #3951
            vcadd(length_3, select_3, pset_b8(PAT_ALL), MODE_ZEROING);  // #3952
            __ubuf__ float* view_11 = (__ubuf__ float*)((__ubuf__ uint8_t*)lengths + (96));  // #640
            vsts((vector_u32&)length_3, (__ubuf__ uint32_t*)view_11, 0, ONEPT_B32, pset_b8(PAT_ALL));  // #3953
        }
        if (4 < rows) {  // #643 #686
            const int32_t q0_4 = local_base + 8;  // #644
            vector_f32 load_8;  // #3954
            vlds(load_8, (__ubuf__ float*)(score + (512)), 0, NORM);  // #3955
            vector_f32 score0_4;  // #3956
            vmuls(score0_4, load_8, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #3957
            vector_f32 cutoff0_4;  // #3958
            vlds(cutoff0_4, (__ubuf__ float*)(cutoffs + (8)), 0, BRC_B32);  // #3959
            vector_bool exact0_4 = pset_b32(PAT_ALL);  // #3960
            vcmp_gt(exact0_4, score0_4, cutoff0_4, pset_b8(PAT_ALL));  // #3961
            const int32_t add_8 = q0_4 + 1;  // #650
            const bool cmp_9 = add_8 < blocks;  // #651
            vector_bool exact1_9_state = pset_b32(PAT_ALL);  // #5467
            int32_t q1_9_state = 0;  // #5468
            if (cmp_9) {  // #660
                vector_f32 load_9;  // #3962
                vlds(load_9, (__ubuf__ float*)(score + (576)), 0, NORM);  // #3963
                vector_f32 score1_4;  // #3964
                vmuls(score1_4, load_9, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #3965
                vector_f32 cutoff1_4;  // #3966
                vlds(cutoff1_4, (__ubuf__ float*)(cutoffs + (9)), 0, BRC_B32);  // #3967
                vector_bool exact1_8 = pset_b32(PAT_ALL);  // #3968
                vcmp_gt(exact1_8, score1_4, cutoff1_4, pset_b8(PAT_ALL));  // #3969
                pmov(exact1_9_state, exact1_8);  // #5469
                q1_9_state = add_8;  // #5470
            } else {
                pmov(exact1_9_state, exact0_4);  // #5471
                q1_9_state = q0_4;  // #5472
            }
            vector_bool exact1_9 = pset_b32(PAT_ALL);  // #5473
            pmov(exact1_9, exact1_9_state);  // #5474
            const int32_t q1_9 = (int32_t)(q1_9_state);  // #5475
            vector_bool above_5 = pset_b32(PAT_ALL);  // #3970
            vcmps_ge(above_5, cols, (int32_t)(q0_4 - 1), pset_b8(PAT_ALL));  // #661 #3971
            vector_bool below_5 = pset_b32(PAT_ALL);  // #3972
            vcmps_lt(below_5, cols, (int32_t)(q1_9 + 2), pset_b8(PAT_ALL));  // #662 #3973
            vector_bool diag_4 = pset_b32(PAT_ALL);  // #3974
            pand(diag_4, above_5, below_5, pset_b8(PAT_ALL));  // #3975
            vector_bool forced_4 = pset_b32(PAT_ALL);  // #3976
            por(forced_4, sink, diag_4, pset_b8(PAT_ALL));  // #3977
            vector_bool mask_or_4 = pset_b32(PAT_ALL);  // #3978
            por(mask_or_4, exact0_4, exact1_9, pset_b8(PAT_ALL));  // #3979
            vector_bool exact_8 = pset_b32(PAT_ALL);  // #3980
            por(exact_8, forced_4, mask_or_4, pset_b8(PAT_ALL));  // #3981
            vector_bool mask_not_4 = pset_b32(PAT_ALL);  // #3982
            pnot(mask_not_4, exact_8, pset_b8(PAT_ALL));  // #3983
            vector_bool approx_4 = pset_b32(PAT_ALL);  // #3984
            pand(approx_4, valid, mask_not_4, pset_b8(PAT_ALL));  // #3985
            __ubuf__ uint64_t* view_12 = (__ubuf__ uint64_t*)((__ubuf__ uint8_t*)bits + (128));  // #673
            vector_bool mask_pack_8 = pset_b32(PAT_ALL);  // #3986
            ppack(mask_pack_8, approx_4, LOWER);  // #3987
            vector_bool mask_pack_9 = pset_b32(PAT_ALL);  // #3988
            ppack(mask_pack_9, mask_pack_8, LOWER);  // #3989
            psts(mask_pack_9, (__ubuf__ uint32_t*)view_12, 0, NORM);  // #3990
            vector_bool exact_9 = pset_b32(PAT_ALL);  // #3991
            pand(exact_9, valid, exact_8, pset_b8(PAT_ALL));  // #3992
            vector_s32 squeeze_4;  // #3993
            vsqz(squeeze_4, cols, exact_9, MODE_NO_STORED);  // #3994
            vector_u16 packed_4;  // #3995
            vpack(packed_4, squeeze_4, LOWER);  // #3996
            __ubuf__ uint16_t* view_13 = (__ubuf__ uint16_t*)((__ubuf__ uint8_t*)indices + (1024));  // #680
            vsts((vector_u16&)packed_4, (__ubuf__ uint16_t*)view_13, 0, NORM_B16, pset_b8(PAT_ALL));  // #3997
            vector_f32 select_4;  // #3998
            vsel(select_4, one, zero, exact_9);  // #3999
            vector_f32 length_4;  // #4000
            vcadd(length_4, select_4, pset_b8(PAT_ALL), MODE_ZEROING);  // #4001
            __ubuf__ float* view_14 = (__ubuf__ float*)((__ubuf__ uint8_t*)lengths + (128));  // #684
            vsts((vector_u32&)length_4, (__ubuf__ uint32_t*)view_14, 0, ONEPT_B32, pset_b8(PAT_ALL));  // #4002
        }
        if (5 < rows) {  // #687 #730
            const int32_t q0_5 = local_base + 10;  // #688
            vector_f32 load_10;  // #4003
            vlds(load_10, (__ubuf__ float*)(score + (640)), 0, NORM);  // #4004
            vector_f32 score0_5;  // #4005
            vmuls(score0_5, load_10, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4006
            vector_f32 cutoff0_5;  // #4007
            vlds(cutoff0_5, (__ubuf__ float*)(cutoffs + (10)), 0, BRC_B32);  // #4008
            vector_bool exact0_5 = pset_b32(PAT_ALL);  // #4009
            vcmp_gt(exact0_5, score0_5, cutoff0_5, pset_b8(PAT_ALL));  // #4010
            const int32_t add_10 = q0_5 + 1;  // #694
            const bool cmp_11 = add_10 < blocks;  // #695
            vector_bool exact1_11_state = pset_b32(PAT_ALL);  // #5476
            int32_t q1_11_state = 0;  // #5477
            if (cmp_11) {  // #704
                vector_f32 load_11;  // #4011
                vlds(load_11, (__ubuf__ float*)(score + (704)), 0, NORM);  // #4012
                vector_f32 score1_5;  // #4013
                vmuls(score1_5, load_11, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4014
                vector_f32 cutoff1_5;  // #4015
                vlds(cutoff1_5, (__ubuf__ float*)(cutoffs + (11)), 0, BRC_B32);  // #4016
                vector_bool exact1_10 = pset_b32(PAT_ALL);  // #4017
                vcmp_gt(exact1_10, score1_5, cutoff1_5, pset_b8(PAT_ALL));  // #4018
                pmov(exact1_11_state, exact1_10);  // #5478
                q1_11_state = add_10;  // #5479
            } else {
                pmov(exact1_11_state, exact0_5);  // #5480
                q1_11_state = q0_5;  // #5481
            }
            vector_bool exact1_11 = pset_b32(PAT_ALL);  // #5482
            pmov(exact1_11, exact1_11_state);  // #5483
            const int32_t q1_11 = (int32_t)(q1_11_state);  // #5484
            vector_bool above_6 = pset_b32(PAT_ALL);  // #4019
            vcmps_ge(above_6, cols, (int32_t)(q0_5 - 1), pset_b8(PAT_ALL));  // #705 #4020
            vector_bool below_6 = pset_b32(PAT_ALL);  // #4021
            vcmps_lt(below_6, cols, (int32_t)(q1_11 + 2), pset_b8(PAT_ALL));  // #706 #4022
            vector_bool diag_5 = pset_b32(PAT_ALL);  // #4023
            pand(diag_5, above_6, below_6, pset_b8(PAT_ALL));  // #4024
            vector_bool forced_5 = pset_b32(PAT_ALL);  // #4025
            por(forced_5, sink, diag_5, pset_b8(PAT_ALL));  // #4026
            vector_bool mask_or_5 = pset_b32(PAT_ALL);  // #4027
            por(mask_or_5, exact0_5, exact1_11, pset_b8(PAT_ALL));  // #4028
            vector_bool exact_10 = pset_b32(PAT_ALL);  // #4029
            por(exact_10, forced_5, mask_or_5, pset_b8(PAT_ALL));  // #4030
            vector_bool mask_not_5 = pset_b32(PAT_ALL);  // #4031
            pnot(mask_not_5, exact_10, pset_b8(PAT_ALL));  // #4032
            vector_bool approx_5 = pset_b32(PAT_ALL);  // #4033
            pand(approx_5, valid, mask_not_5, pset_b8(PAT_ALL));  // #4034
            __ubuf__ uint64_t* view_15 = (__ubuf__ uint64_t*)((__ubuf__ uint8_t*)bits + (160));  // #717
            vector_bool mask_pack_10 = pset_b32(PAT_ALL);  // #4035
            ppack(mask_pack_10, approx_5, LOWER);  // #4036
            vector_bool mask_pack_11 = pset_b32(PAT_ALL);  // #4037
            ppack(mask_pack_11, mask_pack_10, LOWER);  // #4038
            psts(mask_pack_11, (__ubuf__ uint32_t*)view_15, 0, NORM);  // #4039
            vector_bool exact_11 = pset_b32(PAT_ALL);  // #4040
            pand(exact_11, valid, exact_10, pset_b8(PAT_ALL));  // #4041
            vector_s32 squeeze_5;  // #4042
            vsqz(squeeze_5, cols, exact_11, MODE_NO_STORED);  // #4043
            vector_u16 packed_5;  // #4044
            vpack(packed_5, squeeze_5, LOWER);  // #4045
            __ubuf__ uint16_t* view_16 = (__ubuf__ uint16_t*)((__ubuf__ uint8_t*)indices + (1280));  // #724
            vsts((vector_u16&)packed_5, (__ubuf__ uint16_t*)view_16, 0, NORM_B16, pset_b8(PAT_ALL));  // #4046
            vector_f32 select_5;  // #4047
            vsel(select_5, one, zero, exact_11);  // #4048
            vector_f32 length_5;  // #4049
            vcadd(length_5, select_5, pset_b8(PAT_ALL), MODE_ZEROING);  // #4050
            __ubuf__ float* view_17 = (__ubuf__ float*)((__ubuf__ uint8_t*)lengths + (160));  // #728
            vsts((vector_u32&)length_5, (__ubuf__ uint32_t*)view_17, 0, ONEPT_B32, pset_b8(PAT_ALL));  // #4051
        }
        if (6 < rows) {  // #731 #774
            const int32_t q0_6 = local_base + 12;  // #732
            vector_f32 load_12;  // #4052
            vlds(load_12, (__ubuf__ float*)(score + (768)), 0, NORM);  // #4053
            vector_f32 score0_6;  // #4054
            vmuls(score0_6, load_12, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4055
            vector_f32 cutoff0_6;  // #4056
            vlds(cutoff0_6, (__ubuf__ float*)(cutoffs + (12)), 0, BRC_B32);  // #4057
            vector_bool exact0_6 = pset_b32(PAT_ALL);  // #4058
            vcmp_gt(exact0_6, score0_6, cutoff0_6, pset_b8(PAT_ALL));  // #4059
            const int32_t add_12 = q0_6 + 1;  // #738
            const bool cmp_13 = add_12 < blocks;  // #739
            vector_bool exact1_13_state = pset_b32(PAT_ALL);  // #5485
            int32_t q1_13_state = 0;  // #5486
            if (cmp_13) {  // #748
                vector_f32 load_13;  // #4060
                vlds(load_13, (__ubuf__ float*)(score + (832)), 0, NORM);  // #4061
                vector_f32 score1_6;  // #4062
                vmuls(score1_6, load_13, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4063
                vector_f32 cutoff1_6;  // #4064
                vlds(cutoff1_6, (__ubuf__ float*)(cutoffs + (13)), 0, BRC_B32);  // #4065
                vector_bool exact1_12 = pset_b32(PAT_ALL);  // #4066
                vcmp_gt(exact1_12, score1_6, cutoff1_6, pset_b8(PAT_ALL));  // #4067
                pmov(exact1_13_state, exact1_12);  // #5487
                q1_13_state = add_12;  // #5488
            } else {
                pmov(exact1_13_state, exact0_6);  // #5489
                q1_13_state = q0_6;  // #5490
            }
            vector_bool exact1_13 = pset_b32(PAT_ALL);  // #5491
            pmov(exact1_13, exact1_13_state);  // #5492
            const int32_t q1_13 = (int32_t)(q1_13_state);  // #5493
            vector_bool above_7 = pset_b32(PAT_ALL);  // #4068
            vcmps_ge(above_7, cols, (int32_t)(q0_6 - 1), pset_b8(PAT_ALL));  // #749 #4069
            vector_bool below_7 = pset_b32(PAT_ALL);  // #4070
            vcmps_lt(below_7, cols, (int32_t)(q1_13 + 2), pset_b8(PAT_ALL));  // #750 #4071
            vector_bool diag_6 = pset_b32(PAT_ALL);  // #4072
            pand(diag_6, above_7, below_7, pset_b8(PAT_ALL));  // #4073
            vector_bool forced_6 = pset_b32(PAT_ALL);  // #4074
            por(forced_6, sink, diag_6, pset_b8(PAT_ALL));  // #4075
            vector_bool mask_or_6 = pset_b32(PAT_ALL);  // #4076
            por(mask_or_6, exact0_6, exact1_13, pset_b8(PAT_ALL));  // #4077
            vector_bool exact_12 = pset_b32(PAT_ALL);  // #4078
            por(exact_12, forced_6, mask_or_6, pset_b8(PAT_ALL));  // #4079
            vector_bool mask_not_6 = pset_b32(PAT_ALL);  // #4080
            pnot(mask_not_6, exact_12, pset_b8(PAT_ALL));  // #4081
            vector_bool approx_6 = pset_b32(PAT_ALL);  // #4082
            pand(approx_6, valid, mask_not_6, pset_b8(PAT_ALL));  // #4083
            __ubuf__ uint64_t* view_18 = (__ubuf__ uint64_t*)((__ubuf__ uint8_t*)bits + (192));  // #761
            vector_bool mask_pack_12 = pset_b32(PAT_ALL);  // #4084
            ppack(mask_pack_12, approx_6, LOWER);  // #4085
            vector_bool mask_pack_13 = pset_b32(PAT_ALL);  // #4086
            ppack(mask_pack_13, mask_pack_12, LOWER);  // #4087
            psts(mask_pack_13, (__ubuf__ uint32_t*)view_18, 0, NORM);  // #4088
            vector_bool exact_13 = pset_b32(PAT_ALL);  // #4089
            pand(exact_13, valid, exact_12, pset_b8(PAT_ALL));  // #4090
            vector_s32 squeeze_6;  // #4091
            vsqz(squeeze_6, cols, exact_13, MODE_NO_STORED);  // #4092
            vector_u16 packed_6;  // #4093
            vpack(packed_6, squeeze_6, LOWER);  // #4094
            __ubuf__ uint16_t* view_19 = (__ubuf__ uint16_t*)((__ubuf__ uint8_t*)indices + (1536));  // #768
            vsts((vector_u16&)packed_6, (__ubuf__ uint16_t*)view_19, 0, NORM_B16, pset_b8(PAT_ALL));  // #4095
            vector_f32 select_6;  // #4096
            vsel(select_6, one, zero, exact_13);  // #4097
            vector_f32 length_6;  // #4098
            vcadd(length_6, select_6, pset_b8(PAT_ALL), MODE_ZEROING);  // #4099
            __ubuf__ float* view_20 = (__ubuf__ float*)((__ubuf__ uint8_t*)lengths + (192));  // #772
            vsts((vector_u32&)length_6, (__ubuf__ uint32_t*)view_20, 0, ONEPT_B32, pset_b8(PAT_ALL));  // #4100
        }
        if (7 < rows) {  // #775 #818
            const int32_t q0_7 = local_base + 14;  // #776
            vector_f32 load_14;  // #4101
            vlds(load_14, (__ubuf__ float*)(score + (896)), 0, NORM);  // #4102
            vector_f32 score0_7;  // #4103
            vmuls(score0_7, load_14, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4104
            vector_f32 cutoff0_7;  // #4105
            vlds(cutoff0_7, (__ubuf__ float*)(cutoffs + (14)), 0, BRC_B32);  // #4106
            vector_bool exact0_7 = pset_b32(PAT_ALL);  // #4107
            vcmp_gt(exact0_7, score0_7, cutoff0_7, pset_b8(PAT_ALL));  // #4108
            const int32_t add_14 = q0_7 + 1;  // #782
            const bool cmp_15 = add_14 < blocks;  // #783
            vector_bool exact1_15_state = pset_b32(PAT_ALL);  // #5494
            int32_t q1_15_state = 0;  // #5495
            if (cmp_15) {  // #792
                vector_f32 load_15;  // #4109
                vlds(load_15, (__ubuf__ float*)(score + (960)), 0, NORM);  // #4110
                vector_f32 score1_7;  // #4111
                vmuls(score1_7, load_15, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4112
                vector_f32 cutoff1_7;  // #4113
                vlds(cutoff1_7, (__ubuf__ float*)(cutoffs + (15)), 0, BRC_B32);  // #4114
                vector_bool exact1_14 = pset_b32(PAT_ALL);  // #4115
                vcmp_gt(exact1_14, score1_7, cutoff1_7, pset_b8(PAT_ALL));  // #4116
                pmov(exact1_15_state, exact1_14);  // #5496
                q1_15_state = add_14;  // #5497
            } else {
                pmov(exact1_15_state, exact0_7);  // #5498
                q1_15_state = q0_7;  // #5499
            }
            vector_bool exact1_15 = pset_b32(PAT_ALL);  // #5500
            pmov(exact1_15, exact1_15_state);  // #5501
            const int32_t q1_15 = (int32_t)(q1_15_state);  // #5502
            vector_bool above_8 = pset_b32(PAT_ALL);  // #4117
            vcmps_ge(above_8, cols, (int32_t)(q0_7 - 1), pset_b8(PAT_ALL));  // #793 #4118
            vector_bool below_8 = pset_b32(PAT_ALL);  // #4119
            vcmps_lt(below_8, cols, (int32_t)(q1_15 + 2), pset_b8(PAT_ALL));  // #794 #4120
            vector_bool diag_7 = pset_b32(PAT_ALL);  // #4121
            pand(diag_7, above_8, below_8, pset_b8(PAT_ALL));  // #4122
            vector_bool forced_7 = pset_b32(PAT_ALL);  // #4123
            por(forced_7, sink, diag_7, pset_b8(PAT_ALL));  // #4124
            vector_bool mask_or_7 = pset_b32(PAT_ALL);  // #4125
            por(mask_or_7, exact0_7, exact1_15, pset_b8(PAT_ALL));  // #4126
            vector_bool exact_14 = pset_b32(PAT_ALL);  // #4127
            por(exact_14, forced_7, mask_or_7, pset_b8(PAT_ALL));  // #4128
            vector_bool mask_not_7 = pset_b32(PAT_ALL);  // #4129
            pnot(mask_not_7, exact_14, pset_b8(PAT_ALL));  // #4130
            vector_bool approx_7 = pset_b32(PAT_ALL);  // #4131
            pand(approx_7, valid, mask_not_7, pset_b8(PAT_ALL));  // #4132
            __ubuf__ uint64_t* view_21 = (__ubuf__ uint64_t*)((__ubuf__ uint8_t*)bits + (224));  // #805
            vector_bool mask_pack_14 = pset_b32(PAT_ALL);  // #4133
            ppack(mask_pack_14, approx_7, LOWER);  // #4134
            vector_bool mask_pack_15 = pset_b32(PAT_ALL);  // #4135
            ppack(mask_pack_15, mask_pack_14, LOWER);  // #4136
            psts(mask_pack_15, (__ubuf__ uint32_t*)view_21, 0, NORM);  // #4137
            vector_bool exact_15 = pset_b32(PAT_ALL);  // #4138
            pand(exact_15, valid, exact_14, pset_b8(PAT_ALL));  // #4139
            vector_s32 squeeze_7;  // #4140
            vsqz(squeeze_7, cols, exact_15, MODE_NO_STORED);  // #4141
            vector_u16 packed_7;  // #4142
            vpack(packed_7, squeeze_7, LOWER);  // #4143
            __ubuf__ uint16_t* view_22 = (__ubuf__ uint16_t*)((__ubuf__ uint8_t*)indices + (1792));  // #812
            vsts((vector_u16&)packed_7, (__ubuf__ uint16_t*)view_22, 0, NORM_B16, pset_b8(PAT_ALL));  // #4144
            vector_f32 select_7;  // #4145
            vsel(select_7, one, zero, exact_15);  // #4146
            vector_f32 length_7;  // #4147
            vcadd(length_7, select_7, pset_b8(PAT_ALL), MODE_ZEROING);  // #4148
            __ubuf__ float* view_23 = (__ubuf__ float*)((__ubuf__ uint8_t*)lengths + (224));  // #816
            vsts((vector_u32&)length_7, (__ubuf__ uint32_t*)view_23, 0, ONEPT_B32, pset_b8(PAT_ALL));  // #4149
        }
    }
}
