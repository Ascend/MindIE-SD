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

__aicore__ inline void fill_invalid_scores(__ubuf__ float* score, uint64_t bits0, uint64_t bits1)
{
    __VEC_SCOPE__
    {
        vector_f32 neg;  // #4515
        vbr(neg, (float)((-__builtin_inff())));  // #4516
        const uint32_t mask0 = (uint32_t)(bits0 >> 0ULL);  // #1689 #1690
        const uint32_t mask1 = (uint32_t)(bits1 >> 0ULL);  // #1691 #1692
        for (uint16_t block = 0; block < 8; block += 1) {  // #5576
            const int32_t mul = block * 4;  // #1693
            if (((mask0 >> mul) & 1U) == 0U) {  // #1696 #1697 #1698 #1703
                __ubuf__ float* view = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((mul * 256)));  // #1701
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view, 0, NORM_B32, pset_b8(PAT_ALL));  // #4517
            }
            if (((mask1 >> mul) & 1U) == 0U) {  // #1704 #1705 #1706 #1713
                __ubuf__ float* view_1 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul + 64) * 256)));  // #1707 #1711
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view_1, 0, NORM_B32, pset_b8(PAT_ALL));  // #4518
            }
            const int32_t bit_1 = (block * 4) + 1;  // #1714 #1715
            if (((mask0 >> bit_1) & 1U) == 0U) {  // #1717 #1718 #1719 #1724
                __ubuf__ float* view_2 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((bit_1 * 256)));  // #1722
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view_2, 0, NORM_B32, pset_b8(PAT_ALL));  // #4519
            }
            if (((mask1 >> bit_1) & 1U) == 0U) {  // #1725 #1726 #1727 #1734
                __ubuf__ float* view_3 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((bit_1 + 64) * 256)));  // #1728 #1732
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view_3, 0, NORM_B32, pset_b8(PAT_ALL));  // #4520
            }
            const int32_t bit_2 = (block * 4) + 2;  // #1735 #1736
            if (((mask0 >> bit_2) & 1U) == 0U) {  // #1738 #1739 #1740 #1745
                __ubuf__ float* view_4 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((bit_2 * 256)));  // #1743
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view_4, 0, NORM_B32, pset_b8(PAT_ALL));  // #4521
            }
            if (((mask1 >> bit_2) & 1U) == 0U) {  // #1746 #1747 #1748 #1755
                __ubuf__ float* view_5 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((bit_2 + 64) * 256)));  // #1749 #1753
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view_5, 0, NORM_B32, pset_b8(PAT_ALL));  // #4522
            }
            const int32_t bit_3 = (block * 4) + 3;  // #1756 #1757
            if (((mask0 >> bit_3) & 1U) == 0U) {  // #1759 #1760 #1761 #1766
                __ubuf__ float* view_6 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((bit_3 * 256)));  // #1764
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view_6, 0, NORM_B32, pset_b8(PAT_ALL));  // #4523
            }
            if (((mask1 >> bit_3) & 1U) == 0U) {  // #1767 #1768 #1769 #1776
                __ubuf__ float* view_7 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((bit_3 + 64) * 256)));  // #1770 #1774
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view_7, 0, NORM_B32, pset_b8(PAT_ALL));  // #4524
            }
        }
        const uint32_t mask0_1 = (uint32_t)(bits0 >> 32ULL);  // #1779 #1780
        const uint32_t mask1_1 = (uint32_t)(bits1 >> 32ULL);  // #1781 #1782
        for (uint16_t block_1 = 0; block_1 < 8; block_1 += 1) {  // #5577
            const int32_t mul_4 = block_1 * 4;  // #1783
            const int32_t col_4 = mul_4 + 32;  // #1785
            if (((mask0_1 >> mul_4) & 1U) == 0U) {  // #1786 #1787 #1788 #1793
                __ubuf__ float* view_8 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((col_4 * 256)));  // #1791
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view_8, 0, NORM_B32, pset_b8(PAT_ALL));  // #4525
            }
            if (((mask1_1 >> mul_4) & 1U) == 0U) {  // #1794 #1795 #1796 #1803
                __ubuf__ float* view_9 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((col_4 + 64) * 256)));  // #1797 #1801
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view_9, 0, NORM_B32, pset_b8(PAT_ALL));  // #4526
            }
            const int32_t mul_5 = block_1 * 4;  // #1804
            const int32_t bit_5 = mul_5 + 1;  // #1805
            const int32_t col_5 = mul_5 + 33;  // #1806
            if (((mask0_1 >> bit_5) & 1U) == 0U) {  // #1807 #1808 #1809 #1814
                __ubuf__ float* view_10 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((col_5 * 256)));  // #1812
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view_10, 0, NORM_B32, pset_b8(PAT_ALL));  // #4527
            }
            if (((mask1_1 >> bit_5) & 1U) == 0U) {  // #1815 #1816 #1817 #1824
                __ubuf__ float* view_11 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((col_5 + 64) * 256)));  // #1818 #1822
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view_11, 0, NORM_B32, pset_b8(PAT_ALL));  // #4528
            }
            const int32_t mul_6 = block_1 * 4;  // #1825
            const int32_t bit_6 = mul_6 + 2;  // #1826
            const int32_t col_6 = mul_6 + 34;  // #1827
            if (((mask0_1 >> bit_6) & 1U) == 0U) {  // #1828 #1829 #1830 #1835
                __ubuf__ float* view_12 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((col_6 * 256)));  // #1833
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view_12, 0, NORM_B32, pset_b8(PAT_ALL));  // #4529
            }
            if (((mask1_1 >> bit_6) & 1U) == 0U) {  // #1836 #1837 #1838 #1845
                __ubuf__ float* view_13 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((col_6 + 64) * 256)));  // #1839 #1843
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view_13, 0, NORM_B32, pset_b8(PAT_ALL));  // #4530
            }
            const int32_t mul_7 = block_1 * 4;  // #1846
            const int32_t bit_7 = mul_7 + 3;  // #1847
            const int32_t col_7 = mul_7 + 35;  // #1848
            if (((mask0_1 >> bit_7) & 1U) == 0U) {  // #1849 #1850 #1851 #1856
                __ubuf__ float* view_14 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((col_7 * 256)));  // #1854
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view_14, 0, NORM_B32, pset_b8(PAT_ALL));  // #4531
            }
            if (((mask1_1 >> bit_7) & 1U) == 0U) {  // #1857 #1858 #1859 #1866
                __ubuf__ float* view_15 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((col_7 + 64) * 256)));  // #1860 #1864
                vsts((vector_u32&)neg, (__ubuf__ uint32_t*)view_15, 0, NORM_B32, pset_b8(PAT_ALL));  // #4532
            }
        }
    }
}
