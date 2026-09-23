// C3D8RLGConstants.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <array>

// -------------------------------------------------------------------
// **C3D8R 大变形 (NLGEOM) 常量**
// 移植自 extern/vuel/src/uel_constants.for（MAT_MODEL=0 生产路径相关的
// 编译期开关与查表常量）。诊断开关（DUMP_*、WRITE_DEBUG_CSV）与第二期
// 超弹性开关（HYPER53_*、USE_ASQBI_STAB 等）不在移植范围内。
// -------------------------------------------------------------------

namespace c3d8r_lg {

inline constexpr double kOneOverEight = 1.0 / 8.0;
inline constexpr double kWG = 8.0;  // 单点积分权重系数 (F_VOL = DETJ * WG)

// T07 LG review (2026-09-20) 修复开关，语义必须与 uel_constants.for 保持一致：
// - kUseRefbarStressUpdate: 偏应变与自旋由参考均值变形梯度增量
//   H_ref = dF_bar * F_bar_mid^-1 生成，体积应变保留真实体积平均梯度。
inline constexpr bool kUseRefbarStressUpdate = true;
// - kUseReferenceSplitMeanforce: 均值内力按 f = V*(B_dev s_dev^T + p Bv)
//   参考分裂组装，消除翘曲参考构形上均匀应力状态的沙漏泄漏。
inline constexpr bool kUseReferenceSplitMeanforce = true;
// 多点 Jacobian 映射（MS_H8_ESS 混合策略）。vuel 生产为 false。
inline constexpr bool kUseMultipointJacobian = false;

// 沙漏形状向量 h (8x4)，列主序语义与 Fortran reshape 一致：
// H_VECTORS(A, i) = kHVectors[i][A]
inline constexpr std::array<std::array<double, 8>, 4> kHVectors{{
    {{ 1.0, -1.0,  1.0, -1.0,  1.0, -1.0,  1.0, -1.0}},
    {{ 1.0, -1.0, -1.0,  1.0, -1.0,  1.0,  1.0, -1.0}},
    {{ 1.0,  1.0, -1.0, -1.0, -1.0, -1.0,  1.0,  1.0}},
    {{-1.0,  1.0, -1.0,  1.0,  1.0, -1.0,  1.0, -1.0}},
}};

// 节点参数坐标 XiI(8,3)：XiI(A, j) = kXiI[j][A]
inline constexpr std::array<std::array<double, 8>, 3> kXiI{{
    {{-1.0, 1.0,  1.0, -1.0, -1.0, 1.0,  1.0, -1.0}},
    {{-1.0, -1.0, 1.0,  1.0, -1.0, -1.0, 1.0,  1.0}},
    {{-1.0, -1.0, -1.0, -1.0, 1.0,  1.0,  1.0,  1.0}},
}};

}  // namespace c3d8r_lg
