// C3D8RLargeDeformation.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include "components/element_state_components.h"

// -------------------------------------------------------------------
// **C3D8R 大变形 (NLGEOM) 单元内核**
// 移植自 extern/vuel/src/uel_implicit*.for 的 NLGEOM=YES / MAT_MODEL=0
// 生产路径（Puso §5.1 当前构形递推稳定化 + Hughes-Winget 均值场应力更新
// + FD 均值场切线）。与 UEL 的语义映射：
//   UEL rhs    = -f_int
//   UEL amatrx = ke = K_stress(FD) + K_geometry(FD) + K_hg
//                （均值场切线按应力导数与几何导数两条路径分别差分后相加）
//   UEL SVARS  = C3D8LGState（trial 由调用方在增量收敛后提交）
//   UEL pnewdt = geom_ok == false 时由调用方执行 cutback
// -------------------------------------------------------------------

namespace c3d8r_lg {

/**
 * @brief 几何切线 (初始应力刚度) 使用的应力来源
 * @details Abaqus/Standard 由增量内的线性求解计数选择材料阶段的输出
 *          (控制字段 ctrl[+0x11c] ← count[+0x68] <= 1 ? 2 : 1): 本增量尚未
 *          做过线性求解时, 传给 lbricd 的应力只有旋转后的收敛应力; 之后的
 *          求解才用含弹性增量的完整试算应力。两种情况下内力与材料切线
 *          (BᵀDB) 相同, 只有几何切线不同。
 *          依据: abaqus-research 2026-12-11-t05-lbricd-stress-origin 与
 *          2026-12-11-t05-ctrl11c-writer (T05, R2019x)。
 */
enum class GeometryStressSource { TrialStress, RotatedCommittedStress };

struct C3D8LGElementResult {
    bool geom_ok = false;        // false -> 调用方触发 cutback（对应 UEL pnewdt=0.25）
    bool tangent_valid = false;  // need_tangent 且成功计算时为 true
    bool mean_split_valid = false;  // 均值场两条导数路径分项已填充
    double ke[24 * 24] = {};     // row-major 切线刚度 K_t
    double f_int[24] = {};       // 内力（正号，对应 UEL rhs 的相反数）
    // ke = ke_mean_stress + ke_mean_geometry + 增强沙漏切线。
    double ke_mean_stress[24 * 24] = {};
    double ke_mean_geometry[24 * 24] = {};
    Component::C3D8LGState trial;  // 收敛候选状态（NEED_STATE_UPDATE 语义）
};

/**
 * @brief 计算 C3D8R 单元的大变形 (NLGEOM) 内力、切线与 trial 状态
 * @param coords0  初始坐标，node-major（A*3+i），24 个 double
 * @param u_trial  增量终点试位移（总位移），node-major
 * @param u_n      增量起点总位移（收敛值），node-major
 * @param state_n  增量起点的收敛状态（对应 UEL SVARS）
 * @param E, nu    线弹性材料参数（MAT_MODEL=0）
 * @param invert_method  EAS K_aa 求逆方式：0=全逆，1=对角逆（props(2)）
 * @param need_tangent   是否计算切线（Newton 残差阶段可为 false）
 * @param geometry_stress 几何切线使用的应力来源（见 GeometryStressSource）；
 *                        由分析流程按增量内线性求解计数选择
 * @return 结果结构体；geom_ok=false 时其余输出无意义
 */
C3D8LGElementResult compute_c3d8r_lg_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const Component::C3D8LGState& state_n,
    double E, double nu,
    int invert_method,
    bool need_tangent,
    GeometryStressSource geometry_stress = GeometryStressSource::TrialStress);

}  // namespace c3d8r_lg
