// system/element/GeometryStressSource.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

/**
 * @brief 非线性切线计算的公共数值语义: 几何切线 (初始应力刚度) 的应力来源
 * @details 这是被多个单元公式共享的数值概念, 不属于任何具体公式 (P1/P4)。
 *          语义依据 Abaqus/Standard 的材料阶段控制: 控制字段
 *          ctrl[+0x11c] ← count[+0x68] <= 1 ? 2 : 1 —— 本增量尚未做过线性
 *          求解时几何切线只用旋转后的收敛应力 σᵣ = dR σₙ dRᵀ, 之后的求解
 *          才用含弹性增量的完整试算应力。两种情况下内力与材料切线 (BᵀDB)
 *          相同, 只有几何切线不同。
 *          依据: abaqus-research 2026-12-11-t05-lbricd-stress-origin 与
 *          2026-12-11-t05-ctrl11c-writer (T05, R2019x)。
 *
 *          职责划分 (P4/P6):
 *            - 分析流程 (Newton) 决定当前迭代需要哪种线性化;
 *            - 装配层传递计算请求;
 *            - 单元内核实现相应的几何刚度计算, 或声明自己沿用自身的切线规则;
 *            - 准备阶段明确哪些公式支持这种选择 (formulation::
 *              supports_geometry_stress_source)。
 */
namespace element {

enum class GeometryStressSource {
    /// 含弹性增量的完整试算应力
    TrialStress,
    /// 旋转后的收敛应力 (不含本增量弹性增量)
    RotatedCommittedStress
};

}  // namespace element
