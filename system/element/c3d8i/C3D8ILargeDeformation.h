// C3D8ILargeDeformation.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */

#pragma once

#include "components/element_state_components.h"
#include "element/ElementFailure.h"
#include "element/GeometryStressSource.h"

// -------------------------------------------------------------------
// **C3D8I 大变形 (NLGEOM) 单元内核 — 8 高斯点 Hughes-Winget 中点增量
//   + 当前构形不相容模式 (13 个内部自由度逐增量静力凝聚)**
//
// 首版目标: 让 C3D8I + NLGEOM 能被求解、被输出并进入与 Abaqus 的结果
// 对比阶段, 不追求与 Abaqus 逐点一致。已知简化见下方「首版限制」。
//
// 算法约定 (与 c3d8_lg / 小应变 C3D8I 核同源):
//   - 8 个高斯点 (2x2x2, IP 编号与 Abaqus 六面体一致: ζ 外层、η 中层、
//     ξ 内层), 每点独立运动学与 Cauchy 应力历史;
//   - 增量运动学: x_mid = x_n + (u_trial - u_n)/2, H = grad_mid(Δu),
//     de_u = sym(H) (Voigt 工程剪), W = skew(H),
//     dR = (I - W/2)^-1 (I + W/2) (Cayley 旋转);
//   - 不相容模式 (Abaqus Theory "Continuum elements with incompatible
//     modes", 几何非线性一节): 不相容模式加在**增量变形梯度**上,
//       ΔF̄ = ΔF + ΔF̃,  ΔF̃(ξ) = Δα_i·[j(0)/j(ξ)]|_t·ξ_i·t_t⁻¹
//                          + Δβ_l·[j(0)/j(ξ)]|_t·ϑ_l·I,
//     其中 t_t = ∂x_t/∂ξ|ξ=0 与 j(ξ)|_t = det(∂x_t/∂ξ) 均取**增量起点**
//     构形 (Abaqus 理论约定), 体积因子 j(0)/j(ξ) 保证 ∫G̃ dV ≡ 0;
//   - 增强模式参与中点运动学与应力旋转: 记 ΔF̃_p/ΔF̃_v 为主/体积模态的
//     增强梯度, F_p = ΔF + ΔF̃_p, 则
//       L  = (F_p - I)·((I + F_p)/2)^{-1} + ΔF̃_v   (中点梯度)
//       dR = (I - skew(L)/2)^{-1}(I + skew(L)/2)   (Cayley 旋转)
//       C  = B_q(t_t⁻¹·((I + F_p)/2)^{-1})          (中点构形增强应变矩阵)
//       e  = L - C·Δq                              (协调应变增量)
//   - 内部自由度凝聚 (增量起点构形虚功, 同 Abaqus 理论在起点体积上
//     积分): Σ_ip detJ_n·Tᵀ·σ_trial = 0,
//     σ_trial = dR σ_n dRᵀ + C_mat:e, 投影矩阵取**增量末端**的增强主
//     变形梯度逆 T = B_q(t_t⁻¹·F_p^{-1}) (体积模态列不变)。应力增量用
//     中点矩阵 C, 虚功投影用末端矩阵 T, 二者不可混用;
//     L、dR、C、T 都依赖 Δq, 故对 Δq 做不动点迭代 (13x13 一般 LU: Kqq =
//     Σ w·Tᵀ·C_mat·C 中 T 取增量末端、C 取中点, 一般非对称; 收敛准则
//     kCondenseTol, 未收敛按 cutback 处理)。收敛后在最终 Δq 处校核凝聚平衡
//     残量 Σ_ip detJ_n·Tᵀ·σ_trial (相对容差 kCondenseResTol + 舍入噪声地板
//     kCondenseResNoise·eps·Σ w·|T|ᵀ·(|D| + |σ_rot|)), 超限同样 cutback;
//   - 内力 (当前构形 Cauchy 格式): f_Aa = Σ_ip detJ_end·σ_aj·∂N_A/∂x_j;
//   - 切线: 37 自由度解析空间切线 (u 24 + 增强主模态 9 + 增强体积模态 4)
//     + 13 个内部自由度的 Schur 凝聚, 外部装配仍只接收 24×24 矩阵; 全部块
//     统一取终点构形权重 detJ_end, 增强主模态梯度取终点增强梯度
//     t_n⁻¹·F_p⁻¹, 增强体积模态只贡献材料刚度 (首版假设, 见
//     C3D8ILargeDeformation.cpp 的 c3d8i_lg_analytic_tangent); 几何项的应力由
//     GeometryStressSource 选择 (试算应力或旋转后的收敛应力), 在凝聚之前选取,
//     内力与材料切线始终取完整试算应力;
//   - **累计总变形梯度** (Abaqus 理论: F̄(n+1) = ΔF̄(n+1)·…·ΔF̄(1)):
//     逐 IP 累乘 ΔF̄ = ΔF + ΔF̃。协调部分 ΔF = ∂x_{n+1}/∂x_n = I + G
//     (G = ∂Δu/∂x_n 取增量起点构形梯度); 由 J_mid = (I + G/2)·J_n 得
//     H = G·(I + G/2)^{-1}, 故沿用中点梯度 H 的等价表达式为
//       ΔF = (I + H/2)·(I - H/2)^{-1}
//     纯转动下 H 反对称, 该式退化为 Cayley 正交旋转; 直接取 I + H 会在
//     转动平面内引入长度放大, 把刚体转动累计成假应变。ΔF̃ 为完整增强
//     梯度张量。结果存入 Component::C3D8ILGState::fbar, 是继续
//     计算所必需的历史量;
//   - trial 状态写 Component::C3D8ILGState (8 IP Cauchy 应力 S、累计
//     F̄、空间对数应变 LE、当前体积 EVOL)。LE 由**累计 F̄** 得到
//     (0.5 log(F̄F̄ᵀ)), 因而包含不相容模式的贡献; 只用节点位移构造的
//     F = I + ∇_X u 会保留本应被体积增强模式抵消的局部体积变化。
//
// 几何护栏: 起点/中点/终点构形任一 IP detJ 非有限/非正或相对 Hadamard
// 上界近奇异, 或增量起点构形中心 Jacobian 退化, 或累计 F̄ 的行列式
// 非有限/非正 -> eval_ok=false -> 调用方 cutback (对应 UEL pnewdt 语义)。
//
// 首版限制 (实现取舍, 不是隐含语义):
//   1. 体积模态 β 按小应变核的加性方式进入应变增量与 ΔF̃ (未采用
//      Abaqus 的乘性 exp(Σ Δβ_l·[j(0)/j(ξ)]|_t·ϑ_l) 形式);
//   2. 材料为小应变各向同性线弹性 D(E, ν) 的客观增量 (hypoelastic),
//      无中间构形 push-forward; 超弹材料由准备阶段拒绝;
//   3. 凝聚虚功的积分权重仍取增量起点 detJ_n, 节点内力仍按当前构形
//      (detJ_end, ∂N_A/∂x_j|_end) 组装, 未随投影矩阵一起推到增量末端;
//   4. 内部自由度凝聚是不动点迭代而非牛顿迭代, 收敛判据为相对 max|Δq|
//      的变化量 (kCondenseTol), 上限 kMaxCondenseIter, 未收敛按 cutback;
//      变化量判据自洽不蕴含增强模式平衡方程成立, 故收敛后另校核凝聚平衡
//      残量 (相对容差 kCondenseResTol + 舍入噪声地板), 超限同样按 cutback。
// -------------------------------------------------------------------

namespace c3d8i_lg {

/**
 * @brief 几何切线 (初始应力刚度) 使用的应力来源
 * @details 公共数值语义见 element::GeometryStressSource; 本内核实现该选择:
 *          本增量尚未做过线性求解时几何切线只用旋转后的收敛应力
 *          σᵣ = dR σₙ dRᵀ，之后的求解才用含弹性增量的完整试算应力。
 *          两种情况下内力与材料切线相同。应力在 Schur 凝聚之前选取, 因此
 *          Kᵤᵤ、Kᵤq、Kqq 的几何块都使用同一个选中的应力。
 */
using GeometryStressSource = element::GeometryStressSource;

struct C3D8ILGElementResult {
    element::ElementFailure evaluation_failure;  // 单元求值失败（几何/运动学/凝聚等）
    bool eval_ok = false;  // false -> 调用方按 evaluation_failure 处置（可缩步或终止）
    bool tangent_valid = false;  // need_tangent 且成功计算时为 true
    double ke[24 * 24] = {};     // row-major 切线刚度 K_t
    double f_int[24] = {};       // 内力（正号，对应 UEL rhs 的相反数）
    Component::C3D8ILGState trial;  // 收敛候选状态（NEED_STATE_UPDATE 语义）
};

/**
 * @brief 计算 C3D8I 单元的大变形 (NLGEOM) 内力、切线与逐 IP trial 状态
 * @param coords0  初始坐标，node-major（A*3+i），24 个 double
 * @param u_trial  增量终点试位移（总位移），node-major
 * @param u_n      增量起点总位移（HW 增量运动学的已提交构形），node-major
 * @param state_n  增量起点的收敛状态（sigma_n 取自 state_n.stress[ip]，
 *                 累计 F̄ 取自 state_n.fbar[ip]；首增量为零状态）
 * @param E, nu    线弹性材料参数
 * @param need_tangent   是否计算切线（Newton 残差阶段可为 false）
 * @param geometry_stress 几何切线使用的应力来源（见 GeometryStressSource）；
 *                        由分析流程按增量内线性求解计数选择
 * @return 结果结构体；eval_ok=false 时其余输出无意义
 */
C3D8ILGElementResult compute_c3d8i_lg_element(
    const double* coords0,
    const double* u_trial,
    const double* u_n,
    const Component::C3D8ILGState& state_n,
    double E, double nu,
    bool need_tangent,
    GeometryStressSource geometry_stress = GeometryStressSource::TrialStress);

}  // namespace c3d8i_lg
