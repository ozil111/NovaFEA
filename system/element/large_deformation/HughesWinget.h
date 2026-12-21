// system/element/large_deformation/HughesWinget.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include <Eigen/Dense>

/**
 * @brief 三维实体大变形单元的公共增量运动学与 Cauchy 应力更新算子
 * @details 适用范围: 线弹性材料的三维实体大变形单元 (C3D8R / C3D8 / C3D8I /
 *          C3D10 及后续同族单元) 共享的 Hughes-Winget 中点增量格式。
 *          单元之间的差别只在「中点增量梯度 H 与应变增量 de 如何构造」
 *          (逐积分点梯度、均值场梯度、参考均值梯度推前、不相容模式增强梯度),
 *          运动学与应力更新本身是同一套表达式。
 *
 *          约定 (与各单元内核既有实现一致):
 *            - Voigt 顺序 [11,22,33,12,23,13]; 应变用工程剪, 应力剪分量为张量分量;
 *            - Cayley 旋转 dR = (I - W/2)^-1 (I + W/2), W = skew(H);
 *            - Cauchy 应力增量更新 σ = dR σ_n dRᵀ + C : de。
 *
 *          职责划分 (P4): 单元负责准备梯度、权重与历史量; 本模块只做纯数值
 *          计算, 不依赖 EnTT、单元编号与单元类型。
 */
namespace element::large_deformation {

using Mat3 = Eigen::Matrix3d;
using Vec3 = Eigen::Vector3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;

/**
 * @brief 对称张量 -> Voigt 应变增量 [11,22,33,12,23,13]（工程剪）
 * @param h 增量梯度张量（只取对称部分）
 */
Vec6 symmetric_strain_increment(const Mat3& h);

/**
 * @brief 对称张量 -> Voigt 应力 [11,22,33,12,23,13]（剪分量为张量分量）
 */
Vec6 stress_to_voigt(const Mat3& s);

/**
 * @brief Voigt 应力 [11,22,33,12,23,13] -> 对称张量
 */
Mat3 stress_from_voigt(const Vec6& s);

/**
 * @brief Cayley 旋转 dR = (I - W/2)^-1 (I + W/2), W = skew(H)
 * @param h 中点增量梯度（自旋张量取其反对称部分）
 */
Mat3 cayley_rotation(const Mat3& h);

/**
 * @brief 一次 Hughes-Winget 更新的全部结果
 */
struct HughesWingetUpdate {
    Mat3 rotation = Mat3::Identity();      ///< Cayley 旋转 dR
    Mat3 rotated_stress = Mat3::Zero();    ///< 旋转后的收敛应力 dR σ_n dRᵀ（不含本增量弹性增量）
    Mat3 trial_stress = Mat3::Zero();      ///< 完整试算应力 dR σ_n dRᵀ + C : de
    Vec6 strain_increment = Vec6::Zero();  ///< 本增量应变增量 de（工程剪）
};

/**
 * @brief 由旋转、应变增量与已提交应力做 Cauchy 应力增量更新
 * @param rotation         Cayley 旋转 dR
 * @param strain_increment 应变增量 de（Voigt 工程剪），可含单元特有的体积修正
 * @param committed_stress 已提交（增量起点）Cauchy 应力 σ_n
 * @param d                材料矩阵 D（Voigt，工程剪）
 */
HughesWingetUpdate update_stress(const Mat3& rotation,
                                 const Vec6& strain_increment,
                                 const Mat3& committed_stress,
                                 const Mat6& d);

/**
 * @brief 由中点增量梯度直接做运动学与应力更新（de = sym(H) 的常规情形）
 * @param midpoint_gradient 中点构形增量梯度 H = grad_mid(Δu)
 * @param committed_stress  已提交（增量起点）Cauchy 应力 σ_n
 * @param d                 材料矩阵 D（Voigt，工程剪）
 */
HughesWingetUpdate update_stress(const Mat3& midpoint_gradient,
                                 const Mat3& committed_stress,
                                 const Mat6& d);

}  // namespace element::large_deformation
