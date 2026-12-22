// system/element/large_deformation/SpatialOperator.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "element/large_deformation/HughesWinget.h"

/**
 * @brief 终点构形的公共虚功算子: 节点内力与解析材料切线块
 * @details 四种大变形单元的空间离散差异可以归结为每个积分点、每个节点 A 的
 *          两个空间梯度:
 *            - g_A: 偏应变部分使用的空间梯度;
 *            - v_A: 体积应变部分使用的空间梯度。
 *          记 p = tr(σ)/3、s = σ − p·I, 则节点内力统一为
 *
 *              f_A = w · ( s·g_A + p·v_A )
 *
 *          同一组梯度给出统一的应变算子
 *
 *              B̄_A = B(g_A) + (1/3)·m·(v_A − g_A)ᵀ,  m = (1,1,1,0,0,0)ᵀ
 *
 *          与材料切线块
 *
 *              K_AB^mat = w · B̄_Aᵀ · D · B̄_B
 *
 *          g_A = v_A 时两式分别退化为 f_A = w·σ·g_A 与标准 BᵀDB（普通全积分单元）。
 *
 *          典型取值:
 *            - C3D8R: g = 参考均值梯度按 F̄ 推前, v = 当前体积平均梯度;
 *            - C3D8 : g = 当前积分点梯度,     v = 当前体积平均梯度;
 *            - C3D8I 外部自由度 / C3D10: g = v = 当前积分点梯度。
 *
 *          职责划分 (P4): 单元负责准备梯度与积分权重; 本模块只做纯数值计算。
 */
namespace element::large_deformation {

/**
 * @brief 单个节点的内力贡献 f_A = w·(s·g_A + p·v_A)
 * @param sigma                当前构形 Cauchy 应力 σ（对称）
 * @param deviatoric_gradient  偏应变梯度 g_A
 * @param volumetric_gradient  体积应变梯度 v_A
 * @param w                    积分权重（已含 detJ 与单元体积修正）
 */
Vec3 internal_force(const Mat3& sigma, const Vec3& deviatoric_gradient,
                    const Vec3& volumetric_gradient, double w);

/**
 * @brief 单个节点列的 B̄ 算子（6×3，列 a 对应节点分量 a）
 * @details 行序 [11,22,33,12,23,13]（工程剪），与各单元既有 B̄ 构造一致。
 */
Eigen::Matrix<double, 6, 3> bbar_columns(const Vec3& deviatoric_gradient,
                                         const Vec3& volumetric_gradient);

/**
 * @brief 解析材料切线块 K_AB^mat = w·B̄_Aᵀ·D·B̄_B
 * @param g_a, v_a  节点 A 的偏应变梯度与体积应变梯度
 * @param g_b, v_b  节点 B 的偏应变梯度与体积应变梯度
 * @param d         材料矩阵 D（Voigt，工程剪）
 * @param w         积分权重
 */
Mat3 material_tangent_block(const Vec3& g_a, const Vec3& v_a,
                            const Vec3& g_b, const Vec3& v_b,
                            const Mat6& d, double w);

/**
 * @brief 任意列数应变矩阵的材料刚度累加 K += w·Bᵀ·D·B
 * @details 各单元的应变矩阵列数不同 (C3D8R/C3D8 6×24、C3D10 6×30、
 *          C3D8I 6×37)，向量模式与标量模式 (C3D8I 增强体积模态) 可混在
 *          同一个 B 中，统一用同一个材料刚度累加接口。
 * @param b  应变矩阵 B（6×N，Voigt 行序 [11,22,33,12,23,13]，工程剪）
 * @param d  材料矩阵 D（Voigt，工程剪）
 * @param w  积分权重
 * @param k  累加目标（+= w·Bᵀ·D·B）
 */
template <int N>
void accumulate_material_tangent(const Eigen::Matrix<double, 6, N>& b,
                                 const Mat6& d, double w,
                                 Eigen::Matrix<double, N, N>& k) {
    k.noalias() += w * (b.transpose() * (d * b));
}

}  // namespace element::large_deformation
