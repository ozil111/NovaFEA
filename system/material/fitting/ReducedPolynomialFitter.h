// system/material/fitting/ReducedPolynomialFitter.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 *
 * 减缩多项式 (Reduced Polynomial N=1..3) 试验数据拟合器。
 *
 * 算法与 HyperFit (https://github.com/hyperfit/hyperfit) 的
 * ReducedPolynomialModel::get_initial_guess_lls 保持一致:
 *   - 力学数据 (uniaxial/biaxial/planar): 应力关于 C_i0 线性,
 *     T = f(lam) * sum_i i * C_i0 * (I1_bar - 3)^(i-1)
 *   - 体积数据 (volumetric): 压力关于 1/D_i 线性,
 *     p_data = -sum_i 2i * (1/D_i) * (J-1)^(2i-1)   (压缩为正的试验数据约定)
 *   - 目标函数 relative_error (权重 1/sigma^2) 下目标为二次型,
 *     加权线性最小二乘解即为全局最优 (与 HyperFit LLS 初值/L-BFGS-B 结果一致)。
 *
 * 求解使用 Eigen (仓库既有依赖), 无需 scipy/numpy。
 */

#pragma once

#include <string>
#include <vector>

namespace mat102_fit {

/**
 * @brief 试验数据集合 (工程应变 / 名义应力; 体积曲线为 J / 压力)。
 */
struct TestData {
    // 单轴: x = 工程应变, y = 名义应力
    std::vector<double> uniaxial_strain;
    std::vector<double> uniaxial_stress;
    // 双轴 (等拉): 同上
    std::vector<double> biaxial_strain;
    std::vector<double> biaxial_stress;
    // 平面拉伸: 同上
    std::vector<double> planar_strain;
    std::vector<double> planar_stress;
    // 体积压缩: x = 体积比 J = V/V0, y = 压力 (压缩为正)
    std::vector<double> volumetric_j;
    std::vector<double> volumetric_pressure;
    // 无体积数据时用于推导 D1 的泊松比 (Abaqus TEST DATA 惯例)
    double nu = 0.495;
};

/**
 * @brief 拟合结果。
 */
struct FitResult {
    bool success = false;
    std::string error;    // success == false 时的失败原因
    std::string warning;  // 非致命问题提示 (例如高阶 D 项被丢弃)

    std::vector<double> c_i0;  // [C10, C20, ..., CN0]
    std::vector<double> d_i;   // [D1, ..., DN] (kernel 约定: d_i > 0)
    double rms_relative_error = 0.0;  // sqrt(mean(((pred-exp)/exp)^2)) 诊断值
};

/**
 * @brief 拟合减缩多项式参数。
 * @param order 多项式阶数 N (1..3, 与 mat102 kernel 支持范围一致)
 * @param data  试验数据 (至少提供一条力学试验曲线)
 * @return FitResult; 失败时 success=false 且 error 说明原因
 */
FitResult fit_reduced_polynomial(int order, const TestData& data);

}  // namespace mat102_fit
