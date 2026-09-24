// ReducedPolynomialFitter.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 *
 * 减缩多项式试验数据拟合实现 (加权线性最小二乘, Eigen)。
 * 公式来源: HyperFit src/hyperfit/models/reduced_polynomial.py get_initial_guess_lls。
 */

#include "material/fitting/ReducedPolynomialFitter.h"

#include <Eigen/Dense>
#include <Eigen/QR>
#include <Eigen/Sparse>

#include <cmath>
#include <sstream>

namespace mat102_fit {

namespace {

// 三种力学试验的名义应力因子与 I1_bar (与 HyperFit calculate_stress 一致)
struct MechanicalFormulas {
    double i1_bar;
    double factor;
};

bool mechanical_formulas(const char* loading, double strain, MechanicalFormulas& out) {
    const double lam = strain + 1.0;
    if (!(lam > 0.0)) {
        return false;  // 工程应变 <= -1 无物理意义
    }
    if (loading[0] == 'u') {           // uniaxial
        out.i1_bar = lam * lam + 2.0 / lam;
        out.factor = 2.0 * (lam - 1.0 / (lam * lam));
    } else if (loading[0] == 'b') {    // biaxial
        out.i1_bar = 2.0 * lam * lam + 1.0 / (lam * lam * lam * lam);
        out.factor = 2.0 * (lam - 1.0 / (lam * lam * lam * lam * lam));
    } else {                           // planar
        out.i1_bar = lam * lam + 1.0 + 1.0 / (lam * lam);
        out.factor = 2.0 * (lam - 1.0 / (lam * lam * lam));
    }
    return true;
}

// (I1_bar - 3) 在 lam 靠近 1 时可能因浮点误差略小于 0, 与 HyperFit 一致做截断
double clamped_base(double i1_bar) {
    double base = i1_bar - 3.0;
    if (base < 0.0 && base > -1.0e-9) {
        base = 0.0;
    }
    return base;
}

}  // namespace

FitResult fit_reduced_polynomial(int order, const TestData& data) {
    FitResult result;

    if (order < 1 || order > 3) {
        result.error = "reduced polynomial fit order must be 1..3 (kernel limit), got "
                       + std::to_string(order);
        return result;
    }
    if (data.uniaxial_strain.size() != data.uniaxial_stress.size()
        || data.biaxial_strain.size() != data.biaxial_stress.size()
        || data.planar_strain.size() != data.planar_stress.size()
        || data.volumetric_j.size() != data.volumetric_pressure.size()) {
        result.error = "reduced polynomial fit: strain/stress (or j/pressure) array sizes mismatch";
        return result;
    }
    if (data.uniaxial_strain.empty() && data.biaxial_strain.empty() && data.planar_strain.empty()) {
        result.error = "reduced polynomial fit requires at least one mechanical test "
                       "(uniaxial/biaxial/planar)";
        return result;
    }
    if (!(data.nu > -1.0 && data.nu < 0.5)) {
        result.error = "reduced polynomial fit: nu must be in (-1, 0.5), got "
                       + std::to_string(data.nu);
        return result;
    }

    const int n = order;
    const int n_params = 2 * n;  // [C_10..CN0, 1/D1..1/DN]

    // 组装加权最小二乘系统 (Aw, bw): A 行 = sqrt(w) * [力学位 | 体积位]
    std::vector<Eigen::Triplet<double>> triplets;
    std::vector<double> b_vals;
    std::vector<double> w_sqrt_vals;
    triplets.reserve(64);
    auto append_row = [&](int row, int col, double a_val, double b_val, double w_sqrt) {
        triplets.emplace_back(row, col, a_val * w_sqrt);
        b_vals.push_back(b_val * w_sqrt);
        w_sqrt_vals.push_back(w_sqrt);
    };

    int row = 0;
    auto add_mechanical = [&](const char* loading,
                              const std::vector<double>& strain,
                              const std::vector<double>& stress) {
        for (size_t k = 0; k < strain.size(); ++k) {
            MechanicalFormulas f;
            if (!mechanical_formulas(loading, strain[k], f)) {
                continue;  // HyperFit: 跳过 lam <= 0 的点
            }
            if (stress[k] == 0.0) {
                continue;  // HyperFit: 权重 1/sigma^2, 跳过零应力点
            }
            const double base = clamped_base(f.i1_bar);
            for (int i = 1; i <= n; ++i) {
                append_row(row, i - 1, f.factor * i * std::pow(base, i - 1),
                           stress[k], 1.0 / std::fabs(stress[k]));
            }
            ++row;
        }
    };
    add_mechanical("uniaxial", data.uniaxial_strain, data.uniaxial_stress);
    add_mechanical("biaxial", data.biaxial_strain, data.biaxial_stress);
    add_mechanical("planar", data.planar_strain, data.planar_stress);

    const int mech_rows = row;
    bool has_volumetric = false;
    for (size_t k = 0; k < data.volumetric_j.size(); ++k) {
        const double j_v = data.volumetric_j[k];
        const double p_v = data.volumetric_pressure[k];
        if (!(j_v > 0.0) || p_v == 0.0) {
            continue;  // HyperFit: 跳过无效点
        }
        has_volumetric = true;
        for (int i = 1; i <= n; ++i) {
            append_row(row, n + i - 1, -2.0 * i * std::pow(j_v - 1.0, 2 * i - 1),
                       p_v, 1.0 / std::fabs(p_v));
        }
        ++row;
    }

    const int m = row;
    if (m < n_params) {
        std::ostringstream oss;
        oss << "reduced polynomial fit: " << m << " valid data points < " << n_params
            << " unknowns (order " << order << " needs at least " << n_params << ")";
        result.error = oss.str();
        return result;
    }

    Eigen::SparseMatrix<double> aw_sparse(m, n_params);
    aw_sparse.setFromTriplets(triplets.begin(), triplets.end());
    const Eigen::MatrixXd aw = Eigen::MatrixXd(aw_sparse);
    Eigen::VectorXd bw(m);
    for (int k = 0; k < m; ++k) {
        bw[k] = b_vals[k];
    }

    // 秩亏安全求解 (无体积数据时 1/D 列全为零, 行为对齐 numpy lstsq)
    const Eigen::VectorXd x = aw.completeOrthogonalDecomposition().solve(bw);

    // 提取 C_i0
    result.c_i0.resize(n);
    for (int i = 0; i < n; ++i) {
        result.c_i0[i] = x[i];
    }
    if (!(result.c_i0[0] > 0.0)) {
        result.error = "reduced polynomial fit produced non-physical C10 <= 0 ("
                       + std::to_string(result.c_i0[0]) + "); check test data";
        return result;
    }

    // 提取 D_i
    result.d_i.assign(n, 0.0);
    if (has_volumetric) {
        for (int i = 0; i < n; ++i) {
            const double inv_d = x[n + i];
            if (i == 0) {
                if (!(inv_d > 1.0e-20)) {
                    result.error = "reduced polynomial fit produced non-physical D1 <= 0 from "
                                   "volumetric data; check pressure sign/data";
                    return result;
                }
                result.d_i[0] = 1.0 / inv_d;
            } else if (inv_d > 1.0e-20) {
                result.d_i[i] = 1.0 / inv_d;
            } else {
                // 高阶体积项无效: 置 0, kernel 对 d2/d3 <= 1e-20 自动忽略该项
                result.warning += "volumetric term D" + std::to_string(i + 1)
                                  + " dropped (non-positive 1/D from fit); ";
            }
        }
    } else {
        // 无体积数据: 由 nu 推导 D1 (K0 = 2*mu0*(1+nu) / (3*(1-2*nu)), mu0 = 2*C10)
        const double mu0 = 2.0 * result.c_i0[0];
        const double k0 = 2.0 * mu0 * (1.0 + data.nu) / (3.0 * (1.0 - 2.0 * data.nu));
        result.d_i[0] = 2.0 / k0;
        // d2 = d3 = 0: kernel 视为该项不存在
    }

    // 诊断: 相对误差 RMS (力学 + 体积)
    double sum_sq = 0.0;
    int count = 0;
    auto accumulate_mech = [&](const char* loading,
                               const std::vector<double>& strain,
                               const std::vector<double>& stress) {
        for (size_t k = 0; k < strain.size(); ++k) {
            MechanicalFormulas f;
            if (!mechanical_formulas(loading, strain[k], f) || stress[k] == 0.0) {
                continue;
            }
            const double base = clamped_base(f.i1_bar);
            double s_sum = 0.0;
            for (int i = 1; i <= n; ++i) {
                s_sum += i * result.c_i0[i - 1] * std::pow(base, i - 1);
            }
            const double pred = f.factor * s_sum;
            const double rel = (pred - stress[k]) / stress[k];
            sum_sq += rel * rel;
            ++count;
        }
    };
    accumulate_mech("uniaxial", data.uniaxial_strain, data.uniaxial_stress);
    accumulate_mech("biaxial", data.biaxial_strain, data.biaxial_stress);
    accumulate_mech("planar", data.planar_strain, data.planar_stress);
    for (size_t k = 0; k < data.volumetric_j.size(); ++k) {
        const double j_v = data.volumetric_j[k];
        const double p_v = data.volumetric_pressure[k];
        if (!(j_v > 0.0) || p_v == 0.0) {
            continue;
        }
        double p_pred = 0.0;
        for (int i = 1; i <= n; ++i) {
            if (result.d_i[i - 1] > 0.0) {
                p_pred -= 2.0 * i * (1.0 / result.d_i[i - 1]) * std::pow(j_v - 1.0, 2 * i - 1);
            }
        }
        const double rel = (p_pred - p_v) / p_v;
        sum_sq += rel * rel;
        ++count;
    }
    result.rms_relative_error = count > 0 ? std::sqrt(sum_sq / count) : 0.0;

    result.success = true;
    return result;
}

}  // namespace mat102_fit
