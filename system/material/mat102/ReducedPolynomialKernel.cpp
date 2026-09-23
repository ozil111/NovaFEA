// ReducedPolynomialKernel.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 *
 * 减缩多项式超弹 (Reduced Polynomial N=1..3) 独立材料内核实现。
 * 全部公式从 element/c3d8r/C3D8RHyper53.cpp 匿名命名空间原样搬移:
 *   - 体积响应: uel_implicit_puso53_const.for HYPER53_VOLUME_RESPONSE*
 *   - 偏量导数: uel_implicit_puso53_mf_tan.for 中的 dW/dI1_bar 公式
 *   - 沙漏尺度状态公式: uel_constants.for T036/T041 生产开关组合
 */

#include "ReducedPolynomialKernel.h"

#include <algorithm>
#include <cmath>

namespace mat102_rpoly {

Scalars make_scalars(const Component::ReducedPolynomialParams& params) {
    Scalars s;
    s.c10 = params.c_i0.size() > 0 ? params.c_i0[0] : 0.0;
    s.c20 = params.c_i0.size() > 1 ? params.c_i0[1] : 0.0;
    s.c30 = params.c_i0.size() > 2 ? params.c_i0[2] : 0.0;
    s.d1 = params.d_i.size() > 0 ? params.d_i[0] : 0.0;
    s.d2 = params.d_i.size() > 1 ? params.d_i[1] : 0.0;
    s.d3 = params.d_i.size() > 2 ? params.d_i[2] : 0.0;
    s.e_hg = params.e_hg;
    s.nu_hg = params.nu_hg;
    return s;
}

void volume_response_jm1(double jm1, const Scalars& m,
                         double& pressure, double& dp_dj, double& w_vol) {
    w_vol = jm1 * jm1 / m.d1;
    pressure = 2.0 * jm1 / m.d1;
    dp_dj = 2.0 / m.d1;
    if (m.d2 > 1.0e-20) {
        w_vol += std::pow(jm1, 4) / m.d2;
        pressure += 4.0 * std::pow(jm1, 3) / m.d2;
        dp_dj += 12.0 * jm1 * jm1 / m.d2;
    }
    if (m.d3 > 1.0e-20) {
        w_vol += std::pow(jm1, 6) / m.d3;
        pressure += 6.0 * std::pow(jm1, 5) / m.d3;
        dp_dj += 30.0 * std::pow(jm1, 4) / m.d3;
    }
}

void volume_response(double j_vol, const Scalars& m,
                     double& pressure, double& dp_dj, double& w_vol) {
    volume_response_jm1(j_vol - 1.0, m, pressure, dp_dj, w_vol);
}

void distortional_moduli(double trb_c, const Scalars& m, double& w1, double& w11) {
    w1 = m.c10 + 2.0 * m.c20 * trb_c + 3.0 * m.c30 * trb_c * trb_c;
    w11 = 2.0 * m.c20 + 6.0 * m.c30 * trb_c;
}

bool hourglass_state_moduli(double trb_prev, const double bbar_prev_ii[3],
                            double jv_prev, const Scalars& m,
                            double& e_state, double& nu_state) {
    double w1_prev, w11_prev;
    distortional_moduli(trb_prev, m, w1_prev, w11_prev);
    double p_prev, dp_dj, w_prev_dummy;
    volume_response(jv_prev, m, p_prev, dp_dj, w_prev_dummy);
    // T041: 高阶偏量项按 b_ii 对角分量进入剪切尺度
    const double mu_h = 2.0 / jv_prev
        * std::max({w1_prev * bbar_prev_ii[0] + w11_prev * bbar_prev_ii[0] * bbar_prev_ii[0],
                    w1_prev * bbar_prev_ii[1] + w11_prev * bbar_prev_ii[1] * bbar_prev_ii[1],
                    w1_prev * bbar_prev_ii[2] + w11_prev * bbar_prev_ii[2] * bbar_prev_ii[2]});
    const double k_h = jv_prev * dp_dj + p_prev;
    if (mu_h > 1.0e-10 && k_h > 1.0e-10) {
        e_state = 9.0 * k_h * mu_h / (3.0 * k_h + mu_h);
        nu_state = (3.0 * k_h - 2.0 * mu_h) / (2.0 * (3.0 * k_h + mu_h));
        return true;
    }
    return false;
}

void fallback_hourglass_moduli(const Scalars& m, double& e_state, double& nu_state) {
    const double mu0 = 2.0 * m.c10;
    const double k0 = 2.0 / m.d1;
    nu_state = m.nu_hg;
    e_state = 9.0 * k0 * mu0 / (3.0 * k0 + mu0);
}

}  // namespace mat102_rpoly
