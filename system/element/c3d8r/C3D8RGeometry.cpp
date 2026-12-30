// C3D8RGeometry.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 *
 * C3D8R 公共几何实现。各例程从 C3D8RLargeDeformation.cpp、
 * C3D8RSharedKernels.cpp 与 C3D8RHyper53.cpp 的重复副本原样集中，
 * 保持现有浮点运算顺序与数值语义。
 */

#include "C3D8RGeometry.h"

#include "element/ElementGeometryCheck.h"
#include "element/hex8/Hex8Geometry.h"

#include <algorithm>
#include <cmath>

namespace c3d8r_geometry {

using Eigen::Matrix3d;

double det3(const Matrix3d& J) {
    return J(0, 0) * (J(1, 1) * J(2, 2) - J(1, 2) * J(2, 1))
         - J(0, 1) * (J(1, 0) * J(2, 2) - J(1, 2) * J(2, 0))
         + J(0, 2) * (J(1, 0) * J(2, 1) - J(1, 1) * J(2, 0));
}

// Fortran JACOBIAN_INVERSE: JINV(1,2) 等按转置惯例存储（伴随矩阵转置），
// 即 JINV(i,j) = cofactor(j,i)/det —— 数值上等于标准逆矩阵。
void jacobian_inverse(const Matrix3d& J, double& detj, Matrix3d& Jinv) {
    detj = det3(J);
    const double hadamard = J.col(0).norm() * J.col(1).norm() * J.col(2).norm();
    if (!std::isfinite(detj) || !std::isfinite(hadamard) ||
        !(std::abs(detj) > element::geometry_check::kMinRelDet * hadamard)) {
        Jinv.setZero();
        return;
    }
    const double d = detj;
    Jinv(0, 0) = (J(1, 1) * J(2, 2) - J(1, 2) * J(2, 1)) / d;
    Jinv(0, 1) = (J(0, 2) * J(2, 1) - J(0, 1) * J(2, 2)) / d;
    Jinv(0, 2) = (J(0, 1) * J(1, 2) - J(0, 2) * J(1, 1)) / d;
    Jinv(1, 0) = (J(1, 2) * J(2, 0) - J(1, 0) * J(2, 2)) / d;
    Jinv(1, 1) = (J(0, 0) * J(2, 2) - J(0, 2) * J(2, 0)) / d;
    Jinv(1, 2) = (J(0, 2) * J(1, 0) - J(0, 0) * J(1, 2)) / d;
    Jinv(2, 0) = (J(1, 0) * J(2, 1) - J(1, 1) * J(2, 0)) / d;
    Jinv(2, 1) = (J(0, 1) * J(2, 0) - J(0, 0) * J(2, 1)) / d;
    Jinv(2, 2) = (J(0, 0) * J(1, 1) - J(0, 1) * J(1, 0)) / d;
}

// Fortran JACOBIAN_CENTER: J(i,j) = dX_i/dxi_j (shared hex8 shape derivatives)
Matrix3d jacobian_center(const Mat83& coords) {
    double dxi[8], deta[8], dzeta[8];
    element::hex8::shape_derivatives(0.0, 0.0, 0.0, dxi, deta, dzeta);
    Matrix3d t = Matrix3d::Zero();
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            t(i, 0) += coords(a, i) * dxi[a];
            t(i, 1) += coords(a, i) * deta[a];
            t(i, 2) += coords(a, i) * dzeta[a];
        }
    }
    return t;
}

// Fortran JACOBIAN_AT_POINT
void jacobian_at_point(double xi, double eta, double zeta,
                       const Mat83& X, Matrix3d& JAC, double& detj) {
    double dxi[8], deta[8], dzeta[8];
    element::hex8::shape_derivatives(xi, eta, zeta, dxi, deta, dzeta);
    JAC.setZero();
    for (int a = 0; a < 8; ++a) {
        for (int i = 0; i < 3; ++i) {
            JAC(i, 0) += dxi[a] * X(a, i);
            JAC(i, 1) += deta[a] * X(a, i);
            JAC(i, 2) += dzeta[a] * X(a, i);
        }
    }
    detj = det3(JAC);
}

// Fortran CALC_VOL_BBAR: V = sum X(i) * B1I(i)
double calc_vol_bbar(const double* b1i, const double* x8) {
    double v = 0.0;
    for (int i = 0; i < 8; ++i) v += x8[i] * b1i[i];
    return v;
}

// Fortran CALC_B_BAR: BiI(A) = 体积平均梯度列 (y,z 交叉公式)
void calc_b_bar_col(double* out8, const double* y, const double* z) {
    out8[0] = -(y[1] * (z[2] + z[3] - z[4] - z[5]) + y[2] * (-z[1] + z[3])
        + y[3] * (-z[1] - z[2] + z[4] + z[7]) + y[4] * (z[1] - z[3] + z[5] - z[7])
        + y[5] * (z[1] - z[4]) + y[7] * (-z[3] + z[4])) / 12.0;
    out8[1] = (y[0] * (z[2] + z[3] - z[4] - z[5]) + y[2] * (-z[0] - z[3] + z[5] + z[6])
        + y[3] * (-z[0] + z[2]) + y[4] * (z[0] - z[5])
        + y[5] * (z[0] - z[2] + z[4] - z[6]) + y[6] * (-z[2] + z[5])) / 12.0;
    out8[2] = -(y[0] * (z[1] - z[3]) + y[1] * (-z[0] - z[3] + z[5] + z[6])
        + y[3] * (z[0] + z[1] - z[6] - z[7]) + y[5] * (-z[1] + z[6])
        + y[6] * (-z[1] + z[3] - z[5] + z[7]) + y[7] * (z[3] - z[6])) / 12.0;
    out8[3] = -(y[0] * (z[1] + z[2] - z[4] - z[7]) + y[1] * (-z[0] + z[2])
        + y[2] * (-z[0] - z[1] + z[6] + z[7]) + y[4] * (z[0] - z[7])
        + y[6] * (-z[2] + z[7]) + y[7] * (z[0] - z[2] + z[4] - z[6])) / 12.0;
    out8[4] = (y[0] * (z[1] - z[3] + z[5] - z[7]) + y[1] * (-z[0] + z[5])
        + y[3] * (z[0] - z[7]) + y[5] * (-z[0] - z[1] + z[6] + z[7])
        + y[6] * (-z[5] + z[7]) + y[7] * (z[0] + z[3] - z[5] - z[6])) / 12.0;
    out8[5] = (y[0] * (z[1] - z[4]) + y[1] * (-z[0] + z[2] - z[4] + z[6])
        + y[2] * (-z[1] + z[6]) + y[4] * (z[0] + z[1] - z[6] - z[7])
        + y[6] * (-z[1] - z[2] + z[4] + z[7]) + y[7] * (z[4] - z[6])) / 12.0;
    out8[6] = (y[1] * (z[2] - z[5]) + y[2] * (-z[1] + z[3] - z[5] + z[7])
        + y[3] * (-z[2] + z[7]) + y[4] * (z[5] - z[7])
        + y[5] * (z[1] + z[2] - z[4] - z[7]) + y[7] * (-z[2] - z[3] + z[4] + z[5])) / 12.0;
    out8[7] = -(y[0] * (z[3] - z[4]) + y[2] * (-z[3] + z[6])
        + y[3] * (-z[0] + z[2] - z[4] + z[6]) + y[4] * (z[0] + z[3] - z[5] - z[6])
        + y[5] * (z[4] - z[6]) + y[6] * (-z[2] - z[3] + z[4] + z[5])) / 12.0;
}

// 计算 8x3 归一化 B-bar: 列 j = CALC_B_BAR(循环移位) / V
void calc_bbar_matrix(const Mat83& X, Mat83& bii, double& vol) {
    double raw[3][8];
    double xc[3][8];
    for (int a = 0; a < 8; ++a) {
        xc[0][a] = X(a, 0);
        xc[1][a] = X(a, 1);
        xc[2][a] = X(a, 2);
    }
    calc_b_bar_col(raw[0], xc[1], xc[2]);  // col1 = f(y,z)
    calc_b_bar_col(raw[1], xc[2], xc[0]);  // col2 = f(z,x)
    calc_b_bar_col(raw[2], xc[0], xc[1]);  // col3 = f(x,y)
    vol = calc_vol_bbar(raw[0], xc[0]);
    for (int a = 0; a < 8; ++a) {
        for (int j = 0; j < 3; ++j) {
            bii(a, j) = raw[j][a] / vol;
        }
    }
}

// Fortran CURRENT_VOLUME_GRADIENT_PUSO53: 精确三线性体积与 dV/dx_A
void current_volume_geometry(const Mat83& X, CurrentVolume& out) {
    double raw[3][8];
    double xc[3][8];
    for (int a = 0; a < 8; ++a) {
        xc[0][a] = X(a, 0);
        xc[1][a] = X(a, 1);
        xc[2][a] = X(a, 2);
    }
    calc_b_bar_col(raw[0], xc[1], xc[2]);
    calc_b_bar_col(raw[1], xc[2], xc[0]);
    calc_b_bar_col(raw[2], xc[0], xc[1]);
    out.volume = calc_vol_bbar(raw[0], xc[0]);
    for (int a = 0; a < 8; ++a) {
        for (int j = 0; j < 3; ++j) {
            out.grad_volume(a, j) = raw[j][a];
            out.volume_gradient(a, j) = raw[j][a] / out.volume;
        }
    }
}

// Fortran CURRENT_VOLUME_DELTA_PUSO53: 位移形式体积增量 (V(X0+u)-V0)/V0
double current_volume_delta(const Mat83& x0, const Vec24& u, double vol_0) {
    double u1[8], u2[8], u3[8], x1[8];
    for (int a = 0; a < 8; ++a) {
        u1[a] = u(3 * a + 0);
        u2[a] = u(3 * a + 1);
        u3[a] = u(3 * a + 2);
        x1[a] = x0(a, 0) + u1[a];
    }
    double b0[8], t1[8], t2[8], t3[8];
    double y2_0[8], y3_0[8], y2_u[8], y3_u[8];
    for (int a = 0; a < 8; ++a) {
        y2_0[a] = x0(a, 1);
        y3_0[a] = x0(a, 2);
        y2_u[a] = u2[a];
        y3_u[a] = u3[a];
    }
    calc_b_bar_col(b0, y2_0, y3_0);
    calc_b_bar_col(t1, y2_u, y3_0);
    calc_b_bar_col(t2, y2_0, y3_u);
    calc_b_bar_col(t3, y2_u, y3_u);
    double sum1 = 0.0, sum2 = 0.0;
    for (int a = 0; a < 8; ++a) {
        const double db = t1[a] + t2[a] + t3[a];
        sum1 += u1[a] * b0[a];
        sum2 += x1[a] * db;
    }
    return (sum1 + sum2) / vol_0;
}

namespace {

// volume_hessian 的系数只依赖 2x2x2 高斯点与六面体形函数，与节点坐标无关：
// C(a,b,c) = sum_g (g_a x g_b) . dN_c/dxi，其中 g_a 为高斯点处节点 a 的自然导数。
struct VolumeHessianCoeffs {
    double c_table[8][8][8] = {};
    VolumeHessianCoeffs() {
        const double g = 1.0 / std::sqrt(3.0);
        const double pts[2] = {-g, g};
        for (int ig = 0; ig < 2; ++ig) {
            for (int jg = 0; jg < 2; ++jg) {
                for (int kg = 0; kg < 2; ++kg) {
                    double dxi[8], deta[8], dzeta[8];
                    element::hex8::shape_derivatives(
                        pts[ig], pts[jg], pts[kg], dxi, deta, dzeta);
                    double dn[8][3];
                    for (int a = 0; a < 8; ++a) {
                        dn[a][0] = dxi[a];
                        dn[a][1] = deta[a];
                        dn[a][2] = dzeta[a];
                    }
                    for (int a = 0; a < 8; ++a) {
                        const double ga0 = dn[a][0], ga1 = dn[a][1], ga2 = dn[a][2];
                        for (int b = 0; b < 8; ++b) {
                            const double gb0 = dn[b][0], gb1 = dn[b][1], gb2 = dn[b][2];
                            const double cr0 = ga1 * gb2 - ga2 * gb1;
                            const double cr1 = ga2 * gb0 - ga0 * gb2;
                            const double cr2 = ga0 * gb1 - ga1 * gb0;
                            for (int c = 0; c < 8; ++c) {
                                c_table[a][b][c] += cr0 * dn[c][0]
                                                   + cr1 * dn[c][1]
                                                   + cr2 * dn[c][2];
                            }
                        }
                    }
                }
            }
        }
    }
};

const VolumeHessianCoeffs& volume_hessian_coeffs() {
    static const VolumeHessianCoeffs coeffs;
    return coeffs;
}

}  // namespace

// 单元体积对节点坐标的二阶导数。2x2x2 求积对三线性六面体体积精确，
// det(J) 对 J 的两个不同行元素求导给出下面的 Levi-Civita 形式。
// 预计算系数后，H_(a,i),(b,k) = sign * sum_node X(node,m) * C(a,b,node)。
void volume_hessian(const Mat83& X, Mat2424& hessian) {
    hessian.setZero();
    const double* const c = &volume_hessian_coeffs().c_table[0][0][0];
    for (int a = 0; a < 8; ++a) {
        for (int b = 0; b < 8; ++b) {
            const double* cab = c + (a * 8 + b) * 8;
            for (int i = 0; i < 3; ++i) {
                for (int k = 0; k < 3; ++k) {
                    if (i == k) continue;
                    const int m = 3 - i - k;
                    // Levi-Civita(i,k,m): (0,1,2) 及其轮换为 +1
                    const double sign = ((i + 1) % 3 == k) ? 1.0 : -1.0;
                    double s = 0.0;
                    for (int node = 0; node < 8; ++node) {
                        s += X(node, m) * cab[node];
                    }
                    hessian(3 * a + i, 3 * b + k) = sign * s;
                }
            }
        }
    }
}

// Fortran 均值场平均变形梯度 F_bar = I + u.B0（Eq. 89）
Matrix3d mean_deformation_gradient(const Mat83& bii_0, const Vec24& u_total) {
    Matrix3d f_bar = Matrix3d::Identity();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int a = 0; a < 8; ++a) {
                f_bar(i, j) += u_total(3 * a + i) * bii_0(a, j);
            }
        }
    }
    return f_bar;
}

Matrix3d volume_corrected_deformation(const Matrix3d& f_bar, double j_vol,
                                      double j_bar, double* j_corr) {
    const double c = std::cbrt(j_vol / j_bar);
    if (j_corr != nullptr) *j_corr = c;
    return c * f_bar;
}

Mat83 deviatoric_gradient(const Mat83& bii_0, const Matrix3d& f_bar_inv) {
    Mat83 g;
    for (int a = 0; a < 8; ++a) {
        g.row(a).noalias() = bii_0.row(a) * f_bar_inv;
    }
    return g;
}

// Fortran EIG_3X3_SYMMETRIC (循环 Jacobi)
void eig_3x3_symmetric(const Matrix3d& A, double eval[3], Matrix3d& evect) {
    constexpr int kMaxSweep = 20;
    constexpr double kTol = 1.0e-30;
    Matrix3d W = A;
    Matrix3d V = Matrix3d::Identity();
    double d[3] = {A(0, 0), A(1, 1), A(2, 2)};

    for (int sweep = 0; sweep < kMaxSweep; ++sweep) {
        double off = 0.0;
        for (int i = 0; i < 2; ++i) {
            for (int j = i + 1; j < 3; ++j) off += W(i, j) * W(i, j);
        }
        if (std::sqrt(off) < kTol) break;
        for (int p = 0; p < 2; ++p) {
            for (int q = p + 1; q < 3; ++q) {
                const double apq = W(p, q);
                if (std::abs(apq) < kTol) continue;
                const double app = d[p];
                const double aqq = d[q];
                const double theta = 0.5 * (aqq - app) / apq;
                const double t = std::copysign(1.0, theta)
                    / (std::abs(theta) + std::sqrt(1.0 + theta * theta));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                const double tau = s / (1.0 + c);
                d[p] = app - t * apq;
                d[q] = aqq + t * apq;
                W(p, q) = 0.0;
                W(q, p) = 0.0;
                for (int i = 0; i < 3; ++i) {
                    if (i == p || i == q) continue;
                    const double wip = W(i, p);
                    const double wiq = W(i, q);
                    W(i, p) = wip - s * (wiq + tau * wip);
                    W(p, i) = W(i, p);
                    W(i, q) = wiq + s * (wip - tau * wiq);
                    W(q, i) = W(i, q);
                }
                for (int i = 0; i < 3; ++i) {
                    const double vip = V(i, p);
                    const double viq = V(i, q);
                    V(i, p) = c * vip - s * viq;
                    V(i, q) = s * vip + c * viq;
                }
            }
        }
    }
    eval[0] = d[0];
    eval[1] = d[1];
    eval[2] = d[2];
    evect = V;
}

// Fortran COMPUTE_SPATIAL_LOG_STRAIN: F = J_end J_ref^-1, LE = 0.5 log(F F^T)
void compute_spatial_log_strain(const Matrix3d& jac_ref, const Matrix3d& jac_end,
                                Vec6& le_spatial) {
    Matrix3d jac_inv;
    double detj;
    jacobian_inverse(jac_ref, detj, jac_inv);
    const Matrix3d F = jac_end * jac_inv;
    const Matrix3d b_left = F * F.transpose();
    double eval[3];
    Matrix3d evect;
    eig_3x3_symmetric(b_left, eval, evect);
    Matrix3d le_mat = Matrix3d::Zero();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                le_mat(i, j) += 0.5 * std::log(eval[k]) * evect(i, k) * evect(j, k);
            }
        }
    }
    le_spatial << le_mat(0, 0), le_mat(1, 1), le_mat(2, 2),
        2.0 * le_mat(0, 1), 2.0 * le_mat(1, 2), 2.0 * le_mat(0, 2);
}

}  // namespace c3d8r_geometry
