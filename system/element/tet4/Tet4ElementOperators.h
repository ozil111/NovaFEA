// system/element/tet4/Tet4ElementOperators.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#pragma once

#include "components/element_state_components.h"
#include "element/ElementFailure.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>

// -------------------------------------------------------------------
// Shared Tet4 (C3D4) element operator infrastructure.
//
// C3D4 keeps one discrete identity. UL and TL are kinematic formulations
// of the same four-node linear tetrahedron; the element kernel receives
// either a current-configuration input (UL) or a reference-configuration
// input (TL) and a material update. The two configuration structs are
// distinct types so a nominal-stress P cannot be paired with current
// gradients by accident.
//
// The result structure is shared by both operators:
//   - f_int: nodal internal force (positive sign, opposite to UEL rhs)
//   - ke:    tangent stiffness (row-major 12x12) when need_tangent
//   - trial: candidate state (Cauchy stress, spatial log strain with
//            engineering shear, current volume)
// -------------------------------------------------------------------
namespace tet4_lg {

/// Reference configuration of a linear tetrahedron.
struct ReferenceConfiguration {
    double volume = 0.0;      ///< V0 = -det(T) / 6
    double grad[4][3] = {};   ///< G_a = grad_X N_a
};

/// Current (trial) configuration of a linear tetrahedron.
struct CurrentConfiguration {
    double volume = 0.0;      ///< v = |det(T)| / 6
    double grad[4][3] = {};   ///< g_a = grad_x N_a
};

struct Tet4LGElementResult {
    element::ElementFailure evaluation_failure;  // 单元求值失败（几何/运动学/凝聚等）
    bool eval_ok = false;  // false -> 调用方按 evaluation_failure 处置（可缩步或终止）
    bool tangent_valid = false;  // need_tangent 且成功计算时为 true
    double ke[12 * 12] = {};     // row-major 切线刚度 K_t
    double f_int[12] = {};       // 内力（正号，对应 UEL rhs 的相反数）
    Component::C3D8LGState trial;  // 收敛候选状态（NEED_STATE_UPDATE 语义）
};

/// Compute the constant gradients of a linear tetrahedron and its det(T).
/// T rows are (X_i - X_4) for nodes i = 0..2; returns det(T) (0/non-finite
/// when the configuration is degenerate).
double compute_gradients(const double* coords, double grad[4][3]);

/// Validate the reference geometry and build its gradients and volume.
bool build_reference_configuration(const double* coords0,
                                   ReferenceConfiguration* out,
                                   element::ElementFailure* failure);

/// Validate a trial endpoint geometry and build its gradients and volume.
bool build_current_configuration(const double* coords_end,
                                 CurrentConfiguration* out,
                                 element::ElementFailure* failure);

/// Contract a stress with the configuration gradients and integrate.
///   f_Aa = volume * sum_j stress(a,j) * grad[A][j]
void contract_internal_force(const double grad[4][3], double volume,
                             const Eigen::Matrix3d& stress, double f_int[12]);

/// Pack the shared output state subset (Cauchy stress, spatial log strain with
/// engineering shear, current volume) into the element trial state.
void pack_trial_state(const Eigen::Matrix3d& sigma, const double le[6],
                      double evol, Component::C3D8LGState& trial);

/// Outcome of the shared central-difference column traversal.
struct TangentColumnsResult {
    bool ok = true;
    int failed_column = -1;
};

/**
 * @brief Shared central-difference tangent column traversal
 * @param u_trial        base displacement
 * @param h0             initial step
 * @param max_attempts   attempts per column (1 = return immediately on failure)
 * @param symmetrize     symmetrize the resulting matrix
 * @param eval           evaluates the internal force at u and returns ok; called
 *                       for the plus and minus probe unconditionally
 * @param ke             row-major 12x12 tangent output
 * @details Halves h after a failed probe when max_attempts > 1; returns the
 *          first failed column so the operator can report its own failure.
 */
template <typename Eval>
TangentColumnsResult central_difference_tangent(const double* u_trial,
                                                double h0, int max_attempts,
                                                bool symmetrize, Eval&& eval,
                                                double ke[12][12]) {
    double u_plus[12], u_minus[12];
    for (int j = 0; j < 12; ++j) {
        double h = h0;
        bool column_ok = false;
        double fp[12] = {}, fm[12] = {};
        for (int attempt = 0; attempt < max_attempts; ++attempt) {
            std::copy(u_trial, u_trial + 12, u_plus);
            std::copy(u_trial, u_trial + 12, u_minus);
            u_plus[j] += h;
            u_minus[j] -= h;
            const bool ok_p = eval(u_plus, fp);
            const bool ok_m = eval(u_minus, fm);
            if (ok_p && ok_m) {
                column_ok = true;
                break;
            }
            h *= 0.5;
            if (!(std::isfinite(h) && h > 0.0)) break;
        }
        if (!column_ok) return {false, j};
        for (int i = 0; i < 12; ++i) {
            ke[i][j] = (fp[i] - fm[i]) / (2.0 * h);
        }
    }
    if (symmetrize) {
        for (int i = 0; i < 12; ++i) {
            for (int j = i + 1; j < 12; ++j) {
                const double k_sym = 0.5 * (ke[i][j] + ke[j][i]);
                ke[i][j] = k_sym;
                ke[j][i] = k_sym;
            }
        }
    }
    return {true, -1};
}

}  // namespace tet4_lg
