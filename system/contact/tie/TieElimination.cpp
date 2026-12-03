// system/contact/tie/TieElimination.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// DOF elimination of the tie rows (Puso 2004, Eqs. 22-25): fixed u = T q
// transform for the linear/static, modal and nonlinear Newton paths, plus the
// direct reduced solve. Moved verbatim out of contact/TieMortar.cpp.

#include <algorithm>
#include <map>
#include <utility>
#include <vector>

#include <Eigen/SparseCholesky>
// Eigen 3.4.0 的 MetisSupport.h 使用 std::cerr 但未包含 <iostream>，需先补上
#include <iostream>
#include <Eigen/MetisSupport>
#include <Eigen/SparseLU>

#include "contact/TieMortar.h"

namespace tiemortar {

// ---------------------------------------------------------------------------
// DOF elimination (Eqs. 22-25)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Reusable elimination transform (Eqs. 22-25, Newton form)
// ---------------------------------------------------------------------------

bool TieEliminationTransform::init(int ndof, const std::vector<TieRow>& rows,
                                   const std::vector<int>& prescribed_dofs) {
    if (ndof < 0) {
        return false;  // caller error
    }
    ndof_ = ndof;
    is_prescribed_.assign(static_cast<size_t>(ndof), 0);
    for (int d : prescribed_dofs) {
        if (d < 0 || d >= ndof) {
            return false;
        }
        is_prescribed_[static_cast<size_t>(d)] = 1;
    }

    // Slave bookkeeping. SPC wins: rows on prescribed slave dofs are dropped.
    kept_rows_.clear();
    slave_row_.clear();
    kept_rows_.reserve(rows.size());
    for (const TieRow& r : rows) {
        if (r.slave < 0 || r.slave >= ndof) {
            return false;
        }
        if (is_prescribed_[static_cast<size_t>(r.slave)]) {
            continue;  // SPC priority
        }
        kept_rows_.push_back(r);
    }
    for (const TieRow& r : kept_rows_) {
        if (!slave_row_.emplace(r.slave, &r).second) {
            return false;  // duplicate slave dof
        }
    }
    for (const auto& [s, r] : slave_row_) {
        for (const auto& [m, w] : r->masters) {
            if (m < 0 || m >= ndof) {
                return false;
            }
        }
    }
    // Chained ties (a master dof that is itself a slave dof) are supported by
    // substitution: expand each slave row through the slave rows it references
    // until only terminal (non-slave) dofs remain, multiplying the weights
    // along each path and summing the paths that reach the same terminal dof.
    // A slave is expanded only after every slave master it references (Kahn
    // on the slave -> slave-master graph); rows left unexpanded form a cycle,
    // which makes u = T q inconsistent and stays a caller error.
    std::vector<int> pending(static_cast<size_t>(ndof), 0);
    std::vector<std::vector<int>> dependents(static_cast<size_t>(ndof));
    for (const auto& [s, r] : slave_row_) {
        for (const auto& [m, w] : r->masters) {
            if (slave_row_.count(m) != 0) {
                ++pending[static_cast<size_t>(s)];
                dependents[static_cast<size_t>(m)].push_back(s);
            }
        }
    }
    std::vector<int> ready;
    for (const auto& [s, r] : slave_row_) {
        if (pending[static_cast<size_t>(s)] == 0) {
            ready.push_back(s);
        }
    }
    std::unordered_map<int, std::vector<std::pair<int, double>>> expanded_rows;
    size_t expanded_count = 0;
    while (!ready.empty()) {
        const int s = ready.back();
        ready.pop_back();
        std::map<int, double> flat;
        for (const auto& [m, w] : slave_row_.at(s)->masters) {
            const auto fit = expanded_rows.find(m);
            if (fit == expanded_rows.end()) {
                flat[m] += w;  // terminal dof
            } else {
                for (const auto& [t, wt] : fit->second) {
                    flat[t] += w * wt;
                }
            }
        }
        expanded_rows[s].assign(flat.begin(), flat.end());
        ++expanded_count;
        for (int d : dependents[static_cast<size_t>(s)]) {
            if (--pending[static_cast<size_t>(d)] == 0) {
                ready.push_back(d);
            }
        }
    }
    if (expanded_count != slave_row_.size()) {
        return false;  // cyclic chain
    }
    for (TieRow& r : kept_rows_) {
        r.masters = expanded_rows.at(r.slave);
    }

    // Retained dofs (columns of T): non-prescribed, non-slave.
    dof_to_q_.assign(static_cast<size_t>(ndof), -1);
    q_to_dof_.clear();
    q_to_dof_.reserve(static_cast<size_t>(ndof));
    for (int d = 0; d < ndof; ++d) {
        const bool slave = slave_row_.count(d) != 0;
        if (!is_prescribed_[static_cast<size_t>(d)] && !slave) {
            dof_to_q_[static_cast<size_t>(d)] = static_cast<int>(q_to_dof_.size());
            q_to_dof_.push_back(d);
        }
    }
    return true;
}

std::vector<std::pair<int, double>> TieEliminationTransform::t_columns(int a) const {
    std::vector<std::pair<int, double>> cols;
    auto it = slave_row_.find(a);
    if (it != slave_row_.end()) {
        for (const auto& [m, w] : it->second->masters) {
            const int qm = dof_to_q_[static_cast<size_t>(m)];
            if (qm >= 0) {
                cols.emplace_back(qm, w);
            }
        }
    } else if (!is_prescribed_[static_cast<size_t>(a)]) {
        cols.emplace_back(dof_to_q_[static_cast<size_t>(a)], 1.0);
    }
    return cols;
}

Eigen::VectorXd TieEliminationTransform::apply_residual(
    const Eigen::VectorXd& R) const {
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(nretained());
    for (int a = 0; a < ndof_; ++a) {
        for (const auto& [qi, w] : t_columns(a)) {
            rhs[qi] += w * R[a];
        }
    }
    return rhs;
}

Eigen::SparseMatrix<double, Eigen::RowMajor> TieEliminationTransform::apply_tangent(
    const Eigen::SparseMatrix<double, Eigen::RowMajor>& K) const {
    const int nfree = nretained();
    // K' = T^T K T from triplets (setFromTriplets sums duplicates).
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(static_cast<size_t>(K.nonZeros()));
    for (int a = 0; a < K.outerSize(); ++a) {
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(K, a);
             it; ++it) {
            const int b = static_cast<int>(it.col());
            const double v = it.value();
            for (const auto& [qi, wa] : t_columns(a)) {
                for (const auto& [qj, wb] : t_columns(b)) {
                    triplets.emplace_back(qi, qj, wa * v * wb);
                }
            }
        }
    }
    Eigen::SparseMatrix<double, Eigen::RowMajor> Kt(nfree, nfree);
    Kt.setFromTriplets(triplets.begin(), triplets.end());
    return Kt;
}

Eigen::VectorXd TieEliminationTransform::recover_update(
    const Eigen::VectorXd& dq) const {
    Eigen::VectorXd du = Eigen::VectorXd::Zero(ndof_);
    for (int d = 0; d < ndof_; ++d) {
        const int qd = dof_to_q_[static_cast<size_t>(d)];
        if (qd >= 0) {
            du[d] = dq[qd];
        }
    }
    for (const auto& [s, r] : slave_row_) {
        double acc = 0.0;
        for (const auto& [m, w] : r->masters) {
            const int qm = dof_to_q_[static_cast<size_t>(m)];
            if (qm >= 0) {
                acc += w * dq[qm];
            }
        }
        du[s] = acc;
    }
    return du;
}

void TieEliminationTransform::enforce_rows(Eigen::VectorXd& u) const {
    // init expanded chained rows, so every master here is a terminal
    // (non-slave) dof: each slave writes only its own entry and the map
    // order is irrelevant.
    for (const auto& [s, r] : slave_row_) {
        double acc = 0.0;
        for (const auto& [m, w] : r->masters) {
            acc += w * u[m];
        }
        u[s] = acc;
    }
}

// ---------------------------------------------------------------------------
// DOF elimination (Section 3.3, Eqs. 22-25)
// ---------------------------------------------------------------------------

bool solve_with_tie_elimination(
    const Eigen::SparseMatrix<double, Eigen::RowMajor>& K,
    const Eigen::VectorXd& F,
    const std::vector<TieRow>& rows,
    const std::vector<int>& prescribed_dofs,
    const Eigen::VectorXd& prescribed_values,
    Eigen::VectorXd& u_out) {
    const int ndof = static_cast<int>(K.rows());
    if (K.cols() != K.rows() || F.size() != ndof ||
        prescribed_dofs.size() != static_cast<size_t>(prescribed_values.size())) {
        return false;  // caller error: size mismatch
    }

    TieEliminationTransform tf;
    if (!tf.init(ndof, rows, prescribed_dofs)) {
        return false;  // invalid rows (duplicate slave, cycle, bad dof)
    }
    const int nfree = tf.nretained();

    // u0: prescribed values plus the kept slave rows' prescribed-master
    // contributions (Eq. 22 evaluated at the prescribed values).
    Eigen::VectorXd u0 = Eigen::VectorXd::Zero(ndof);
    for (size_t i = 0; i < prescribed_dofs.size(); ++i) {
        u0[prescribed_dofs[i]] = prescribed_values[i];
    }
    for (const auto& [s, r] : tf.slave_rows()) {
        double acc = 0.0;
        for (const auto& [m, w] : r->masters) {
            if (tf.is_prescribed(m)) {
                acc += w * u0[m];
            }
        }
        u0[s] = acc;
    }

    // rhs = T^T (F - K u0); K' = T^T K T.
    const Eigen::VectorXd rhs = tf.apply_residual(F - K * u0);
    Eigen::SparseMatrix<double> Kt;
    Kt = tf.apply_tangent(K);

    // Solve (LDLT with METIS ordering + AMD/SparseLU fallbacks, same policy
    // family as linearstatic_runner). METIS nested dissection cuts fill-in
    // on 3D meshes (~2x less factorization time than the AMD default).
    Eigen::VectorXd q = Eigen::VectorXd::Zero(nfree);
    bool solved = false;
    if (nfree > 0) {
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower,
                             Eigen::MetisOrdering<int>>
            ldlt;
        ldlt.compute(Kt);
        if (ldlt.info() == Eigen::Success) {
            q = ldlt.solve(rhs);
            solved = (ldlt.info() == Eigen::Success);
        }
        if (!solved) {
            Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt_amd;
            ldlt_amd.compute(Kt);
            if (ldlt_amd.info() == Eigen::Success) {
                q = ldlt_amd.solve(rhs);
                solved = (ldlt_amd.info() == Eigen::Success);
            }
        }
        if (!solved) {
            Eigen::SparseLU<Eigen::SparseMatrix<double>> lu;
            lu.analyzePattern(Kt);
            lu.factorize(Kt);
            if (lu.info() == Eigen::Success) {
                q = lu.solve(rhs);
                solved = (lu.info() == Eigen::Success);
            }
        }
        if (!solved) {
            return false;
        }
    }

    // Recover u = u0 + T q.
    u_out = u0 + tf.recover_update(q);
    return true;
}

}  // namespace tiemortar
