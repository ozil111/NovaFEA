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
#include "solve/LdltPivotDiagnostics.h"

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

    // Cache the sparse T columns once so assembly does not hash-lookup and
    // allocate per stiffness entry.
    std::vector<char> is_slave(static_cast<size_t>(ndof), 0);
    for (const auto& [s, r] : slave_row_) {
        is_slave[static_cast<size_t>(s)] = 1;
    }
    t_offset_.assign(static_cast<size_t>(ndof) + 1, 0);
    t_entries_.clear();
    t_entries_.reserve(static_cast<size_t>(ndof));
    for (int a = 0; a < ndof; ++a) {
        t_offset_[static_cast<size_t>(a)] =
            static_cast<int>(t_entries_.size());
        if (is_slave[static_cast<size_t>(a)]) {
            for (const auto& [m, w] : slave_row_.at(a)->masters) {
                const int qm = dof_to_q_[static_cast<size_t>(m)];
                if (qm >= 0) {
                    t_entries_.emplace_back(qm, w);
                }
            }
        } else if (!is_prescribed_[static_cast<size_t>(a)]) {
            t_entries_.emplace_back(dof_to_q_[static_cast<size_t>(a)], 1.0);
        }
    }
    t_offset_[static_cast<size_t>(ndof)] =
        static_cast<int>(t_entries_.size());

    // Reverse the compressed T columns into per-retained-row source lists
    // (a ascending) for row-wise T^T K T assembly.
    const int nret = static_cast<int>(q_to_dof_.size());
    src_offset_.assign(static_cast<size_t>(nret) + 1, 0);
    for (const auto& entry : t_entries_) {
        ++src_offset_[static_cast<size_t>(entry.first) + 1];
    }
    for (int q = 0; q < nret; ++q) {
        src_offset_[static_cast<size_t>(q) + 1] +=
            src_offset_[static_cast<size_t>(q)];
    }
    src_entries_.resize(t_entries_.size());
    std::vector<int> cursor(src_offset_.begin(), src_offset_.end() - 1);
    for (int a = 0; a < ndof; ++a) {
        for (int k = t_offset_[static_cast<size_t>(a)];
             k < t_offset_[static_cast<size_t>(a) + 1]; ++k) {
            const auto& entry = t_entries_[static_cast<size_t>(k)];
            src_entries_[static_cast<size_t>(cursor[entry.first]++)] =
                {a, entry.second};
        }
    }
    return true;
}

Eigen::VectorXd TieEliminationTransform::apply_residual(
    const Eigen::VectorXd& R) const {
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(nretained());
    for (int a = 0; a < ndof_; ++a) {
        for (int k = t_offset_[static_cast<size_t>(a)];
             k < t_offset_[static_cast<size_t>(a) + 1]; ++k) {
            rhs[t_entries_[static_cast<size_t>(k)].first] +=
                t_entries_[static_cast<size_t>(k)].second * R[a];
        }
    }
    return rhs;
}

Eigen::SparseMatrix<double, Eigen::RowMajor> TieEliminationTransform::apply_tangent(
    const Eigen::SparseMatrix<double, Eigen::RowMajor>& K) const {
    const int nfree = nretained();
    // K' = T^T K T assembled one output row at a time. A dense per-row
    // accumulator (sized nfree) collects duplicates in the same order the
    // previous triplet path summed them, without materializing the expanded
    // triplet stream or transposing/sorting it.
    std::vector<double> acc(static_cast<size_t>(nfree), 0.0);
    std::vector<int> mark(static_cast<size_t>(nfree), -1);
    std::vector<int> touched;
    touched.reserve(256);

    std::vector<int> out_outer(static_cast<size_t>(nfree) + 1, 0);
    std::vector<int> out_inner;
    std::vector<double> out_values;
    out_inner.reserve(static_cast<size_t>(K.nonZeros()));
    out_values.reserve(static_cast<size_t>(K.nonZeros()));

    const auto* k_outer = K.outerIndexPtr();
    const auto* k_inner = K.innerIndexPtr();
    const auto* k_value = K.valuePtr();
    // Uncompressed matrices may have outerIndexPtr()[a + 1] beyond the live
    // entries of row a; use innerNonZeroPtr()[a] for the row length then.
    const bool k_compressed = K.isCompressed();
    const auto* k_row_nnz = K.innerNonZeroPtr();

    for (int qi = 0; qi < nfree; ++qi) {
        touched.clear();
        for (int ks = src_offset_[static_cast<size_t>(qi)];
             ks < src_offset_[static_cast<size_t>(qi) + 1]; ++ks) {
            const int a = src_entries_[static_cast<size_t>(ks)].first;
            const double wa = src_entries_[static_cast<size_t>(ks)].second;
            const int row_begin = static_cast<int>(k_outer[a]);
            const int row_end =
                k_compressed ? static_cast<int>(k_outer[a + 1])
                             : row_begin + static_cast<int>(k_row_nnz[a]);
            for (int kk = row_begin; kk < row_end; ++kk) {
                const int b = static_cast<int>(k_inner[kk]);
                const double wav = wa * k_value[kk];
                for (int kb = t_offset_[static_cast<size_t>(b)];
                     kb < t_offset_[static_cast<size_t>(b) + 1]; ++kb) {
                    const auto& eb = t_entries_[static_cast<size_t>(kb)];
                    const int qj = eb.first;
                    const double w = wav * eb.second;
                    if (mark[static_cast<size_t>(qj)] != qi) {
                        mark[static_cast<size_t>(qj)] = qi;
                        acc[static_cast<size_t>(qj)] = w;
                        touched.push_back(qj);
                    } else {
                        acc[static_cast<size_t>(qj)] += w;
                    }
                }
            }
        }
        std::sort(touched.begin(), touched.end());
        out_outer[static_cast<size_t>(qi)] =
            static_cast<int>(out_inner.size());
        for (int qj : touched) {
            out_inner.push_back(qj);
            out_values.push_back(acc[static_cast<size_t>(qj)]);
        }
    }
    out_outer[static_cast<size_t>(nfree)] =
        static_cast<int>(out_inner.size());

    Eigen::SparseMatrix<double, Eigen::RowMajor> Kt(nfree, nfree);
    Kt.reserve(static_cast<Eigen::Index>(out_inner.size()));
    for (int qi = 0; qi < nfree; ++qi) {
        Kt.startVec(qi);
        for (int p = out_outer[static_cast<size_t>(qi)];
             p < out_outer[static_cast<size_t>(qi) + 1]; ++p) {
            Kt.insertBackByOuterInner(qi, out_inner[static_cast<size_t>(p)]) =
                out_values[static_cast<size_t>(p)];
        }
    }
    Kt.finalize();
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
    Eigen::VectorXd& u_out,
    solve::PivotReport* pivot_report) {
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
    solve::PivotReport report;
    if (nfree > 0) {
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower,
                             Eigen::MetisOrdering<int>>
            ldlt;
        ldlt.compute(Kt);
        if (ldlt.info() == Eigen::Success) {
            // Retained equation qi maps to global dof q_to_dof_[qi].
            report = solve::check_ldlt_pivots(ldlt, Kt,
                                              tf.retained_to_dof().data());
            q = ldlt.solve(rhs);
            solved = (ldlt.info() == Eigen::Success) && q.allFinite();
        }
        if (!solved) {
            Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt_amd;
            ldlt_amd.compute(Kt);
            if (ldlt_amd.info() == Eigen::Success) {
                if (!report.available) {
                    report = solve::check_ldlt_pivots(
                        ldlt_amd, Kt, tf.retained_to_dof().data());
                }
                q = ldlt_amd.solve(rhs);
                solved = (ldlt_amd.info() == Eigen::Success) && q.allFinite();
            }
        }
        if (!solved) {
            Eigen::SparseLU<Eigen::SparseMatrix<double>> lu;
            lu.analyzePattern(Kt);
            lu.factorize(Kt);
            if (lu.info() == Eigen::Success) {
                q = lu.solve(rhs);
                solved = (lu.info() == Eigen::Success) && q.allFinite();
            }
        }
        if (pivot_report != nullptr) {
            *pivot_report = report;
        }
        if (!solved) {
            return false;
        }
    }

    // Recover u = u0 + T q.
    u_out = u0 + tf.recover_update(q);
    if (!u_out.allFinite()) {
        return false;
    }
    return true;
}

}  // namespace tiemortar
