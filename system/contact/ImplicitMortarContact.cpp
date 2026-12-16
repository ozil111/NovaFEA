// system/contact/ImplicitMortarContact.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Implicit mortar segment-to-segment contact — entt-backed assembly layer.

#include "contact/ImplicitMortarContact.h"

#include "MortarSurfaceData.h"  // MortarSurfaceCollection
#include "contact/MortarAssembly.h"
#include "components/contact_components.h"
#include "components/material_components.h"
#include "components/mesh_components.h"
#include "TopologyData.h"
#include "DofMap.h"
#include <spdlog/spdlog.h>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace {

using mortar_asm::Vec3;

// Characteristic length of the parent element (parallelepiped volume^(1/3);
// same definition as the tie/general-contact penalties).
double element_h_char(entt::registry& registry, entt::entity element) {
    const auto& conn = registry.get<Component::Connectivity>(element).nodes;
    auto pos = [&registry](entt::entity n) {
        const auto& p = registry.get<Component::Position>(n);
        return Vec3(p.x, p.y, p.z);
    };
    const Vec3 x1 = pos(conn[0]);
    double volume = 0.0;
    if (conn.size() == 8) {
        volume = std::abs((pos(conn[1]) - x1).cross(pos(conn[3]) - x1)
                              .dot(pos(conn[4]) - x1));
    } else if (conn.size() == 4) {
        volume = std::abs((pos(conn[1]) - x1).cross(pos(conn[2]) - x1)
                              .dot(pos(conn[3]) - x1)) / 6.0;
    } else {
        return 0.0;
    }
    return std::cbrt(volume);
}

// Per-increment evaluation context of one mortar contact definition.
struct ContactContext {
    mortar_asm::Problem problem;
    std::vector<Vec3> x1;  // slave trial coordinates
    std::vector<Vec3> x2;  // master trial coordinates
    std::vector<int> slave_dof;
    std::vector<int> master_dof;
    std::vector<double> lambda;
};

// Materialize the plain-data problem (fixed derived data + penalty modulus).
bool build_problem(entt::registry& registry, const MortarSurfaceData& msd,
                   mortar_asm::Problem& p) {
    p.n_slave = static_cast<int>(msd.slave_nodes.size());
    p.n_master = 0;
    p.kappa = 0.0;
    p.n_gauss = 7;

    std::unordered_map<entt::entity, int> sidx;
    sidx.reserve(msd.slave_nodes.size());
    for (size_t i = 0; i < msd.slave_nodes.size(); ++i) {
        sidx[msd.slave_nodes[i]] = static_cast<int>(i);
    }
    std::unordered_map<entt::entity, int> midx;
    for (const auto& face : msd.master_faces) {
        for (int i = 0; i < face.nnodes; ++i) {
            const entt::entity n = face.nodes[static_cast<size_t>(i)];
            if (!midx.contains(n)) {
                midx[n] = p.n_master++;
            }
        }
    }

    for (const auto& face : msd.slave_faces) {
        std::array<int, 4> conn{};
        for (int i = 0; i < face.nnodes; ++i) {
            conn[static_cast<size_t>(i)] =
                sidx.at(face.nodes[static_cast<size_t>(i)]);
        }
        p.slave_conn.push_back(conn);
        p.slave_nnodes.push_back(face.nnodes);
    }
    for (const auto& face : msd.master_faces) {
        std::array<int, 4> conn{};
        for (int i = 0; i < face.nnodes; ++i) {
            conn[static_cast<size_t>(i)] =
                midx.at(face.nodes[static_cast<size_t>(i)]);
        }
        p.master_conn.push_back(conn);
        p.master_nnodes.push_back(face.nnodes);
    }

    // Corner adjacency + reference norms (Appendix A) from the reference
    // configuration.
    auto pos = [&registry](entt::entity n) {
        const auto& c = registry.get<Component::Position>(n);
        return Vec3(c.x, c.y, c.z);
    };
    p.corners.resize(msd.slave_nodes.size());
    p.ref_sum_norm.assign(msd.slave_nodes.size(), 0.0);
    for (size_t ni = 0; ni < msd.slave_nodes.size(); ++ni) {
        const entt::entity node = msd.slave_nodes[ni];
        const Vec3 xa = pos(node);
        Vec3 sum_ref = Vec3::Zero();
        const auto it = msd.slave_node_corners.find(node);
        if (it == msd.slave_node_corners.end()) {
            continue;
        }
        for (const auto& cr : it->second) {
            const auto& f = msd.slave_faces[static_cast<size_t>(cr.face)];
            const int nn = f.nnodes;
            const entt::entity prev_e =
                f.nodes[static_cast<size_t>((cr.index + nn - 1) % nn)];
            const entt::entity next_e =
                f.nodes[static_cast<size_t>((cr.index + 1) % nn)];
            const Vec3 u = xa - pos(prev_e);
            const Vec3 w = pos(next_e) - xa;
            const double rcn = u.cross(w).norm();
            if (rcn <= 0.0) {
                return false;  // degenerate reference corner
            }
            // Contact-normal convention: v_A must point ALONG the contact
            // push (away from the master body), i.e. OPPOSITE the slave
            // face's outward normal (which the orientation filter made point
            // toward the master). The corner edges are therefore stored
            // SWAPPED so the runtime cross (x_A - x_next) x (x_prev - x_A)
            // = -(outward) yields v_A with penetration giving
            // g_n = g_vec . v_hat <= 0 (Eq. 3) and f = p v_hat pushing the
            // bodies apart.
            sum_ref += -(u.cross(w)) / rcn;
            p.corners[ni].push_back(
                mortar_asm::Corner{sidx.at(next_e), sidx.at(prev_e), rcn});
        }
        p.ref_sum_norm[ni] = sum_ref.norm();
        if (p.ref_sum_norm[ni] <= 0.0) {
            return false;
        }
    }

    // Penalty modulus: pressure/volume (g_A is a volume). h from the first
    // slave parent element reproduces the node-to-segment penalty scale on
    // uniform meshes.
    double h = 0.0;
    if (!msd.slave_faces.empty() &&
        registry.all_of<Component::Connectivity>(
            msd.slave_faces.front().parent_element)) {
        h = element_h_char(registry, msd.slave_faces.front().parent_element);
    }
    if (h <= 0.0) {
        return false;
    }
    p.kappa = msd.stiffness_scale * msd.e_ref / (h * h * h);
    p.gap_tol = 0.05 * h;  // activation band (N2S-like; PSD tangent inside)
    return true;
}

// Build the per-increment context: problem + trial coordinates + multipliers.
bool build_context(entt::registry& registry, const MortarSurfaceData& msd,
                   const Eigen::VectorXd& u, const DofMap& dof_map, int ndof,
                   const MortarStateCollection* states, size_t ci,
                   ContactContext& ctx) {
    if (!build_problem(registry, msd, ctx.problem)) {
        return false;
    }
    const mortar_asm::Problem& problem = ctx.problem;

    std::unordered_map<entt::entity, int> midx;
    {
        int m = 0;
        for (const auto& face : msd.master_faces) {
            for (int i = 0; i < face.nnodes; ++i) {
                const entt::entity n = face.nodes[static_cast<size_t>(i)];
                if (!midx.contains(n)) {
                    midx[n] = m++;
                }
            }
        }
    }

    ctx.x1.resize(problem.n_slave);
    ctx.x2.resize(problem.n_master);
    ctx.slave_dof.assign(problem.n_slave, -1);
    ctx.master_dof.assign(problem.n_master, -1);
    for (int i = 0; i < problem.n_slave; ++i) {
        const entt::entity n = msd.slave_nodes[static_cast<size_t>(i)];
        const auto& c = registry.get<Component::Position>(n);
        Vec3 x(c.x, c.y, c.z);
        const int base = dof_map.get_dof_index(n, 0);
        ctx.slave_dof[static_cast<size_t>(i)] = base;
        if (base >= 0 && base + 2 < ndof) {
            x += Vec3(u[base], u[base + 1], u[base + 2]);
        }
        ctx.x1[static_cast<size_t>(i)] = x;
    }
    for (const auto& [n, idx] : midx) {
        const auto& c = registry.get<Component::Position>(n);
        Vec3 x(c.x, c.y, c.z);
        const int base = dof_map.get_dof_index(n, 0);
        ctx.master_dof[static_cast<size_t>(idx)] = base;
        if (base >= 0 && base + 2 < ndof) {
            x += Vec3(u[base], u[base + 1], u[base + 2]);
        }
        ctx.x2[static_cast<size_t>(idx)] = x;
    }

    ctx.lambda.assign(problem.n_slave, 0.0);
    if (msd.augmented_lagrange && states != nullptr &&
        ci < states->per_contact.size()) {
        for (int i = 0; i < problem.n_slave; ++i) {
            const entt::entity n = msd.slave_nodes[static_cast<size_t>(i)];
            const auto it = states->per_contact[ci].find(n);
            if (it != states->per_contact[ci].end()) {
                ctx.lambda[static_cast<size_t>(i)] =
                    it->second.trial_valid ? it->second.lambda_trial
                                           : it->second.lambda;
            }
        }
    }
    return true;
}

int ev0_pairs_count(const mortar_asm::Problem& p, const ContactContext& ctx);
int node_states_active(const std::vector<mortar_asm::NodeState>& ns);

}  // namespace

bool ImplicitMortarContact::assemble_mortar(entt::registry& registry,
                                            const MortarStateCollection& states,
                                            const Eigen::VectorXd& u,
                                            Eigen::VectorXd* F_int,
                                            std::vector<AssemblySystem::Triplet>* triplets) {
    const auto* collection = registry.ctx().find<MortarSurfaceCollection>();
    if (collection == nullptr || collection->contacts.empty()) {
        return true;
    }
    if (!registry.ctx().contains<DofMap>()) {
        spdlog::error("ImplicitMortarContact: DofMap not found in Context.");
        return false;
    }
    const auto& dof_map = registry.ctx().get<DofMap>();
    const int ndof = dof_map.num_total_dofs;

    // Serial loop in materialized order: bitwise reproducible (P7).
    for (size_t ci = 0; ci < collection->contacts.size(); ++ci) {
        const MortarSurfaceData& msd = collection->contacts[ci];
        ContactContext ctx;
        if (!build_context(registry, msd, u, dof_map, ndof, &states, ci, ctx)) {
            spdlog::error("ImplicitMortarContact: context build failed for "
                          "mortar contact {}.", msd.ctid);
            return false;
        }
        const mortar_asm::Problem& problem = ctx.problem;

        // Residual.
        std::vector<Vec3> f1;
        std::vector<Vec3> f2;
        std::vector<mortar_asm::NodeState> node_states;
        if (!mortar_asm::residual(problem, ctx.x1, ctx.x2, ctx.lambda, f1, f2,
                                  &node_states)) {
            spdlog::error("ImplicitMortarContact: residual evaluation failed "
                          "for mortar contact {}.", msd.ctid);
            return false;
        }

        // Sign convention (F_int = internal RESISTING force): subtract the
        // physical contact force on every node (slave push f1, master
        // reaction f2; f1 + f2 = 0 by the consistency condition, Eq. 15).
        if (F_int != nullptr) {
            for (int i = 0; i < problem.n_slave; ++i) {
                const int base = ctx.slave_dof[static_cast<size_t>(i)];
                if (base < 0 || base + 2 >= ndof) {
                    continue;
                }
                for (int d = 0; d < 3; ++d) {
                    (*F_int)(base + d) -= f1[static_cast<size_t>(i)][d];
                }
            }
            for (int i = 0; i < problem.n_master; ++i) {
                const int base = ctx.master_dof[static_cast<size_t>(i)];
                if (base < 0 || base + 2 >= ndof) {
                    continue;
                }
                for (int d = 0; d < 3; ++d) {
                    (*F_int)(base + d) -= f2[static_cast<size_t>(i)][d];
                }
            }
        }

        // Exact tangent (non-symmetric, Eqs. 25-43).
        if (triplets != nullptr) {
            mortar_asm::Evaluated ev;
            if (!mortar_asm::evaluate(problem, ctx.x1, ctx.x2, ctx.lambda,
                                      ev)) {
                return false;
            }
            auto dof_of = [&](int node) {
                return (node < problem.n_slave)
                           ? ctx.slave_dof[static_cast<size_t>(node)]
                           : ctx.master_dof[static_cast<size_t>(
                                 node - problem.n_slave)];
            };
            mortar_asm::tangent(
                problem, ctx.x1, ctx.x2, ctx.lambda, ev,
                [&](int i, int j, const Eigen::Matrix3d& blk) {
                    const int ri = dof_of(i);
                    const int cj = dof_of(j);
                    if (ri < 0 || cj < 0 || ri + 2 >= ndof || cj + 2 >= ndof) {
                        return;
                    }
                    for (int r = 0; r < 3; ++r) {
                        for (int c2 = 0; c2 < 3; ++c2) {
                            // F_int = -f_physical: the assembled tangent is
                            // the NEGATED derivative of the contact force
                            // (matches the +k n n^T of ImplicitContact).
                            const double val = -blk(r, c2);
                            if (val != 0.0) {
                                triplets->emplace_back(ri + r, cj + c2, val);
                            }
                        }
                    }
                });
        }
    }
    return true;
}

std::optional<double> ImplicitMortarContact::alm_augment_mortar(entt::registry& registry,
                                                 MortarStateCollection& states,
                                                 const Eigen::VectorXd& u) {
    const auto* collection = registry.ctx().find<MortarSurfaceCollection>();
    if (collection == nullptr || collection->contacts.empty()) {
        return 0.0;
    }
    if (states.per_contact.size() < collection->contacts.size()) {
        states.resize_for(collection->contacts.size());
    }
    if (!registry.ctx().contains<DofMap>()) {
        return std::nullopt;
    }
    const auto& dof_map = registry.ctx().get<DofMap>();
    const int ndof = dof_map.num_total_dofs;

    double corr_max = 0.0;
    for (size_t ci = 0; ci < collection->contacts.size(); ++ci) {
        const MortarSurfaceData& msd = collection->contacts[ci];
        if (!msd.augmented_lagrange) {
            continue;
        }
        ContactContext ctx;
        if (!build_context(registry, msd, u, dof_map, ndof, &states, ci, ctx)) {
            spdlog::error("ImplicitMortarContact: context build failed during "
                          "ALM augmentation (contact {}).", msd.ctid);
            return std::nullopt;
        }
        std::vector<Vec3> f1;
        std::vector<Vec3> f2;
        std::vector<mortar_asm::NodeState> node_states;
        if (!mortar_asm::residual(ctx.problem, ctx.x1, ctx.x2, ctx.lambda,
                                  f1, f2, &node_states)) {
            return std::nullopt;
        }
        for (int i = 0; i < ctx.problem.n_slave; ++i) {
            const mortar_asm::NodeState& st = node_states[static_cast<size_t>(i)];
            if (!st.active) {
                continue;  // untouched band nodes must not drive the loop
            }
            const entt::entity n = msd.slave_nodes[static_cast<size_t>(i)];
            MortarNodeState& s = states.per_contact[ci][n];
            // Signed-gap update: penetrating pairs (g_n < 0) raise lambda,
            // opening pairs reduce it toward zero (never tensile). The update
            // base is the EFFECTIVE multiplier (staged trial, else committed)
            // — the same one residual/assembly use — so re-augmenting a
            // converged state with a nonzero trial multiplier keeps it.
            const double lambda_eff = ctx.lambda[static_cast<size_t>(i)];
            const double update = lambda_eff - ctx.problem.kappa * st.gap;
            if (!std::isfinite(update)) return std::nullopt;
            const double lambda_new = std::max(0.0, update);
            s.lambda_trial = lambda_new;
            s.trial_valid = true;
            corr_max = std::max(corr_max, std::abs(lambda_new - lambda_eff));
        }
    }
    return corr_max;
}

bool ImplicitMortarContact::commit_mortar_state(entt::registry& registry,
                                                MortarStateCollection& states,
                                                const Eigen::VectorXd& u) {
    const auto* collection = registry.ctx().find<MortarSurfaceCollection>();
    if (collection == nullptr || collection->contacts.empty()) {
        return true;
    }
    if (!registry.ctx().contains<DofMap>()) {
        spdlog::error("ImplicitMortarContact: cannot finalize history without a DOF map.");
        return false;
    }
    if (states.per_contact.size() < collection->contacts.size()) {
        states.resize_for(collection->contacts.size());
    }
    const auto& dof_map = registry.ctx().get<DofMap>();
    const int ndof = dof_map.num_total_dofs;

    for (size_t ci = 0; ci < collection->contacts.size(); ++ci) {
        const MortarSurfaceData& msd = collection->contacts[ci];
        if (!msd.augmented_lagrange) {
            continue;
        }
        ContactContext ctx;
        if (!build_context(registry, msd, u, dof_map, ndof, &states, ci, ctx)) {
            spdlog::error("ImplicitMortarContact: cannot build contact {} for history finalization.",
                          msd.ctid);
            return false;
        }
        std::vector<Vec3> f1;
        std::vector<Vec3> f2;
        std::vector<mortar_asm::NodeState> node_states;
        if (!mortar_asm::residual(ctx.problem, ctx.x1, ctx.x2, ctx.lambda,
                                  f1, f2, &node_states)) {
            spdlog::error("ImplicitMortarContact: residual evaluation failed for contact {} "
                          "during history finalization.", msd.ctid);
            return false;
        }
        // Promote staged multipliers; forget multipliers of nodes with no
        // overlapping pairs (full separation forgets the ALM history).
        std::unordered_set<entt::entity> engaged;
        for (int i = 0; i < ctx.problem.n_slave; ++i) {
            if (node_states[static_cast<size_t>(i)].tributary > 0.0) {
                engaged.insert(msd.slave_nodes[static_cast<size_t>(i)]);
            }
        }
        for (int i = 0; i < ctx.problem.n_slave; ++i) {
            const entt::entity n = msd.slave_nodes[static_cast<size_t>(i)];
            MortarNodeState& s = states.per_contact[ci][n];
            if (engaged.contains(n) && s.trial_valid) {
                s.lambda = s.lambda_trial;
            }
            s.lambda_trial = 0.0;
            s.trial_valid = false;
            if (!engaged.contains(n)) {
                s.lambda = 0.0;
            }
        }
    }
    return true;
}

bool ImplicitMortarContact::evaluate_mortar_diagnostics(
    entt::registry& registry, const MortarStateCollection& states,
    const Eigen::VectorXd& u, int surface_offset, ContactDiagnostics& diag) {
    const auto* collection = registry.ctx().find<MortarSurfaceCollection>();
    if (collection == nullptr || collection->contacts.empty()) {
        return true;
    }
    if (!registry.ctx().contains<DofMap>()) {
        return false;
    }
    const auto& dof_map = registry.ctx().get<DofMap>();
    const int ndof = dof_map.num_total_dofs;

    // Two surfaces per mortar contact (non-mortar + mortar), appended after
    // the general-contact surfaces.
    diag.surface_force.resize(static_cast<size_t>(surface_offset) * 3 +
                              collection->contacts.size() * 6, 0.0);

    for (size_t ci = 0; ci < collection->contacts.size(); ++ci) {
        const MortarSurfaceData& msd = collection->contacts[ci];
        ContactContext ctx;
        if (!build_context(registry, msd, u, dof_map, ndof, &states, ci, ctx)) {
            return false;
        }
        std::vector<Vec3> f1;
        std::vector<Vec3> f2;
        std::vector<mortar_asm::NodeState> node_states;
        if (!mortar_asm::residual(ctx.problem, ctx.x1, ctx.x2, ctx.lambda,
                                  f1, f2, &node_states)) {
            return false;
        }
        // Force-based statistics: a node counts as active when it carries
        // pressure; the penetration equivalent is the tributary-normalized
        // gap (the paper's convergence measure, Section 5).
        const size_t slave_base =
            static_cast<size_t>(surface_offset) * 3 + static_cast<size_t>(ci) * 6;
        for (int i = 0; i < ctx.problem.n_slave; ++i) {
            const mortar_asm::NodeState& st = node_states[static_cast<size_t>(i)];
            if (!st.active) {
                continue;
            }
            ++diag.active_pairs;
            if (st.tributary > 0.0) {
                diag.max_penetration =
                    std::max(diag.max_penetration, -st.gap / st.tributary);
            }
            // Slave-side surface force: physical contact force.
            const size_t sbase = slave_base;
            if (sbase + 2 < diag.surface_force.size()) {
                diag.surface_force[sbase + 0] += f1[static_cast<size_t>(i)][0];
                diag.surface_force[sbase + 1] += f1[static_cast<size_t>(i)][1];
                diag.surface_force[sbase + 2] += f1[static_cast<size_t>(i)][2];
            }
        }
        // Master-side surface force: physical reaction (sums to -f1).
        const size_t mbase = slave_base + 3;
        if (mbase + 2 < diag.surface_force.size()) {
            for (int c = 0; c < ctx.problem.n_master; ++c) {
                diag.surface_force[mbase + 0] += f2[static_cast<size_t>(c)][0];
                diag.surface_force[mbase + 1] += f2[static_cast<size_t>(c)][1];
                diag.surface_force[mbase + 2] += f2[static_cast<size_t>(c)][2];
            }
        }
    }
    return true;
}
