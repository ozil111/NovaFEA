// system/contact/ContactSystem.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#include "contact/ContactSystem.h"

#include "contact/ContactGeometry.h"
#include "ContactSurfaceData.h"
#include "components/contact_components.h"
#include "components/mesh_components.h"
#include <spdlog/spdlog.h>
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>

namespace {

using Eigen::Vector3d;

} // namespace

void ContactSystem::reset_contact_forces(entt::registry& registry) {
    auto view = registry.view<Component::ContactForce>();
    for (auto entity : view) {
        auto& f = view.get<Component::ContactForce>(entity);
        f.fx = 0.0;
        f.fy = 0.0;
        f.fz = 0.0;
    }
}

void ContactSystem::compute_contact_forces(entt::registry& registry, double dt) {
    ContactDiagnostics diagnostics;

    auto* collection = registry.ctx().find<ContactSurfaceCollection>();
    if (collection == nullptr) {
        return;
    }

    // Explicit solver works on the current configuration
    // (Position + Displacement; Position itself is the reference).
    const ContactCoordFn coord = position_coord_fn(registry);

    for (const ContactSurfaceData& csd : collection->contacts) {
        if (csd.faces.empty() || csd.nodes.empty()) {
            continue;
        }

        const double cell = csd.search_cell_size;

        // --- Global search: bucket faces by the cells their AABB overlaps ---
        const FaceBucketGrid grid =
            ContactGeometry::build_face_buckets(registry, csd.faces, cell, coord);

        auto pair_excluded = [&](int surf_a, int surf_b) {
            if (surf_a == surf_b) {
                return !csd.self_contact;  // same-surface pairs need self contact
            }
            const int lo = std::min(surf_a, surf_b);
            const int hi = std::max(surf_a, surf_b);
            return std::find(csd.excluded_pairs.begin(), csd.excluded_pairs.end(),
                             std::make_pair(lo, hi)) != csd.excluded_pairs.end();
        };

        // --- Narrow phase: project every slave node onto nearby faces ---
        for (entt::entity slave : csd.nodes) {
            double sx = 0.0, sy = 0.0, sz = 0.0;
            coord(slave, sx, sy, sz);

            const std::vector<int>* bucket =
                ContactGeometry::query_cell(grid, sx, sy, sz);
            if (bucket == nullptr) {
                continue;
            }

            const int slave_body_it = [&]() {
                auto it = csd.node_body.find(slave);
                return it != csd.node_body.end() ? it->second : -1;
            }();
            const auto& slave_surfaces_it = csd.node_surfaces.find(slave);
            if (slave_surfaces_it == csd.node_surfaces.end()) {
                continue;
            }

            const double* m_slave_ptr = nullptr;
            if (auto* mass = registry.try_get<Component::Mass>(slave)) {
                m_slave_ptr = &mass->value;
            }
            if (m_slave_ptr == nullptr || *m_slave_ptr <= 0.0) {
                continue;
            }

            // Deepest-penetration selection: a slave node engages at most ONE
            // master face per step. Multiple simultaneous pairs on the same
            // node would stack penalty stiffnesses and push the effective
            // natural frequency beyond the central-difference stability limit.
            int best_fi = -1;
            ProjectionResult best_proj;
            double best_penetration = 0.0;

            for (int fi : *bucket) {
                const ContactSurfaceData::Face& face = csd.faces[static_cast<size_t>(fi)];

                // A node never contacts a face it belongs to
                bool own_face = false;
                for (int i = 0; i < face.nnodes; ++i) {
                    if (face.nodes[static_cast<size_t>(i)] == slave) { own_face = true; break; }
                }
                if (own_face) {
                    continue;
                }

                // Same-body exclusion (phase 1 has no self contact)
                if (!csd.self_contact && slave_body_it == face.body) {
                    continue;
                }

                // One-sided pairing (classical master/slave semantics applied
                // to every unordered surface pair): surface i drives its nodes
                // as slaves only against faces of surfaces j > i. Modelling
                // both directions would create two parallel springs per
                // interference, whose counter-play pumps energy at the
                // interface and destabilizes the explicit integration.
                int slave_surface = -1;
                for (int i : slave_surfaces_it->second) {
                    if (i < face.owner_surface &&
                        (slave_surface == -1 || i < slave_surface)) {
                        slave_surface = i;
                    }
                }
                if (slave_surface < 0) {
                    continue;  // node is not on the slave side of this pair
                }
                if (pair_excluded(slave_surface, face.owner_surface)) {
                    continue;
                }

                const ProjectionResult proj = ContactGeometry::project_node_to_face(
                    registry, face, sx, sy, sz, coord);
                if (!proj.valid || proj.gap >= 0.0) {
                    continue;  // no penetration
                }

                // Search-band filter: a node far behind a face (e.g. standing
                // beside the body, behind the plane extension of one of its
                // side faces) projects to a bogus "penetration". Two tiers:
                //   - plane projection strictly inside the face: penetrations
                //     up to the interior band are real interference;
                //   - projection on/near the face boundary: only a small
                //     penetration is accepted (a node just past the edge).
                const double penetration = -proj.gap;
                const double interior_band = 0.25 * cell;
                const double boundary_band = 0.02 * cell;
                const double search_band = (proj.min_weight < 0.05)
                                               ? boundary_band : interior_band;
                if (penetration > search_band) {
                    continue;
                }

                if (penetration > best_penetration) {
                    best_penetration = penetration;
                    best_fi = fi;
                    best_proj = proj;
                }
            }

            if (best_fi < 0) {
                continue;
            }

            // Mass-based penalty stiffness with a stability derating factor:
            // k = 0.05 * sfac * m_slave / dt^2 keeps the contact oscillation
            // period at ~45 steps (well resolved by the central difference),
            // avoiding the contact-ringing energy pumping seen with stiffer
            // penalties when pairs engage and separate repeatedly.
            const ContactSurfaceData::Face& face = csd.faces[static_cast<size_t>(best_fi)];
            const double k = 0.05 * csd.stiffness_scale * (*m_slave_ptr) / (dt * dt);

            // Normal contact damping (viscous): dissipates the ringing energy
            // that a pure penalty contact pumps in when pairs repeatedly
            // engage and separate within one time step. The damping force is
            // included in the pair force, so momentum is still exactly
            // balanced between slave and master nodes. Only the closing
            // relative velocity is damped (no adhesion when separating).
            double damping_mag = 0.0;
            if (auto* vel = registry.try_get<Component::Velocity>(slave)) {
                Vector3d v_rel(vel->vx, vel->vy, vel->vz);
                for (int i = 0; i < face.nnodes; ++i) {
                    const double wi = best_proj.weights[i];
                    if (wi == 0.0) {
                        continue;
                    }
                    if (const auto* vm = registry.try_get<Component::Velocity>(
                            face.nodes[static_cast<size_t>(i)])) {
                        v_rel -= wi * Vector3d(vm->vx, vm->vy, vm->vz);
                    }
                }
                const double v_n = v_rel.dot(best_proj.normal);  // < 0: closing
                if (v_n < 0.0) {
                    constexpr double kDampingRatio = 0.1;  // fraction of critical
                    const double c_damp =
                        2.0 * kDampingRatio * std::sqrt(k * (*m_slave_ptr));
                    damping_mag = -c_damp * v_n;
                }
            }

            const Vector3d f_slave =
                (k * best_penetration + damping_mag) * best_proj.normal;

            // Slave node force
            {
                auto& cf = registry.get<Component::ContactForce>(slave);
                cf.fx += f_slave.x();
                cf.fy += f_slave.y();
                cf.fz += f_slave.z();
            }

            // Master reaction distributed with the projection weights
            for (int i = 0; i < face.nnodes; ++i) {
                const double wi = best_proj.weights[i];
                if (wi == 0.0) {
                    continue;
                }
                auto& cf = registry.get<Component::ContactForce>(face.nodes[static_cast<size_t>(i)]);
                cf.fx -= wi * f_slave.x();
                cf.fy -= wi * f_slave.y();
                cf.fz -= wi * f_slave.z();
            }

            ++diagnostics.active_pairs;
            diagnostics.max_penetration =
                std::max(diagnostics.max_penetration, best_penetration);
        }
    }

    // --- Per-surface net contact force (sum of ContactForce over surface nodes) ---
    {
        int surface_count = 0;
        for (const ContactSurfaceData& csd : collection->contacts) {
            surface_count += static_cast<int>(csd.surfaces.size());
        }
        diagnostics.surface_force.assign(static_cast<size_t>(surface_count) * 3, 0.0);
        int s = 0;
        for (const ContactSurfaceData& csd : collection->contacts) {
            for (const auto& surface : csd.surfaces) {
                size_t base = static_cast<size_t>(s) * 3;
                for (entt::entity node : surface.nodes) {
                    if (auto* cf = registry.try_get<Component::ContactForce>(node)) {
                        diagnostics.surface_force[base + 0] += cf->fx;
                        diagnostics.surface_force[base + 1] += cf->fy;
                        diagnostics.surface_force[base + 2] += cf->fz;
                    }
                }
                ++s;
            }
        }
    }

    // Publish diagnostics (create on first use)
    auto* existing = registry.ctx().find<ContactDiagnostics>();
    if (existing != nullptr) {
        *existing = diagnostics;
    } else {
        registry.ctx().emplace<ContactDiagnostics>(diagnostics);
    }
}
