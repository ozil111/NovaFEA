// system/contact/ContactSystem.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#include "contact/ContactSystem.h"

#include "contact/ContactPreprocessor.h"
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

// --- Spatial hash for the uniform-grid bucket search -------------------------
inline std::size_t cell_hash(int ix, int iy, int iz) {
    // Spatial hashing; collisions only add candidate checks, never wrong results.
    const std::size_t hx = static_cast<std::size_t>(ix) * 73856093u;
    const std::size_t hy = static_cast<std::size_t>(iy) * 19349663u;
    const std::size_t hz = static_cast<std::size_t>(iz) * 83492791u;
    return hx ^ (hy << 1) ^ (hz << 2);
}

// --- Plane-projection contact test -------------------------------------------
// A node-to-face pair is valid when the node's ORTHOGONAL projection onto the
// face plane lands inside (or on) the face polygon. This is the standard
// node-to-segment interior test: clamped closest-point projections on slanted
// faces would otherwise produce spurious negative gaps for nodes hovering
// beyond a face edge, with forces proportional to pen/dt^2 (explosive).
struct ProjectionResult {
    bool valid = false;
    double gap = 0.0;          // signed distance along the outward face normal
    Vector3d normal = Vector3d::Zero();  // unit outward normal at the projection
    std::array<double, 4> weights{};  // face-node weights of the projection
    double min_weight = 1.0;   // smallest barycentric weight (0 = on boundary)
};

/**
 * @brief Test a node against a (tri or quad) master face
 * @details Quads are split into two triangles; the more penetrating one wins.
 *          The face normal is oriented outward using the parent element
 *          centroid, so the signed gap is negative iff the node lies behind
 *          the face with its plane projection inside the polygon.
 */
ProjectionResult project_node_to_face(entt::registry& registry,
                                      const ContactSurfaceData::Face& face,
                                      const Vector3d& p) {
    ProjectionResult result;

    const auto& p0 = registry.get<Component::Position>(face.nodes[0]);
    const Vector3d a(p0.x, p0.y, p0.z);
    const auto& p1 = registry.get<Component::Position>(face.nodes[1]);
    const Vector3d b(p1.x, p1.y, p1.z);
    const auto& p2 = registry.get<Component::Position>(face.nodes[2]);
    const Vector3d c(p2.x, p2.y, p2.z);
    Vector3d d = Vector3d::Zero();
    if (face.nnodes == 4) {
        const auto& p3 = registry.get<Component::Position>(face.nodes[3]);
        d = Vector3d(p3.x, p3.y, p3.z);
    }

    // Outward orientation: face centroid must lie on the outer side of the element
    Vector3d elem_centroid = Vector3d::Zero();
    {
        const auto& conn = registry.get<Component::Connectivity>(face.parent_element).nodes;
        for (entt::entity node : conn) {
            const auto& pos = registry.get<Component::Position>(node);
            elem_centroid += Vector3d(pos.x, pos.y, pos.z);
        }
        elem_centroid /= static_cast<double>(conn.size());
    }

    // Boundary tolerance for the "inside polygon" test
    const double eps = -1.0e-9;

    // Test one triangle; barycentric weights go to the face-node slots given
    // by 'slot' (face node indices of the triangle corners).
    auto project_tri = [&](const Vector3d& ta, const Vector3d& tb, const Vector3d& tc,
                           const int slot[3]) -> bool {
        const Vector3d n_raw = (tb - ta).cross(tc - ta);
        const double area2 = n_raw.norm();
        if (area2 < 1.0e-300) {
            return false;  // degenerate triangle
        }
        const Vector3d n_unit = n_raw / area2;
        const Vector3d face_centroid = (ta + tb + tc) / 3.0;
        const Vector3d n_out =
            (n_unit.dot(face_centroid - elem_centroid) >= 0.0) ? n_unit : -n_unit;

        // Signed height above the face plane and in-plane projection
        const double gap = (p - ta).dot(n_out);
        const Vector3d q = p - gap * n_out;

        // Barycentric coordinates of q within the triangle
        const Vector3d v0 = tb - ta;
        const Vector3d v1 = tc - ta;
        const Vector3d v2 = q - ta;
        const double d00 = v0.dot(v0);
        const double d01 = v0.dot(v1);
        const double d11 = v1.dot(v1);
        const double d20 = v2.dot(v0);
        const double d21 = v2.dot(v1);
        const double denom = d00 * d11 - d01 * d01;
        if (std::abs(denom) < 1.0e-300) {
            return false;
        }
        const double w_b = (d11 * d20 - d01 * d21) / denom;
        const double w_c = (d00 * d21 - d01 * d20) / denom;
        const double w_a = 1.0 - w_b - w_c;
        if (w_a < eps || w_b < eps || w_c < eps) {
            return false;  // plane projection falls outside the face polygon
        }

        if (!result.valid || gap < result.gap) {
            result.valid = true;
            result.gap = gap;
            result.normal = n_out;
            result.weights = {0.0, 0.0, 0.0, 0.0};
            result.weights[slot[0]] = w_a;
            result.weights[slot[1]] = w_b;
            result.weights[slot[2]] = w_c;
            result.min_weight = std::min(w_a, std::min(w_b, w_c));
        }
        return true;
    };

    if (face.nnodes == 3) {
        const int slot[3] = {0, 1, 2};
        project_tri(a, b, c, slot);
    } else {
        // Quad split into triangles (0,1,2) and (0,2,3) sharing the 0-2 diagonal.
        const int slot1[3] = {0, 1, 2};
        const int slot2[3] = {0, 2, 3};
        project_tri(a, b, c, slot1);
        project_tri(a, c, d, slot2);
    }
    return result;
}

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

    for (const ContactSurfaceData& csd : collection->contacts) {
        if (csd.faces.empty() || csd.nodes.empty()) {
            continue;
        }

        const double cell = csd.search_cell_size;
        const double margin = cell;  // AABB expansion: covers gaps up to one cell

        // --- Global search: bucket faces by the cells their AABB overlaps ---
        std::unordered_map<std::size_t, std::vector<int>> buckets;
        buckets.reserve(csd.faces.size() * 2);
        for (size_t fi = 0; fi < csd.faces.size(); ++fi) {
            const ContactSurfaceData::Face& face = csd.faces[fi];
            double minx = 1.0e300, miny = 1.0e300, minz = 1.0e300;
            double maxx = -1.0e300, maxy = -1.0e300, maxz = -1.0e300;
            for (int i = 0; i < face.nnodes; ++i) {
                const auto& pos = registry.get<Component::Position>(face.nodes[static_cast<size_t>(i)]);
                minx = std::min(minx, pos.x); maxx = std::max(maxx, pos.x);
                miny = std::min(miny, pos.y); maxy = std::max(maxy, pos.y);
                minz = std::min(minz, pos.z); maxz = std::max(maxz, pos.z);
            }
            const int ix0 = static_cast<int>(std::floor((minx - margin) / cell));
            const int ix1 = static_cast<int>(std::floor((maxx + margin) / cell));
            const int iy0 = static_cast<int>(std::floor((miny - margin) / cell));
            const int iy1 = static_cast<int>(std::floor((maxy + margin) / cell));
            const int iz0 = static_cast<int>(std::floor((minz - margin) / cell));
            const int iz1 = static_cast<int>(std::floor((maxz + margin) / cell));

            // Defensive guard: a pathological configuration (e.g. diverged
            // coordinates) would make the cell range explode. Skip the face
            // with a one-shot warning instead of looping effectively forever.
            constexpr int kMaxCellsPerAxis = 64;
            if (ix1 - ix0 > kMaxCellsPerAxis || iy1 - iy0 > kMaxCellsPerAxis ||
                iz1 - iz0 > kMaxCellsPerAxis) {
                static bool warned = false;
                if (!warned) {
                    spdlog::warn("ContactSystem: face AABB spans more than {} cells "
                                 "per axis; contact detection is unreliable (diverging "
                                 "solution?).", kMaxCellsPerAxis);
                    warned = true;
                }
                continue;
            }
            for (int ix = ix0; ix <= ix1; ++ix) {
                for (int iy = iy0; iy <= iy1; ++iy) {
                    for (int iz = iz0; iz <= iz1; ++iz) {
                        buckets[cell_hash(ix, iy, iz)].push_back(static_cast<int>(fi));
                    }
                }
            }
        }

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
            const auto& spos = registry.get<Component::Position>(slave);
            const Vector3d p(spos.x, spos.y, spos.z);

            const int node_cell_x = static_cast<int>(std::floor(spos.x / cell));
            const int node_cell_y = static_cast<int>(std::floor(spos.y / cell));
            const int node_cell_z = static_cast<int>(std::floor(spos.z / cell));
            const std::size_t key = cell_hash(node_cell_x, node_cell_y, node_cell_z);
            auto bucket_it = buckets.find(key);
            if (bucket_it == buckets.end()) {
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

            for (int fi : bucket_it->second) {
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

                const ProjectionResult proj = project_node_to_face(registry, face, p);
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
