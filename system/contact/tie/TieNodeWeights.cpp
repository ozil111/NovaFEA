// system/contact/tie/TieNodeWeights.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Node-to-surface tie weight kernel (see TieNodeWeights.h).

#include "contact/tie/TieNodeWeights.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace tiemortar {

namespace {

// Parent-domain slack of the "projection lies inside the facet" test. The
// boundary cases (a secondary node exactly on a main edge or vertex) must be
// accepted as interior, so the test is inclusive.
constexpr double kDomainEps = 1e-10;

// Parent coordinates of the facet corners (mortar::Facet parameterization).
Vec2 corner_xi(int corner, int nnodes) {
    if (nnodes == 3) {
        switch (corner) {
            case 0: return Vec2(0.0, 0.0);
            case 1: return Vec2(1.0, 0.0);
            default: return Vec2(0.0, 1.0);
        }
    }
    switch (corner) {
        case 0: return Vec2(-1.0, -1.0);
        case 1: return Vec2(1.0, -1.0);
        case 2: return Vec2(1.0, 1.0);
        default: return Vec2(-1.0, 1.0);
    }
}

bool inside_domain(const Facet& f, const Vec2& xi) {
    if (f.nnodes == 3) {
        return xi.x() >= -kDomainEps && xi.y() >= -kDomainEps &&
               xi.x() + xi.y() <= 1.0 + kDomainEps;
    }
    return std::abs(xi.x()) <= 1.0 + kDomainEps &&
           std::abs(xi.y()) <= 1.0 + kDomainEps;
}

Vec3 facet_point(const Facet& f, const Vec2& xi) {
    double N[4];
    mortar::facet_shape(f, xi, N);
    Vec3 x = Vec3::Zero();
    for (int a = 0; a < f.nnodes; ++a) {
        x += N[a] * f.x[static_cast<size_t>(a)];
    }
    return x;
}

// Surface frame of one facet at parent coordinates xi: the surface gradients
// of the facet shape functions (grad[a] . eu = dN_a/dxi, grad[a] . ev =
// dN_a/deta) and the unit normal n = (eu x ev)/|eu x ev| (same orientation
// as mortar::facet_plane). Returns false for a degenerate tangent map.
bool facet_surface_frame(const Facet& f, const Vec2& xi, Vec3 grad[4],
                         Vec3& normal) {
    Vec2 dN[4];
    mortar::facet_shape_grad(f, xi, dN);
    Vec3 eu = Vec3::Zero();
    Vec3 ev = Vec3::Zero();
    for (int a = 0; a < f.nnodes; ++a) {
        eu += dN[a].x() * f.x[static_cast<size_t>(a)];
        ev += dN[a].y() * f.x[static_cast<size_t>(a)];
    }
    const Vec3 c = eu.cross(ev);
    const double cl = c.norm();
    if (!std::isfinite(cl) || !(cl > 0.0)) {
        return false;
    }
    normal = c / cl;
    const double d00 = eu.dot(eu);
    const double d01 = eu.dot(ev);
    const double d11 = ev.dot(ev);
    const double det = d00 * d11 - d01 * d01;
    if (!std::isfinite(det) || !(det > 1e-24 * d00 * d11)) {
        return false;
    }
    for (int a = 0; a < 4; ++a) {
        grad[a].setZero();
    }
    for (int a = 0; a < f.nnodes; ++a) {
        const double ca = (d11 * dN[a].x() - d01 * dN[a].y()) / det;
        const double cb = (d00 * dN[a].y() - d01 * dN[a].x()) / det;
        grad[a] = ca * eu + cb * ev;
    }
    return true;
}

// Closest point candidate on one facet: parent coordinates and distance.
struct Candidate {
    bool valid = false;
    double distance = std::numeric_limits<double>::infinity();
    /// Closest point (inside the facet, or clamped to its boundary). Drives
    /// distance, tolerance and the normal-rotation surface gradient.
    Vec2 xi = Vec2::Zero();
    /// Plane-projection parent coordinates for the displacement shape
    /// functions; may lie outside the facet domain (extrapolation). Falls
    /// back to xi when the facet plane or inverse map is unavailable.
    Vec2 xi_interp = Vec2::Zero();
};

// Parent coordinates of the orthogonal projection onto the facet plane,
// without restricting the result to the facet domain.
bool plane_projection_xi(const Facet& f, const Vec3& x, Vec2& xi) {
    Vec3 x0, n;
    if (!mortar::facet_plane(f, x0, n)) {
        return false;  // degenerate facet
    }
    const Vec3 q = x - (x - x0).dot(n) * n;
    return mortar::facet_inverse(f, q, xi) && xi.allFinite();
}

Candidate interior_candidate(const Facet& f, const Vec3& x) {
    Candidate c;
    Vec2 xi;
    if (!plane_projection_xi(f, x, xi) || !inside_domain(f, xi)) {
        return c;
    }
    c.valid = true;
    c.xi = xi;
    c.xi_interp = xi;
    c.distance = (x - facet_point(f, xi)).norm();
    return c;
}

// Closest point on the facet boundary: the facet edges are straight segments
// for linear facets, so the parent coordinates vary linearly along an edge and
// no inverse map is needed.
Candidate boundary_candidate(const Facet& f, const Vec3& x) {
    Candidate best;
    for (int a = 0; a < f.nnodes; ++a) {
        const int b = (a + 1) % f.nnodes;
        const Vec3 pa = f.x[static_cast<size_t>(a)];
        const Vec3 pb = f.x[static_cast<size_t>(b)];
        const Vec3 ab = pb - pa;
        const double denom = ab.dot(ab);
        if (!(denom > 0.0) || !std::isfinite(denom)) {
            continue;  // degenerate edge
        }
        const double t = std::clamp((x - pa).dot(ab) / denom, 0.0, 1.0);
        const Vec3 c = pa + t * ab;
        const double d = (x - c).norm();
        if (!std::isfinite(d)) {
            continue;
        }
        if (!best.valid || d < best.distance) {
            best.valid = true;
            best.distance = d;
            best.xi = (1.0 - t) * corner_xi(a, f.nnodes) + t * corner_xi(b, f.nnodes);
        }
    }
    if (best.valid) {
        Vec2 xi_proj;
        best.xi_interp =
            plane_projection_xi(f, x, xi_proj) ? xi_proj : best.xi;
    }
    return best;
}

}  // namespace

NodeTieWeights assemble_node_tie_weights(
    const std::vector<Facet>& master_facets,
    const std::vector<std::array<int, 4>>& master_nodes,
    const std::vector<Vec3>& slave_positions,
    const std::vector<int>& slave_ids,
    double tolerance) {
    NodeTieWeights out;
    if (master_facets.empty()) {
        out.error = "node-to-surface tie: the main surface has no facets";
        return out;
    }
    if (master_nodes.size() != master_facets.size()) {
        out.error = "node-to-surface tie: main facet node ids do not match the facets";
        return out;
    }
    if (slave_positions.size() != slave_ids.size()) {
        out.error = "node-to-surface tie: secondary node ids do not match the positions";
        return out;
    }
    if (!(tolerance >= 0.0) || !std::isfinite(tolerance)) {
        out.error = "node-to-surface tie: invalid position tolerance";
        return out;
    }

    std::unordered_set<int> seen;
    for (size_t s = 0; s < slave_positions.size(); ++s) {
        if (!seen.insert(slave_ids[s]).second) {
            continue;  // a repeated secondary node would be a duplicate slave dof
        }
        const Vec3& x = slave_positions[s];

        size_t best_facet = 0;
        Candidate best;
        for (size_t fi = 0; fi < master_facets.size(); ++fi) {
            const Facet& f = master_facets[fi];
            if (f.nnodes != 3 && f.nnodes != 4) {
                continue;  // quadratic facets are out of the first-version scope
            }
            Candidate c = interior_candidate(f, x);
            const Candidate edge = boundary_candidate(f, x);
            if (edge.valid && (!c.valid || edge.distance < c.distance)) {
                c = edge;
            }
            if (!c.valid) {
                continue;
            }
            // Strict '<' keeps the first facet on equal distances, so the
            // selection is deterministic for nodes on shared edges/vertices.
            if (!best.valid || c.distance < best.distance) {
                best = c;
                best_facet = fi;
            }
        }

        if (!best.valid || !(best.distance <= tolerance)) {
            out.untied.push_back(slave_ids[s]);
            continue;
        }

        const Facet& f = master_facets[best_facet];
        // Displacement interpolation uses the plane-projection parent
        // coordinates (extrapolated when the projection lies outside the
        // facet); the normal-rotation term below stays at the boundary point.
        double N[4];
        mortar::facet_shape(f, best.xi_interp, N);

        NodeTieRow row;
        row.slave = slave_ids[s];
        row.distance = best.distance;
        double total = 0.0;
        for (int a = 0; a < f.nnodes; ++a) {
            const int master = master_nodes[best_facet][static_cast<size_t>(a)];
            const double w = N[a];
            if (master < 0 || w == 0.0) {
                continue;
            }
            if (master == slave_ids[s]) {
                continue;  // a self reference would make the elimination cyclic
            }
            row.masters.push_back(master);
            row.weights.push_back(w);
            total += w;
        }
        if (row.masters.empty() || !(std::abs(total) > 0.0) ||
            !std::isfinite(total)) {
            // Only the secondary node itself covers the closest point: there
            // is no constraint to impose.
            out.untied.push_back(slave_ids[s]);
            continue;
        }
        double scale = 1.0;
        if (std::abs(total - 1.0) > 1e-12) {
            scale = total;
            for (double& w : row.weights) {
                w /= total;  // renormalize after dropping zero/self entries
            }
        }
        // Retained-gap normal-rotation coupling: an initial signed normal
        // offset h = (X_s - X_p) . n moves with the main facet normal, adding
        // the first-order term -h (grad_s N_j (x) n) u_j to u_s.
        Vec3 grad[4];
        Vec3 normal = Vec3::Zero();
        if (facet_surface_frame(f, best.xi, grad, normal)) {
            const double h = (x - facet_point(f, best.xi)).dot(normal);
            if (h != 0.0 && std::isfinite(h)) {
                for (int a = 0; a < f.nnodes; ++a) {
                    const int master =
                        master_nodes[best_facet][static_cast<size_t>(a)];
                    if (master < 0 || master == slave_ids[s]) {
                        continue;  // self reference would make the row cyclic
                    }
                    const Eigen::Matrix3d block =
                        -(h / scale) * (grad[a] * normal.transpose());
                    if (!block.allFinite() ||
                        !(block.cwiseAbs().maxCoeff() > 0.0)) {
                        continue;
                    }
                    row.offset_masters.push_back(master);
                    row.offset_weights.push_back(block);
                }
            }
        }
        out.rows.push_back(std::move(row));
    }
    return out;
}

}  // namespace tiemortar
