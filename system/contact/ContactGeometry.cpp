// system/contact/ContactGeometry.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#include "contact/ContactGeometry.h"

#include "components/mesh_components.h"
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>

using Eigen::Vector3d;

std::size_t ContactGeometry::cell_hash(int ix, int iy, int iz) {
    const std::size_t hx = static_cast<std::size_t>(ix) * 73856093u;
    const std::size_t hy = static_cast<std::size_t>(iy) * 19349663u;
    const std::size_t hz = static_cast<std::size_t>(iz) * 83492791u;
    return hx ^ (hy << 1) ^ (hz << 2);
}

ContactCoordFn position_coord_fn(entt::registry& registry) {
    return [&registry](entt::entity node, double& x, double& y, double& z) {
        // Current configuration of the explicit path: Position (reference,
        // never written by the solver) + Displacement.
        const auto& p = registry.get<Component::Position>(node);
        x = p.x;
        y = p.y;
        z = p.z;
        if (const auto* d = registry.try_get<Component::Displacement>(node)) {
            x += d->dx;
            y += d->dy;
            z += d->dz;
        }
    };
}

FaceBucketGrid ContactGeometry::build_face_buckets(
    entt::registry& registry,
    const std::vector<ContactSurfaceData::Face>& faces,
    double cell,
    const ContactCoordFn& coord) {

    FaceBucketGrid grid;
    grid.cell = cell;
    grid.margin = cell;  // AABB expansion: covers gaps up to one cell

    grid.buckets.reserve(faces.size() * 2);
    for (size_t fi = 0; fi < faces.size(); ++fi) {
        const ContactSurfaceData::Face& face = faces[fi];
        double minx = 1.0e300, miny = 1.0e300, minz = 1.0e300;
        double maxx = -1.0e300, maxy = -1.0e300, maxz = -1.0e300;
        for (int i = 0; i < face.nnodes; ++i) {
            double x = 0.0, y = 0.0, z = 0.0;
            coord(face.nodes[static_cast<size_t>(i)], x, y, z);
            minx = std::min(minx, x); maxx = std::max(maxx, x);
            miny = std::min(miny, y); maxy = std::max(maxy, y);
            minz = std::min(minz, z); maxz = std::max(maxz, z);
        }
        const int ix0 = static_cast<int>(std::floor((minx - grid.margin) / cell));
        const int ix1 = static_cast<int>(std::floor((maxx + grid.margin) / cell));
        const int iy0 = static_cast<int>(std::floor((miny - grid.margin) / cell));
        const int iy1 = static_cast<int>(std::floor((maxy + grid.margin) / cell));
        const int iz0 = static_cast<int>(std::floor((minz - grid.margin) / cell));
        const int iz1 = static_cast<int>(std::floor((maxz + grid.margin) / cell));

        // Defensive guard: a pathological configuration (e.g. diverged
        // coordinates) would make the cell range explode. Skip the face
        // with a one-shot warning instead of looping effectively forever.
        constexpr int kMaxCellsPerAxis = 64;
        if (ix1 - ix0 > kMaxCellsPerAxis || iy1 - iy0 > kMaxCellsPerAxis ||
            iz1 - iz0 > kMaxCellsPerAxis) {
            static bool warned = false;
            if (!warned) {
                spdlog::warn("ContactGeometry: face AABB spans more than {} cells "
                             "per axis; contact detection is unreliable (diverging "
                             "solution?).", kMaxCellsPerAxis);
                warned = true;
            }
            continue;
        }
        for (int ix = ix0; ix <= ix1; ++ix) {
            for (int iy = iy0; iy <= iy1; ++iy) {
                for (int iz = iz0; iz <= iz1; ++iz) {
                    grid.buckets[cell_hash(ix, iy, iz)].push_back(static_cast<int>(fi));
                }
            }
        }
    }
    return grid;
}

const std::vector<int>* ContactGeometry::query_cell(const FaceBucketGrid& grid,
                                                    double x, double y, double z) {
    const int ix = static_cast<int>(std::floor(x / grid.cell));
    const int iy = static_cast<int>(std::floor(y / grid.cell));
    const int iz = static_cast<int>(std::floor(z / grid.cell));
    auto it = grid.buckets.find(cell_hash(ix, iy, iz));
    return it != grid.buckets.end() ? &it->second : nullptr;
}

ProjectionResult ContactGeometry::project_node_to_face(
    entt::registry& registry,
    const ContactSurfaceData::Face& face,
    double px, double py, double pz,
    const ContactCoordFn& coord) {

    ProjectionResult result;
    const Vector3d p(px, py, pz);

    double ax = 0.0, ay = 0.0, az = 0.0;
    coord(face.nodes[0], ax, ay, az);
    double bx = 0.0, by = 0.0, bz = 0.0;
    coord(face.nodes[1], bx, by, bz);
    double cx = 0.0, cy = 0.0, cz = 0.0;
    coord(face.nodes[2], cx, cy, cz);
    const Vector3d a(ax, ay, az);
    const Vector3d b(bx, by, bz);
    const Vector3d c(cx, cy, cz);
    Vector3d d = Vector3d::Zero();
    if (face.nnodes == 4) {
        double dx = 0.0, dy = 0.0, dz = 0.0;
        coord(face.nodes[3], dx, dy, dz);
        d = Vector3d(dx, dy, dz);
    }

    // Outward orientation: face centroid must lie on the outer side of the element
    Vector3d elem_centroid = Vector3d::Zero();
    {
        const auto& conn = registry.get<Component::Connectivity>(face.parent_element).nodes;
        for (entt::entity node : conn) {
            double x = 0.0, y = 0.0, z = 0.0;
            coord(node, x, y, z);
            elem_centroid += Vector3d(x, y, z);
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
        if (result.valid) {
            // min_weight must reflect the quad polygon, not the split
            // triangles: a projection onto the shared internal diagonal
            // (e.g. point (x,x) on a unit square) gets a zero triangle
            // weight although it lies inside the face, which downstream
            // misclassifies as a boundary candidate and applies the much
            // smaller boundary search band. Recompute min_weight from the
            // quad's bilinear corner weights, which stay positive on the
            // diagonal and vanish only on the true polygon boundary.
            const Vector3d q = p - result.gap * result.normal;
            Vector3d e1 = b - a;
            const double e1_len = e1.norm();
            if (e1_len > 1.0e-300) {
                e1 /= e1_len;
                const Vector3d e2 = result.normal.cross(e1);
                const auto to2d = [&a, &e1, &e2](const Vector3d& v) {
                    return Eigen::Vector2d((v - a).dot(e1), (v - a).dot(e2));
                };
                const Eigen::Vector2d q2 = to2d(q);
                const Eigen::Vector2d corner[4] = {
                    to2d(a), to2d(b), to2d(c), to2d(d)};
                const double scale = (corner[2] - corner[0]).norm();
                Eigen::Vector2d rs(0.5, 0.5);
                bool bilinear_ok = false;
                for (int it = 0; it < 16; ++it) {
                    const double r = rs(0);
                    const double s = rs(1);
                    const Eigen::Vector2d f =
                        (1.0 - r) * (1.0 - s) * corner[0] +
                        r * (1.0 - s) * corner[1] +
                        r * s * corner[2] +
                        (1.0 - r) * s * corner[3] - q2;
                    if (f.norm() <= 1.0e-12 * scale) {
                        bilinear_ok = true;
                        break;
                    }
                    Eigen::Matrix2d J;
                    J.col(0) = -(1.0 - s) * corner[0] + (1.0 - s) * corner[1]
                               + s * corner[2] - s * corner[3];
                    J.col(1) = -(1.0 - r) * corner[0] - r * corner[1]
                               + r * corner[2] + (1.0 - r) * corner[3];
                    rs -= J.inverse() * f;
                }
                if (bilinear_ok) {
                    const double r = std::min(1.0, std::max(0.0, rs(0)));
                    const double s = std::min(1.0, std::max(0.0, rs(1)));
                    const double w[4] = {
                        (1.0 - r) * (1.0 - s), r * (1.0 - s),
                        r * s, (1.0 - r) * s};
                    result.min_weight = std::min(
                        std::min(w[0], w[1]), std::min(w[2], w[3]));
                }
            }
        }
    }
    return result;
}
