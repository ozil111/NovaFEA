// system/contact/tie/TieDetail.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
//
// Internal helpers of the dual mortar tie kernel: bounding boxes, facet
// projection, T6 sample constants and the shared numeric tolerances.
// Not part of the public tie surface — only the .cpp files in this directory
// include it; the public entry points stay in contact/TieMortar.h.

#pragma once

#include <limits>

#include "contact/TieMortar.h"

namespace tiemortar {
namespace detail {

constexpr double kMassEps = 1e-12;    // singular mass-matrix guard
constexpr double kWeightEps = 1e-12;  // relative drop tolerance for W entries

// Axis-aligned bounding box of a facet.
struct BBox {
    mortar::Vec3 lo = mortar::Vec3::Constant(std::numeric_limits<double>::infinity());
    mortar::Vec3 hi = mortar::Vec3::Constant(-std::numeric_limits<double>::infinity());
};

BBox facet_bbox(const Facet& f);

BBox tie_facet_bbox(const TieFacet& f);

// Linear-facet view of a tie facet (only valid for nnodes <= 4).
Facet to_linear_facet(const TieFacet& f);

// True when two AABBs overlap (touching counts as overlapping so that
// edge-adjacent facets still enter the exact clipping screen).
bool bbox_overlap(const BBox& a, const BBox& b);

bool parallelogram(const Facet& f);

// Exact (2x2 Gauss) surface area of a planar bilinear quad facet.
double quad_area(const Facet& f);

// Surface Jacobian |x_xi x x_eta| of a planar quad at parent coordinates
// (constant for parallelograms, varies for general quads).
double quad_point_jacobian(const Facet& f, const mortar::Vec2& xi);

// Evaluate the master's own interpolation at a sample projected onto the
// slave plane; see TieProjection.cpp for the interpolation rules.
bool projected_master_shape(const Facet& m, const mortar::Vec3& x,
                            const mortar::Vec3& origin,
                            const mortar::Vec3& normal, double N[4],
                            mortar::Vec3 grad[4] = nullptr);

// Tie-facet version of projected_master_shape (linear facets delegate to the
// verified routine; T6/Q8 invert their own map by Newton iterations).
bool projected_master_shape_quad(const TieFacet& m, const mortar::Vec3& x,
                                 const mortar::Vec3& origin,
                                 const mortar::Vec3& normal, double N[8],
                                 mortar::Vec3 grad[8] = nullptr,
                                 mortar::Vec2* xi_out = nullptr);

// Retained-gap coupling of a quadratic master uses the linear gradient of its
// corner nodes (S55 for Q8, S56 for T6).
bool facet_corner_gap_gradient(const TieFacet& m, const mortar::Vec2& xi,
                               const mortar::Vec3& origin,
                               const mortar::Vec3& normal,
                               mortar::Vec3 grad[8]);

// Order in which the intersection reads the six master nodes: corners
// (2,1,0) and midsides (12,01,20).
constexpr int kT6SolvePerm[6] = {1, 2, 0, 4, 5, 3};
// Order in which the sample point and its tangents accumulate the slave nodes.
constexpr int kT6SamplePerm[6] = {2, 1, 0, 4, 3, 5};
// T6 n=9 lattice: point (i,j) sits at (a + i h, a + j h).
constexpr double kT6RuleA = 0.03973296322692681;
constexpr double kT6RuleH = (1.0 - 3.0 * kT6RuleA) / 8.0;

double tie_distance(const mortar::Vec3& a, const mortar::Vec3& b);

// Normalization used by the S56 chain (fma -> correctly rounded, matching the
// reference's explicit fma call).
mortar::Vec3 tie_normalize_fma(const mortar::Vec3& v);

// Single-seed line/T6 intersection (t6_single_seed.py) plus the signed
// projection distance of the sample used for the candidate comparison.
bool t6_projection_distance(const TieFacet& m, const mortar::Vec3& q,
                            const mortar::Vec3& normal, double& distance);

}  // namespace detail
}  // namespace tiemortar
