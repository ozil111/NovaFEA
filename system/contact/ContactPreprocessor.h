// system/contact/ContactPreprocessor.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <functional>
#include <vector>
#include <entt/entt.hpp>

#include "contact/TieMortar.h"

// Shared materialized contact data types live in data_center; the
// preprocessor only fills them into ctx().
#include "ContactSurfaceData.h"
#include "TiePairData.h"
#include "TieMortarData.h"
#include "TieNodeData.h"
#include "MortarSurfaceData.h"

struct DataContext;
struct DofMap;
namespace element::geometry_check {
struct GeometrySpec;
}

class ContactPreprocessor {
public:
    /// Resolve the geometry declaration selected for an element. Prepare passes
    /// the SolvePlan's formulation binding; direct callers may omit it and get
    /// the same Definition::geometry selection through FormulationRegistry.
    using GeometryBindingResolver =
        std::function<const element::geometry_check::GeometrySpec*(entt::entity)>;
    /**
     * @brief Materialize all Contact definition entities into ContactSurfaceData
     * @details Requires (and lazily builds) TopologyData and the contiguous-body
     *          identification. For each Contact entity:
     *           - exterior faces of the referenced elesets are extracted
     *             (face shared by exactly one element within the topology),
     *           - faces are deduped across surfaces of the same contact,
     *           - exclusion pairs are translated to surface-index pairs,
     *           - same-body pairing data (node_body) is prepared.
     * @param registry EnTT registry with the parsed model
     * @return true on success; false when a contact definition yields no usable
     *         faces (empty eleset, no solid elements, no exterior faces) so the
     *         caller can abort the solve with a clear diagnostic.
     */
    static bool build_contact_surfaces(entt::registry& registry);

    /**
     * @brief Materialize all ContactTie definition entities into TiePairData
     * @details Slave candidates are the nodes of slave-eleset exterior faces
     *          whose outward normal points toward the master surface (faces on
     *          the far side are not interface candidates). Each candidate is
     *          projected onto the master surface in the reference
     *          configuration; it is tied when the closest master face with an
     *          in-polygon plane projection lies within position_tolerance
     *          (0 = solver default: 5% of the longest master facet extent for
     *          node-to-surface, 10% for surface-to-surface). Candidates
     *          beyond tolerance are reported via one warning per node
     *          ("untied slave node") and collected in TiePairData::untied_nodes.
     *          ContactTie entities with method = Elimination are skipped
     *          here (handled by build_tie_mortar / build_tie_node_to_surface).
     * @param registry EnTT registry with the parsed model
     * @return true on success; false when a tie definition yields no usable
     *         master faces or no slave-side material, so the caller can abort
     *         the solve with a clear diagnostic.
     */
    static bool build_tie_pairs(entt::registry& registry);

    /**
     * @brief Materialize the mortar-method ContactTie entities into
     *        TieMortarData (dual mortar S2S weights, Puso 2004)
     * @details For each ContactTie with type = SurfaceToSurface and
     *          method = Elimination: extract
     *          the exterior faces of the slave/master elesets, keep slave
     *          faces whose outward normal points toward the opposite body
     *          on both sides (unless explicit element/face selections exist),
     *          and assemble the tie weights with tiemortar::assemble_tie_
     *          weights (plane projection + clipping + Gauss-Radau segment
     *          pairs + per-facet dual basis). Slave nodes whose support has
     *          no coverage are collected in untied_nodes (one warning per
     *          node); a significant off-diagonal mass ratio warns about
     *          incomplete coverage (outside the flat/complete-coverage scope
     *          and not exactly eliminable).
     *          When the tie has adjust = true, tied slave node coordinates
     *          are relocated with the SAME weights (Puso 2004 Eq. 26,
     *          alpha=1): a side effect on the model geometry (Component::
     *          Position), so this must run before any geometry-dependent
     *          computation. Untied nodes are never moved.
     *          Candidate coordinates must keep every incident solid's
     *          Jacobian positive according to the geometry declaration selected
     *          by `geometry_binding` (or the element's formulation Definition
     *          when omitted). Invalid moves return false before writing
     *          coordinates for that tie; alpha<1/shift is not implemented.
     *          ContactTie entities with method = Penalty are skipped
     *          here (handled by build_tie_pairs); node-to-surface ties are
     *          handled by build_tie_node_to_surface.
     * @param registry EnTT registry with the parsed model
     * @param geometry_binding geometry declaration selected by prepare (empty:
     *        resolve from the element's formulation Definition)
     * @return true on success; false when a tie definition yields no usable
     *         faces (caller aborts with a diagnostic).
     */
    static bool build_tie_mortar(
        entt::registry& registry,
        const GeometryBindingResolver& geometry_binding = {});

    /**
     * @brief Expand the materialized mortar tie rows into scalar
     *        tiemortar::TieRow constraint rows in the caller's dof numbering
     * @details Requires TieMortarCollection in registry.ctx() (build_tie_
     *          mortar). For each row and each component c:
     *            u_A,c = sum W_AB u_B,c + sum offset(c,d) u_B,d
     *          with the same-component W weights and the retained-gap
     *          coupling coefficients merged per master dof (sorted, no
     *          duplicates). Nodes outside the dof map are skipped; rows with
     *          no usable master dof are dropped. Returns an empty vector
     *          when no mortar tie was materialized.
     * @param registry EnTT registry with TieMortarCollection in ctx()
     * @param dof_map node-entity -> global dof mapping
     */
    static std::vector<tiemortar::TieRow> build_tie_mortar_scalar_rows(
        const entt::registry& registry, const DofMap& dof_map);

    /**
     * @brief Materialize the node-to-surface ContactTie entities into
     *        TieNodeData (projection shape-function weights)
     * @details For each ContactTie with type = NodeToSurface and
     *          method = Elimination: the secondary nodes are the explicit
     *          node-based surface (slave_nodes) or, when that is empty, the
     *          nodes of the secondary eleset's interface faces; the main
     *          facets are the master eleset's exterior faces (or the exact
     *          master_faces selection). Every secondary node is tied to the
     *          main facet closest to it with that facet's shape functions at
     *          the closest point (tiemortar::assemble_node_tie_weights),
     *          including the normal-rotation coupling for a retained initial
     *          normal offset; nodes beyond the position tolerance are
     *          collected in untied_nodes (one warning per node). When the tie
     *          has adjust = true, tied secondary node coordinates are
     *          relocated to the weighted main position (reference-geometry
     *          change), so the call must precede every geometry-dependent
     *          computation. Candidate coordinates must keep every incident
     *          solid's Jacobian positive according to the geometry declaration
     *          selected by `geometry_binding` (or the element's formulation
     *          Definition when omitted), using the same checks as prepare and
     *          solver trials. Invalid moves return false before writing
     *          coordinates for that tie. ContactTie entities of the other
     *          type/method are skipped here.
     * @param registry EnTT registry with the parsed model
     * @param geometry_binding geometry declaration selected by prepare (empty:
     *        resolve from the element's formulation Definition)
     * @return true on success; false when a tie definition yields no usable
     *         main faces or no secondary node (caller aborts with a diagnostic).
     */
    static bool build_tie_node_to_surface(
        entt::registry& registry,
        const GeometryBindingResolver& geometry_binding = {});

    /**
     * @brief Expand the materialized node-to-surface tie rows into scalar
     *        tiemortar::TieRow constraint rows in the caller's dof numbering
     * @details Requires TieNodeCollection in registry.ctx() (build_tie_node_
     *          to_surface). For each row and each component c:
     *            u_s,c = sum_i w_i u_{m_i,c}
     *                  + sum_j offset(c,d) u_{m_j,d}
     *          with the scalar projection weights and the retained-gap
     *          normal-rotation coupling coefficients merged per master dof
     *          (sorted, no duplicates). Nodes outside the dof map are skipped;
     *          rows with no usable main dof are dropped. Returns an empty
     *          vector when no node-to-surface tie was materialized.
     * @param registry EnTT registry with TieNodeCollection in ctx()
     * @param dof_map node-entity -> global dof mapping
     */
    static std::vector<tiemortar::TieRow> build_tie_node_scalar_rows(
        const entt::registry& registry, const DofMap& dof_map);

    /**
     * @brief Materialize all ContactMortar definition entities into
     *        MortarSurfaceData
     * @details Extracts the exterior faces of the non-mortar (slave) and
     *          mortar (master) EleSets, orients the slave face node orderings
     *          outward (face centroid vs parent element centroid) so the
     *          nodally averaged normals of Appendix A consistently point out
     *          of the slave body, builds the per-slave-node facet-corner
     *          adjacency for v_A, and resolves the slave-side reference
     *          modulus for the penalty scaling.
     * @param registry EnTT registry with the parsed model
     * @return true on success; false when a mortar definition yields no usable
     *         faces or no slave-side material (caller aborts with diagnostic).
     */
    static bool build_mortar_surfaces(entt::registry& registry);
};
