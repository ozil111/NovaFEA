// system/contact/ContactPreprocessor.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <array>
#include <unordered_map>
#include <utility>
#include <vector>
#include <entt/entt.hpp>
#include <Eigen/Dense>

#include "contact/TieMortar.h"

struct DataContext;
struct DofMap;

/**
 * @brief Materialized runtime contact data (derived data, stored in registry.ctx())
 * @details Built once by ContactPreprocessor from the Contact definition entities
 *          (Component::ContactGeneral) and TopologyData. All geometry here is
 *          derivable from the authoritative model; no solver state is stored.
 */
struct ContactSurfaceData {
    /**
     * @brief One exterior face of a contact surface
     * @details nodes keep the element-local face node ordering returned by
     *          TopologySystems::get_faces_from_element. The outward normal is
     *          oriented geometrically at runtime (face centroid vs element
     *          centroid), so no fixed orientation convention is assumed here.
     */
    struct Face {
        std::array<entt::entity, 4> nodes{};
        int nnodes = 0;
        entt::entity parent_element = entt::null;
        int owner_surface = -1;   // index into ContactSurfaceData::surfaces
        int body = -1;            // contiguous body id (TopologyData::element_to_body)
    };

    /** One contact surface: the exterior faces of a single referenced eleset. */
    struct Surface {
        entt::entity eleset = entt::null;
        std::vector<entt::entity> nodes;  // deduped nodes of this surface's faces
    };

    std::vector<Surface> surfaces;
    std::vector<Face> faces;              // all exterior faces, deduped across surfaces

    /** Deduped union of all surface nodes (the slave candidate pool). */
    std::vector<entt::entity> nodes;

    /** Slave node -> surfaces containing it (for exclusion-pair filtering). */
    std::unordered_map<entt::entity, std::vector<int>> node_surfaces;

    /** Slave node -> contiguous body id (same-body pairs are excluded unless self_contact). */
    std::unordered_map<entt::entity, int> node_body;

    /** Normalized excluded surface-index pairs ({min,max} over surface indices). */
    std::vector<std::pair<int, int>> excluded_pairs;

    double stiffness_scale = 1.0;
    bool self_contact = false;

    /**
     * Friction parameters (implicit NLGEOM path; explicit path ignores them).
     * Coulomb penalty friction: tangential stiffness k_t = shear_stiffness_scale
     * times the normal pair penalty k; coefficient 0 = frictionless (default).
     */
    double friction_coefficient = 0.0;
    double shear_stiffness_scale = 1.0;

    /** Normal behavior: ALM (multiplier estimate + outer augmentation loop)
     *  instead of the plain penalty default (implicit path only). */
    bool augmented_lagrange = false;

    /** Bucket (uniform grid) cell edge length: max face extent over all faces. */
    double search_cell_size = 0.0;
};

/** Collection of all materialized contact definitions (registry.ctx() storage). */
struct ContactSurfaceCollection {
    std::vector<ContactSurfaceData> contacts;
};

/**
 * @brief Materialized runtime tie data (derived data, stored in registry.ctx())
 * @details Built once by ContactPreprocessor from the ContactTie definition
 *          entities. All geometry is frozen in the reference configuration:
 *          projection, face-node weights and the initial slave/master offset
 *          never change during the solve, so the tie constraint is smooth
 *          for Newton's method. No solver state is stored here.
 */
struct TiePairData {
    /**
     * @brief One tied slave node on its frozen master face
     * @details position-adjusted penalty constraint (Abaqus *TIE semantics):
     *   g(u) = (x_s + u_s) - sum_i w_i (x_m,i + u_m,i) - initial_offset = 0.
     *   penalty = stiffness_scale * E_ref * h_char with E_ref the slave-side
     *   material Young's modulus and h_char the master parent element
     *   characteristic length (parallelepiped volume^(1/3); exact for
     *   rectangular hex8: |det(x2-x1, x4-x1, x5-x1)|^(1/3), tet4:
     *   (|det(x2-x1, x3-x1, x4-x1)|/6)^(1/3)).
     */
    struct Pair {
        entt::entity slave_node = entt::null;
        std::array<entt::entity, 4> master_nodes{};
        std::array<double, 4> weights{};
        std::array<double, 3> initial_offset{};
        double penalty = 0.0;
    };

    int ctid = 0;                     ///< source ContactID (diagnostics)
    double position_tolerance = 0.0;  ///< resolved (effective) tolerance
    std::vector<Pair> pairs;
    std::vector<entt::entity> untied_nodes;  ///< candidates beyond tolerance
};

/** Collection of all materialized tie definitions (registry.ctx() storage). */
struct TiePairCollection {
    std::vector<TiePairData> ties;
};

/**
 * @brief Materialized dual mortar S2S tie data (Puso 2004, derived data,
 *        stored in registry.ctx())
 * @details Built once by ContactPreprocessor from the ContactTie entities
 *          with mortar_elimination = true. Constraint weights are fixed in
 *          the ORIGINAL reference configuration (flat interface, complete
 *          slave-side coverage — see TieMortar.h): each tied slave node
 *          satisfies u_A = sum W_AB u_B with variable-length master rows,
 *          applied by DOF elimination in the linear static path. When the
 *          tie has adjust = true, build_tie_mortar ALSO relocates the tied
 *          slave node coordinates (Eq. 26, alpha=1) — a side effect on the
 *          authoritative model geometry, so the call must precede every
 *          geometry-dependent computation (loads, stiffness assembly).
 *          No solver state is stored here.
 */
struct TieMortarData {
    /**
     * One tied slave node: u_A,c = sum_i w_i u_{m_i,c}
     *                      + sum_i offset_weights[i](c,d) u_{m_i,d}.
     * The offset term is the retained-gap normal-rotation coupling
     * (ADJUST=NO with an initial normal gap; see TieMortar.h).
     */
    struct Row {
        entt::entity slave_node = entt::null;
        std::vector<entt::entity> master_nodes;  // M(A)
        std::vector<double> weights;             // W_AB, parallel to masters
        std::vector<entt::entity> offset_master_nodes;  // coupling masters
        std::vector<Eigen::Matrix3d> offset_weights;     // [c][d] coefficients, parallel
    };

    int ctid = 0;                     ///< source ContactID (diagnostics)
    std::vector<Row> rows;
    std::vector<entt::entity> untied_nodes;      ///< no interface coverage
    /** Max |off-diagonal dual mass| / diag over rows: nonzero flags
     *  incomplete slave coverage (out of the current scope's assumptions). */
    double max_offdiag_mass_ratio = 0.0;
    /** Eq. 26 relocation was applied to the slave node coordinates. */
    bool adjust_applied = false;
    /** Max |X' - X| over relocated slave nodes (diagnostics). */
    double max_adjust_move = 0.0;
};

/** Collection of all materialized mortar tie definitions (ctx() storage). */
struct TieMortarCollection {
    std::vector<TieMortarData> ties;
};

/**
 * @brief Materialized runtime mortar segment-to-segment contact data
 * @details Built once by ContactPreprocessor from the ContactMortar definition
 *          entities (Puso & Laursen 2003). The slave side is the non-mortar
 *          surface (constraints + pressure interpolation), the master side the
 *          mortar surface. Slave face node orderings are oriented outward
 *          (away from the parent element centroid) so the nodally averaged
 *          normal v_A (Appendix A) consistently points out of the slave body.
 *          No solver state is stored here.
 */
struct MortarSurfaceData {
    int ctid = 0;

    /** Slave (non-mortar) side: outward-oriented exterior faces. */
    std::vector<ContactSurfaceData::Face> slave_faces;
    /** Deduped slave surface nodes. */
    std::vector<entt::entity> slave_nodes;

    /**
     * @brief One facet corner attached to a slave node (for the averaged normal)
     * @details face = index into slave_faces, index = node position within the
     *          face's cyclic node ordering. The two corner edge vectors at
     *          runtime are (x[prev] - x[A], x[next] - x[A]) with
     *          prev/next taken cyclically from the face ordering.
     */
    struct CornerRef {
        int face = -1;
        int index = -1;
    };

    /** Slave node -> attached facet corners (Appendix A averaged normal). */
    std::unordered_map<entt::entity, std::vector<CornerRef>> slave_node_corners;

    /** Master (mortar) side: exterior faces of the master eleset. */
    std::vector<ContactSurfaceData::Face> master_faces;

    double stiffness_scale = 1.0;
    bool augmented_lagrange = false;

    /** Slave-side reference Young's modulus (penalty modulus scaling). */
    double e_ref = 0.0;

    /** Max master face extent: bucket-grid cell size hint for the runtime
     *  segment-to-segment candidate screen. */
    double search_cell_size = 0.0;
};

/** Collection of all materialized mortar contact definitions (registry.ctx()). */
struct MortarSurfaceCollection {
    std::vector<MortarSurfaceData> contacts;
};

class ContactPreprocessor {
public:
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
     *          (0 = solver default: 0.25 x max master face extent). Candidates
     *          beyond tolerance are reported via one warning per node
     *          ("untied slave node") and collected in TiePairData::untied_nodes.
     *          ContactTie entities with mortar_elimination = true are skipped
     *          here (handled by build_tie_mortar).
     * @param registry EnTT registry with the parsed model
     * @return true on success; false when a tie definition yields no usable
     *         master faces or no slave-side material, so the caller can abort
     *         the solve with a clear diagnostic.
     */
    static bool build_tie_pairs(entt::registry& registry);

    /**
     * @brief Materialize the mortar-method ContactTie entities into
     *        TieMortarData (dual mortar S2S weights, Puso 2004)
     * @details For each ContactTie with mortar_elimination = true: extract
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
     *          Jacobian positive (hex center, Gauss points and corners, or
     *          tet Jacobian). Invalid moves return false before writing
     *          coordinates for that tie; alpha<1/shift is not implemented.
     *          ContactTie entities with mortar_elimination = false are
     *          skipped here (handled by build_tie_pairs).
     * @param registry EnTT registry with the parsed model
     * @return true on success; false when a tie definition yields no usable
     *         faces (caller aborts with a diagnostic).
     */
    static bool build_tie_mortar(entt::registry& registry);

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
