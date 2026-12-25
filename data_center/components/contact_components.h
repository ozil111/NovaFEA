// data_center/components/contact_components.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <utility>
#include <string>
#include <vector>
#include <entt/entt.hpp>

/**
 * @namespace Component
 * @brief ECS components - Contact section
 * @details Contact follows the same Plan B pattern as loads/boundaries:
 *   - A Contact entity is a pure DEFINITION (ContactID + ContactGeneral) that
 *     references EleSet entities for its contact surfaces.
 *   - No components are attached to nodes/elements: contact geometry is
 *     derivable data, materialized at preprocessing time into
 *     ContactSurfaceData (see data_center/ContactSurfaceData.h).
 */
namespace Component {

    /**
     * @brief Attached to Contact entity, stores its user-defined ID (ctid)
     * @details Named ctid (not cid) to avoid clashing with the Curve ID.
     */
    struct ContactID {
        int value;
    };

    /**
     * @brief Attached to Contact entity, stores the general contact definition
     * @details Corresponds to the "contact" object in JSON (type "general").
     *  - surface_elesets: EleSet entities whose exterior faces form the
     *    contact surfaces (auto-extracted via TopologyData).
     *  - self_contact: reserved. Phase 1 parses the flag but the solver
     *    reports "not supported" (same-body pairs are always excluded).
     *  - exclusions: EleSet entity pairs whose mutual contacts are skipped.
     *  - stiffness_scale: user scale factor on the mass-based penalty
     *    stiffness k = stiffness_scale * m_slave / dt^2.
     *  - friction_coefficient: Coulomb friction coefficient mu (implicit
     *    path only; 0 = frictionless, the default).
     *  - shear_stiffness_scale: tangential penalty stiffness factor, applied
     *    on the same stiffness-based definition as the normal penalty
     *    (implicit path: k_t = shear_stiffness_scale * k_n).
     *  - augmented_lagrange: implicit normal behavior "augmented_lagrange"
     *    (multiplier estimate per pair, outer augmentation loop) instead of
     *    the plain penalty default.
     */
    struct ContactGeneral {
        std::vector<entt::entity> surface_elesets;
        bool self_contact = false;
        std::vector<std::pair<entt::entity, entt::entity>> exclusions;
        double stiffness_scale = 1.0;
        double friction_coefficient = 0.0;
        double shear_stiffness_scale = 1.0;
        bool augmented_lagrange = false;
    };

    /**
     * @brief Tie constraint type: which side provides the constraint rows
     * @details Kept separate from TieMethod on purpose: the type says which
     *  discrete constraint is built (surface-to-surface dual mortar weights
     *  or node-to-surface projection weights), the method says how it is
     *  imposed (penalty or exact DOF elimination).
     */
    enum class TieType { SurfaceToSurface, NodeToSurface };

    /**
     * @brief How a tie constraint is imposed on the discrete problem
     */
    enum class TieMethod { Penalty, Elimination };

    /**
     * @brief Attached to Contact entity, stores the tie (bonded) definition
     * @details Corresponds to the "contact" object in JSON (type "tie").
     *  - slave_eleset / master_eleset: explicitly named slave and master
     *    surfaces (JSON "slave" / "master", referencing EleSet entities).
     *    slave_eleset may be null for a node-based secondary surface, which
     *    then names its nodes in slave_nodes.
     *  - position_tolerance: max distance from a slave node to the master
     *    surface for the node to be tied; 0 means the solver default
     *    (a fraction of the master element characteristic length).
     *  - stiffness_scale: user scale factor on the implicit penalty
     *    stiffness k = stiffness_scale * E_ref * h_char (stiffness-based;
     *    the explicit path keeps its mass-based definition).
     *  - type: constraint type (JSON "tie_type", Abaqus *TIE TYPE).
     *    SurfaceToSurface (default) uses dual mortar S2S weights (Puso 2004);
     *    NodeToSurface ties each secondary node to the master facet closest
     *    to it with that facet's shape functions.
     *  - method: constraint application (JSON "method"). Penalty (default,
     *    "penalty"): legacy position-adjusted penalty N2S on element-based
     *    surfaces. Elimination ("elimination", legacy alias "mortar"):
     *    exact DOF elimination of the secondary degrees of freedom, reused
     *    by both tie types.
     *  - adjust: Abaqus *TIE ADJUST. true (the Abaqus default): before any
     *    geometry-dependent computation, tied slave nodes are relocated to
     *    the weighted master position X'_A = sum_B W_AB X_B (reference-
     *    geometry change, not a solved displacement). Consumed by the
     *    elimination paths only; the penalty N2S path keeps its position-
     *    adjusted constraint with initial_offset.
     *  - slave_faces / master_faces: optional exact (element, Abaqus face id)
     *    selections; when present these override exterior-face inference.
     *  - slave_nodes: explicit secondary node list of a node-based surface
     *    (Abaqus *SURFACE, TYPE=NODE; JSON "slave_nodes"). Only meaningful
     *    for NodeToSurface ties.
     */
    struct ContactTie {
        entt::entity slave_eleset = entt::null;
        entt::entity master_eleset = entt::null;
        double position_tolerance = 0.0;
        double stiffness_scale = 1.0;
        TieType type = TieType::SurfaceToSurface;
        TieMethod method = TieMethod::Penalty;
        std::string tie_integration = "overlap";
        bool adjust = true;
        // Optional exact surfaces: (element entity, Abaqus S1..S6 face id).
        // Empty means infer the interface from the eleset's exterior faces.
        std::vector<std::pair<entt::entity, int>> slave_faces;
        std::vector<std::pair<entt::entity, int>> master_faces;
        // Node-based secondary surface (Abaqus *SURFACE, TYPE=NODE).
        std::vector<entt::entity> slave_nodes;
    };

    /**
     * @brief Attached to Contact entity, mortar segment-to-segment definition
     * @details Corresponds to the "contact" object in JSON (type "mortar"),
     *          implementing Puso & Laursen (2003) mortar segment-to-segment
     *          contact. The method is biased single-pass: the slave side is
     *          the non-mortar (constraint / pressure interpolation) surface,
     *          the master side is the mortar (integration partner) surface.
     *  - slave_eleset / master_eleset: non-mortar / mortar surface EleSets
     *    (JSON "slave" / "master", referencing EleSet entities).
     *  - stiffness_scale: user scale factor on the mortar penalty modulus
     *    kappa (implicit path only).
     *  - augmented_lagrange: ALM normal behavior (per-node multiplier with an
     *    outer augmentation loop) instead of the plain penalty default.
     *  - Friction is not part of the mortar formulation (paper future work).
     */
    struct ContactMortar {
        entt::entity slave_eleset = entt::null;
        entt::entity master_eleset = entt::null;
        double stiffness_scale = 1.0;
        bool augmented_lagrange = false;
    };

    /**
     * @brief Node contact force contribution (explicit dynamics)
     * @details Attached to node entities alongside ExternalForce/InternalForce.
     * Computed by ContactSystem each step from the current configuration and
     * summed into the net force by ExplicitSolver::integrate.
     */
    struct ContactForce {
        double fx, fy, fz;
    };

} // namespace Component
