// data_center/components/load_components.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <string>
#include <utility>
#include <vector>
#include <cctype>
#include <entt/entt.hpp>

namespace Component {

    // ===================================================================
    // DOF mask helpers
    // ===================================================================
    // The "dof" string ("x", "yz", "all", ...) is parsed ONCE at parse time
    // into a 3-bit mask so that the per-timestep solver loops only perform
    // bitwise tests instead of string comparisons.
    //   bit 0 = x, bit 1 = y, bit 2 = z
    constexpr unsigned char DOF_MASK_X = 1u << 0;
    constexpr unsigned char DOF_MASK_Y = 1u << 1;
    constexpr unsigned char DOF_MASK_Z = 1u << 2;
    constexpr unsigned char DOF_MASK_ALL = DOF_MASK_X | DOF_MASK_Y | DOF_MASK_Z;

    /**
     * @brief Convert a DOF specification string into a 3-bit translational mask
     * @details Accepts combinations such as "x", "xy", "xyz", "all" (in any
     *          case, any order). Rotational DOFs ("rx"/"ry"/"rz") and unknown
     *          characters contribute no translational bits.
     */
    inline unsigned char parse_dof_mask(const std::string& dof_str) {
        unsigned char mask = 0;
        for (char c : dof_str) {
            switch (std::tolower(static_cast<unsigned char>(c))) {
                case 'x': case '1': mask |= DOF_MASK_X; break;
                case 'y': case '2': mask |= DOF_MASK_Y; break;
                case 'z': case '3': mask |= DOF_MASK_Z; break;
                case 'a':           // "all"
                    mask |= DOF_MASK_ALL; break;
                default:            // rotational letters ('r'), separators, etc.
                    break;
            }
        }
        return mask;
    }

} // namespace Component

/**
 * @namespace Component
 * @brief ECS components - Load and Boundary (loads and boundary conditions) section
 * @details These components are divided into two categories:
 *   1. Definition components: Attached to Load/Boundary entities, store abstract definitions of loads/boundary conditions
 *   2. Application components: Attached to Node/Element entities, point to Load/Boundary entities applied to them
 */
namespace Component {

    // ===================================================================
    // ID components - for identifying different types of entities, avoid ID conflicts
    // ===================================================================

    /**
     * @brief [New] Attached to Load entity, stores its user-defined ID (lid)
     * @details Used to identify Load entity, avoiding ID conflicts with other types of entities
     */
    struct LoadID {
        int value;
    };

    /**
     * @brief [New] Attached to Boundary entity, stores its user-defined ID (bid)
     * @details Used to identify Boundary entity, avoiding ID conflicts with other types of entities
     */
    struct BoundaryID {
        int value;
    };

    // ===================================================================
    // Definition components - attached to Load/Boundary entities
    // ===================================================================

    /**
     * @brief [New] Attached to Load entity, stores definition of nodal loads
     * @details Corresponds to "load" object in JSON
     * A Load entity represents an abstract load definition, can be applied to multiple nodes
     * When curve_entity is not null, load value will be scaled by the curve over time
     */
    struct NodalLoad {
        int type_id;           // Load type ID
        std::string dof;       // Degrees of freedom: "all", "x", "y", "z", "xy", etc.
        unsigned char dof_mask = 0;  // 3-bit mask parsed from dof (see parse_dof_mask); set by parsers
        double value;          // Load value
        entt::entity curve_entity = entt::null;  // Optional time curve entity, entt::null means no scaling
    };

    /**
     * @brief [New] Attached to Load entity, stores definition of base/gravity acceleration (Base Acceleration)
     * @details Corresponds to Type="BaseAcceleration" (GRAV) in Simdroid JSON.
     *          Each direction can specify constant value and time curve separately (1 independent + 1 dependent variable function).
     *          If curve_entity is not null, acceleration in that direction scales with time according to the curve.
     *          coord_sys is optional local coordinate system name/ID (Skew_ID), empty means global coordinate system.
     */
    struct BaseAccelerationLoad {
        double ax = 0.0;
        double ay = 0.0;
        double az = 0.0;
        entt::entity x_curve_entity = entt::null;
        entt::entity y_curve_entity = entt::null;
        entt::entity z_curve_entity = entt::null;
        std::string coord_sys;
    };

    /**
     * @brief [New] Attached to Load entity, stores definition of element-face
     *        surface pressure (Abaqus *DSLOAD on an element-based *Surface)
     * @details Corresponds to Type="PressureLoad" (typeid 2) in JSON.
     *          The load keeps its raw face-level definition (element uid +
     *          Abaqus face id 1..6) so solvers can compute consistent nodal
     *          forces. v1 evaluates the traction on the REFERENCE
     *          configuration (dead load) with 2x2 Gauss integration on each
     *          face; follower-load support can reuse the same data.
     *          Positive value = pressure acting INTO the surface (Abaqus P).
     *          Only hex8 (8-node) connectivity is supported.
     */
    struct SurfacePressureLoad {
        int type_id = 2;        // Load type ID (2 = surface pressure)
        // (element_uid, face_id) pairs; face_id uses Abaqus S1..S6 numbering.
        std::vector<std::pair<int, int>> faces;
        double value = 0.0;     // Pressure magnitude (positive = into surface)
        entt::entity curve_entity = entt::null;  // Optional time curve entity
    };

    /**
     * @brief [New] Attached to Boundary entity, stores definition of single-point constraint (SPC)
     * @details Corresponds to "boundary" object in JSON
     * A Boundary entity represents an abstract boundary condition definition, can be applied to multiple nodes
     */
    struct BoundarySPC {
        int type_id;        // Boundary condition type ID
        std::string dof;    // Constrained degrees of freedom: "all", "x", "y", "z", "xy", etc.
        unsigned char dof_mask = 0;  // 3-bit mask parsed from dof (see parse_dof_mask); set by parsers
        double value;       // Constraint value (usually 0.0 means fixed)
        // Optional amplitude curve (*BOUNDARY, AMPLITUDE=...); null = ramp
        // with the analysis time fraction (implicit static default).
        entt::entity curve_entity = entt::null;
    };

    /**
     * @brief [New] Attached to Curve entity, stores curve ID
     * @details Used to identify Curve entity
     */
    struct CurveID {
        int value;
    };

    /**
     * @brief [New] Attached to Curve entity, stores curve definition
     * @details Corresponds to "curve" object in JSON
     * Supports different types of curves (e.g. linear), used to scale loads over time
     */
    struct Curve {
        std::string type;   // Curve type, e.g. "linear"
        std::vector<double> x;  // x-coordinate array (usually time)
        std::vector<double> y;  // y-coordinate array (usually scaling factor)
    };

    // ===================================================================
    // Application components - attached to Node/Element entities
    // ===================================================================

    /**
     * @brief [New] Attached to Node entity, contains references to all Load entities applied to this node
     * @details This is the core of Plan B: implement "many-to-one" relationship through references.
     * Using vector allows a single node to reference multiple load definitions (e.g. ForceX and ForceY coexist).
     * 
     * Usage example:
     * // In solver, iterate over all loaded nodes
     * auto view = registry.view<Component::AppliedLoadRef, Component::Position>();
     * for(auto [node_entity, load_ref, pos] : view.each()) {
     * for(const auto load_entity : load_ref.load_entities) {
     * // Get load definition
     * const auto& load = registry.get<Component::NodalLoad>(load_entity);
     * // Apply load to node
     * apply_force(node_entity, load.dof, load.value);
     * }
     * }
     */
    struct AppliedLoadRef {
        std::vector<entt::entity> load_entities;
    };

    /**
     * @brief [New] Attached to Node entity, contains references to all Boundary entities applied to this node
     * @details Similar to AppliedLoadRef, but for boundary conditions
     */
    struct AppliedBoundaryRef {
        std::vector<entt::entity> boundary_entities;
    };

    // Future extensions: can add other types of loads and boundary conditions
    // struct AppliedPressureRef { entt::entity pressure_entity; };
    // struct AppliedTemperatureRef { entt::entity temperature_entity; };

} // namespace Component

