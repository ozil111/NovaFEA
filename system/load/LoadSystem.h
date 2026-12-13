// LoadSystem.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <entt/entt.hpp>
#include <Eigen/SparseCore>
#include <string>
#include <vector>

struct SurfacePressureBinding {
    struct Face {
        entt::entity element;
        int face_id;
    };

    entt::entity load;
    std::vector<Face> faces;
};

/**
 * @brief One nodal load resolved to its target node during preparation
 * @details Pure binding: no time dependence and no geometry. The value is
 *          scaled by the amplitude curve (when present) at application time.
 */
struct NodalLoadBinding {
    entt::entity node;
    entt::entity load;
    unsigned char dof_mask;
    double value;
    entt::entity curve;  ///< entt::null when the load has no amplitude
};

/**
 * @class LoadSystem
 * @brief System for applying nodal loads to nodes
 * @details Applies loads from AppliedLoadRef to ExternalForce component
 */
class LoadSystem {
public:
    /**
     * @brief Reset all external forces to zero
     * @param registry EnTT registry
     */
    static void reset_external_forces(entt::registry& registry);

    /**
     * @brief Apply nodal loads to nodes
     * @param registry EnTT registry
     * @param t Current time (for curve evaluation)
     * @details Consumes the nodal-load bindings of the prepared discrete
     *          problem; an unprepared registry is rejected (AGENTS.md P6).
     *          Standalone resolution is available through bind_nodal_loads().
     */
    static void apply_nodal_loads(entt::registry& registry, double t);

    /// Resolve nodal-load targets without evaluating curves or forces.
    static std::vector<NodalLoadBinding> bind_nodal_loads(
        const entt::registry& registry);

    /// Resolve pressure targets without evaluating geometry or forces.
    static std::vector<SurfacePressureBinding> bind_surface_pressures(
        const entt::registry& registry, std::vector<std::string>& errors);

    /**
     * @brief Apply surface pressure loads (Abaqus *DSLOAD) as consistent nodal forces
     * @param registry EnTT registry
     * @param t Current time (for curve evaluation)
     * @param u_global Optional global displacement vector (size = DofMap
     *                 num_total_dofs, ordered x,y,z per node). When null the
     *                 traction is integrated on the REFERENCE configuration
     *                 (dead load, linear-static semantics); when given, the
     *                 face geometry is deformed by u before integration
     *                 (follower load, matching Abaqus *DSLOAD under NLGEOM).
     * @param ramp_endtime Optional step end time. When > 0 and the load has no
     *                 amplitude curve, the pressure is RAMP-scaled by
     *                 t / ramp_endtime (Abaqus default amplitude for step
     *                 loads). When 0 (default) the load keeps its current
     *                 constant-with-time behavior (explicit dynamics callers).
     * @param force_derivative Optional append-only sink for dF_ext/du triplets
     *                 with global DOF indices and positive external-force sign.
     *                 Entries are emitted only for a deformed configuration.
     * @details For each SurfacePressureLoad, integrates the pressure traction
     *          over every (element, face) pair with 2x2 Gauss quadrature on
     *          the hex8 face shape functions and accumulates the consistent
     *          nodal forces into ExternalForce (positive pressure acts INTO
     *          the surface, i.e. along the inward normal, matching Abaqus P).
     *          Hex20 faces use quadratic quadrature. A prepared analysis
     *          supplies the resolved targets.
     */
    static void apply_surface_pressures(entt::registry& registry, double t,
                                        const double* u_global = nullptr,
                                        double ramp_endtime = 0.0,
                                        std::vector<Eigen::Triplet<double>>* force_derivative = nullptr);
};
