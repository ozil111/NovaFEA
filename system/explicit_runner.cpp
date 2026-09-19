// explicit_runner.cpp
// Explicit dynamics solver driver
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */

#include <spdlog/spdlog.h>
#include "DataContext.h"
#include "components/mesh_components.h"
#include "components/analysis_component.h"
#include "components/material_components.h"
#include "dof/DofNumberingSystem.h"
#include "mass/MassSystem.h"
#include "force/InternalForceSystem.h"
#include "load/LoadSystem.h"
#include "explicit/ExplicitSolver.h"
#include "material/dmatMain.h"
#include "mesh/TopologySystems.h"
#include "output/VtkExporter.h"
#include <filesystem>
#include <iomanip>
#include <sstream>

/**
 * @brief Run explicit dynamics solver
 * @param data_context The data context containing the mesh and analysis configuration
 */
void run_explicit_solver(DataContext& data_context) {
    spdlog::info("Starting explicit dynamics solver...");
    
    // 1. Initialize material D matrices
    {
        auto material_view = data_context.registry.view<Component::MaterialModel>();
        size_t material_count = 0;
        for (auto material_entity : material_view) {
            spdlog::info("  Material entity {}: computing D matrix...",
                         static_cast<std::uint64_t>(material_entity));
            dmat_main(data_context.registry, material_entity);
            material_count++;
        }
        spdlog::info("Computed D matrices for {} material(s).", material_count);
    }
    
    // 2. Build DOF map (needed for boundary conditions)
    spdlog::info("Building DOF map...");
    DofNumberingSystem::build_dof_map(data_context.registry);

    // Mass/internal force systems need TopologyData for the (element -> material)
    // mapping. Build it lazily like the implicit solver does before assembly.
    if (!data_context.registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        spdlog::info("TopologyData not found. Building topology before explicit solve...");
        TopologySystems::extract_topology(data_context.registry);
    }

    // 3. Compute lumped mass matrix
    spdlog::info("Computing lumped mass matrix...");
    MassSystem::compute_lumped_mass(data_context.registry);
    
    // 4. Initialize initial positions (for displacement calculation)
    spdlog::info("Initializing initial positions...");
    auto node_view = data_context.registry.view<Component::Position>();
    for (auto node_entity : node_view) {
        const auto& pos = data_context.registry.get<Component::Position>(node_entity);
        if (!data_context.registry.all_of<Component::InitialPosition>(node_entity)) {
            data_context.registry.emplace<Component::InitialPosition>(
                node_entity, pos.x, pos.y, pos.z
            );
        }
    }
    
    // 5. Initialize velocity, acceleration, displacement and external force to
    //    zero. ExplicitSolver::integrate() requires these components to exist
    //    on every node; creating them here (once) keeps the hot loop free of
    //    component emplacement.
    spdlog::info("Initializing velocity and acceleration...");
    for (auto node_entity : node_view) {
        if (!data_context.registry.all_of<Component::Velocity>(node_entity)) {
            data_context.registry.emplace<Component::Velocity>(node_entity, 0.0, 0.0, 0.0);
        }
        if (!data_context.registry.all_of<Component::Acceleration>(node_entity)) {
            data_context.registry.emplace<Component::Acceleration>(node_entity, 0.0, 0.0, 0.0);
        }
        if (!data_context.registry.all_of<Component::Displacement>(node_entity)) {
            data_context.registry.emplace<Component::Displacement>(node_entity, 0.0, 0.0, 0.0);
        }
        if (!data_context.registry.all_of<Component::ExternalForce>(node_entity)) {
            data_context.registry.emplace<Component::ExternalForce>(node_entity, 0.0, 0.0, 0.0);
        }
    }
    
    // 6. Time step loop (dt, total_time from analysis entity when present)
    double t = 0.0;
    double dt = 1e-6;
    double total_time = 1e-3;
    if (data_context.analysis_entity != entt::null && data_context.registry.valid(data_context.analysis_entity)) {
        if (data_context.registry.all_of<Component::FixedTimeStep>(data_context.analysis_entity)) {
            dt = data_context.registry.get<Component::FixedTimeStep>(data_context.analysis_entity).value;
        }
        if (data_context.registry.all_of<Component::EndTime>(data_context.analysis_entity)) {
            total_time = data_context.registry.get<Component::EndTime>(data_context.analysis_entity).value;
        }
    }
    spdlog::info("Starting time integration. dt = {:.2e}, total_time = {:.2e}", dt, total_time);

    const bool has_cli_output = !data_context.cli_output_path.empty();
    const bool do_output = (!has_cli_output &&
                            data_context.output_entity != entt::null &&
                            data_context.registry.valid(data_context.output_entity));
    double output_interval = (total_time > 0.0 ? total_time / 10.0 : 1.0);
    if (do_output && data_context.registry.all_of<Component::OutputIntervalTime>(data_context.output_entity)) {
        output_interval = data_context.registry.get<Component::OutputIntervalTime>(data_context.output_entity).interval_time;
    }
    int output_index = 0;
    double next_output_time = 0.0;
    if (do_output) {
        std::filesystem::create_directories("result");
        std::ostringstream oss;
        oss << "result/res_" << std::setfill('0') << std::setw(4) << 0 << ".vtk";
        VtkExporter::save(oss.str(), data_context, data_context.output_entity);
        output_index = 0;
        next_output_time = output_interval;
    }
    
    int step_count = 0;
    while (t < total_time) {
        // Reset and compute internal forces (based on current coordinates)
        InternalForceSystem::reset_internal_forces(data_context.registry);
        InternalForceSystem::compute_internal_forces(data_context.registry);
        
        // Reset and apply external loads
        LoadSystem::reset_external_forces(data_context.registry);
        LoadSystem::apply_nodal_loads(data_context.registry, t);
        
        // Time integration
        ExplicitSolver::integrate(data_context.registry, dt);
        
        t += dt;
        step_count++;
        
        if (do_output && t >= next_output_time) {
            output_index++;
            std::filesystem::create_directories("result");
            std::ostringstream oss;
            oss << "result/res_" << std::setfill('0') << std::setw(4) << output_index << ".vtk";
            VtkExporter::save(oss.str(), data_context, data_context.output_entity);
            next_output_time += output_interval;
        }
        
        // Output progress every 100 steps
        if (step_count % 100 == 0) {
            spdlog::info("Time: {:.6e} s, Step: {}", t, step_count);
        }
    }
    
    spdlog::info("Explicit solver completed. Final time: {:.6e} s, Total steps: {}", t, step_count);
}
