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
#include "AnalysisOutcome.h"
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
#include "prepare/PrepareAnalysis.h"
#include "contact/ContactPreprocessor.h"
#include "contact/ContactSystem.h"
#include "components/contact_components.h"
#include "output/VtkExporter.h"
#include "output/CsvExporter.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <utility>
#include <vector>

/**
 * @brief Run explicit dynamics solver
 * @param data_context The data context containing the mesh and analysis configuration
 */
analysis::Outcome run_explicit_solver(DataContext& data_context) {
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
    
    // 2. Build DOF map (prepared; rebuilt only for direct callers without a plan)
    spdlog::info("Building DOF map...");
    if (!data_context.registry.ctx().contains<DofMap>()) {
        DofNumberingSystem::build_dof_map(data_context.registry);
    }

    // Mass/internal force systems need TopologyData for the (element -> material)
    // mapping. Build it lazily like the implicit solver does before assembly.
    if (!data_context.registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        spdlog::info("TopologyData not found. Building topology before explicit solve...");
        TopologySystems::extract_topology(data_context.registry);
    }

    // 3. Compute lumped mass matrix
    spdlog::info("Computing lumped mass matrix...");
    MassSystem::compute_lumped_mass(data_context.registry);

    // 3.5 Contact preprocessing: materialize contact surfaces when the model
    //     defines "contact" entities. Failure aborts the solve (empty surfaces,
    //     unknown elesets etc. are reported by the preprocessor).
    bool has_contact = data_context.registry.view<Component::ContactID>().size() > 0;
    if (has_contact) {
        const prepare::SolvePlan* plan = prepare::plan(data_context.registry);
        const bool materialized = plan != nullptr && plan->contact_materialized;
        if (!materialized) {
            spdlog::info("Preprocessing contact definitions...");
            if (!ContactPreprocessor::build_contact_surfaces(data_context.registry)) {
                spdlog::error("Explicit solver aborted: contact preprocessing failed.");
                return analysis::Outcome::failure(
                    "Explicit: contact preprocessing failed (empty surface, unknown "
                    "eleset or invalid contact definition).");
            }
        }
    }

    // 4. Velocity, acceleration, displacement and external force are
    //    initialized to zero. ExplicitSolver::integrate() requires these
    //    components to exist on every node; creating them here (once) keeps
    //    the hot loop free of component emplacement. Position is the reference
    //    configuration and is never written by the solver: the current
    //    configuration is Position + Displacement.
    spdlog::info("Initializing velocity and acceleration...");
    auto node_view = data_context.registry.view<Component::Position>();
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
        if (has_contact && !data_context.registry.all_of<Component::ContactForce>(node_entity)) {
            data_context.registry.emplace<Component::ContactForce>(node_entity, 0.0, 0.0, 0.0);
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
    const bool do_output = (data_context.output_entity != entt::null &&
                            data_context.registry.valid(data_context.output_entity));
    double output_interval = (total_time > 0.0 ? total_time / 10.0 : 1.0);
    if (do_output && data_context.registry.all_of<Component::OutputIntervalTime>(data_context.output_entity)) {
        output_interval = data_context.registry.get<Component::OutputIntervalTime>(data_context.output_entity).interval_time;
    }

    // Frame output locations. With a CLI output path (--output xxx.vtk), the
    // series is written next to it as XML .vtu frames (required by .pvd
    // collections) using the file stem as prefix, plus a .pvd collection so
    // ParaView can play the time series; without one, legacy .vtk frames go
    // to the result/ directory as before.
    std::filesystem::path frame_dir = "result";
    std::string frame_stem = "res";
    const char* frame_ext = has_cli_output ? ".vtu" : ".vtk";
    std::filesystem::path cli_output_path;
    if (has_cli_output) {
        cli_output_path = data_context.cli_output_path;
        frame_dir = cli_output_path.parent_path().empty()
                        ? std::filesystem::path(".")
                        : cli_output_path.parent_path();
        frame_stem = cli_output_path.stem().string();
    }
    auto frame_path = [&frame_dir, &frame_stem, &frame_ext](int index) -> std::filesystem::path {
        std::ostringstream oss;
        oss << frame_stem << '_' << std::setfill('0') << std::setw(4) << index << frame_ext;
        return frame_dir / oss.str();
    };
    auto save_frame = [has_cli_output, &data_context](const std::filesystem::path& path, entt::entity output_entity) {
        return has_cli_output
            ? VtkExporter::save_xml(path.string(), data_context, output_entity)
            : VtkExporter::save(path.string(), data_context, output_entity);
    };

    int output_index = 0;
    double next_output_time = 0.0;
    std::vector<std::pair<double, std::string>> frame_records;
    // 失败时已写出的帧保留 (便于排查), 但必须标明序列不完整: 调用方不得把它
    // 当成正式结果 (docs/design.md P5)。
    auto failure = [&frame_records](std::string reason) {
        if (!frame_records.empty()) {
            spdlog::error("Explicit: {} frame file(s) were already written; the "
                          "series is INCOMPLETE and is not a valid result.",
                          frame_records.size());
        }
        return analysis::Outcome::failure(std::move(reason));
    };
    if (do_output) {
        std::filesystem::create_directories(frame_dir);
        if (!save_frame(frame_path(0), data_context.output_entity)) {
            spdlog::error("Explicit: failed to write the initial frame '{}'.",
                          frame_path(0).string());
            return failure("Explicit: failed to write the initial result frame.");
        }
        output_index = 0;
        next_output_time = output_interval;
        frame_records.emplace_back(0.0, frame_path(0).filename().string());
    }
    
    int step_count = 0;
    ContactHistory contact_history;
    while (t < total_time) {
        // Reset and compute internal forces (based on current coordinates)
        InternalForceSystem::reset_internal_forces(data_context.registry);
        InternalForceSystem::compute_internal_forces(data_context.registry);

        // Reset and apply external loads
        LoadSystem::reset_external_forces(data_context.registry);
        LoadSystem::apply_nodal_loads(data_context.registry, t);
        LoadSystem::apply_surface_pressures(data_context.registry, t);

        // Contact forces (based on the current configuration)
        if (has_contact) {
            ContactSystem::reset_contact_forces(data_context.registry);
            ContactSystem::compute_contact_forces(data_context.registry, dt);
        }

        // Time integration
        ExplicitSolver::integrate(data_context.registry, dt);

        t += dt;
        step_count++;

        // Sample contact/system diagnostics once per step
        if (has_contact) {
            ContactHistoryRow row;
            row.time = t;
            if (auto* diag = data_context.registry.ctx().find<ContactDiagnostics>()) {
                row.active_pairs = diag->active_pairs;
                row.max_penetration = diag->max_penetration;
                row.surface_force = diag->surface_force;
            }
            auto momentum_view = data_context.registry.view<Component::Mass, Component::Velocity>();
            for (auto node_entity : momentum_view) {
                const double m = momentum_view.get<Component::Mass>(node_entity).value;
                const auto& v = momentum_view.get<Component::Velocity>(node_entity);
                row.px += m * v.vx;
                row.py += m * v.vy;
                row.pz += m * v.vz;
                row.ke += 0.5 * m * (v.vx * v.vx + v.vy * v.vy + v.vz * v.vz);
            }
            contact_history.rows.push_back(std::move(row));
        }
        
        if (do_output && t >= next_output_time) {
            output_index++;
            if (!save_frame(frame_path(output_index), data_context.output_entity)) {
                spdlog::error("Explicit: failed to write frame '{}'.",
                              frame_path(output_index).string());
                return failure("Explicit: failed to write a result frame.");
            }
            next_output_time += output_interval;
            frame_records.emplace_back(t, frame_path(output_index).filename().string());
        }
        
        // Output progress every 100 steps
        if (step_count % 100 == 0) {
            spdlog::info("Time: {:.6e} s, Step: {}", t, step_count);
        }
    }
    
    spdlog::info("Explicit solver completed. Final time: {:.6e} s, Total steps: {}", t, step_count);

    // PVD collection (with --output): lists the XML .vtu series frames. The
    // legacy .vtk final frame exported by the CLI layer is not part of the
    // collection (PVD only supports XML VTK datasets).
    if (has_cli_output && !frame_records.empty()) {
        std::filesystem::path pvd_path = cli_output_path;
        pvd_path.replace_extension(".pvd");
        std::ofstream pvd(pvd_path);
        if (pvd.is_open()) {
            pvd << "<?xml version=\"1.0\"?>\n";
            pvd << "<VTKFile type=\"Collection\" version=\"0.1\">\n";
            pvd << "  <Collection>\n";
            for (const auto& [frame_time, frame_name] : frame_records) {
                pvd << "    <DataSet timestep=\"" << frame_time
                    << "\" part=\"0\" file=\"" << frame_name << "\"/>\n";
            }
            pvd << "  </Collection>\n";
            pvd << "</VTKFile>\n";
            spdlog::info("Wrote VTK time series collection: {}", pvd_path.string());
        } else {
            spdlog::warn("Failed to write PVD collection: {}", pvd_path.string());
            return failure("Explicit: failed to write the PVD time series collection '" +
                           pvd_path.string() + "'.");
        }
    }

    // Contact diagnostics CSV (when requested via --output-csv)
    if (has_contact && !data_context.cli_output_csv_prefix.empty()) {
        const std::string path = data_context.cli_output_csv_prefix + "_contact.csv";
        if (!CsvExporter::write_contact_csv(path, contact_history.rows)) {
            return failure("Explicit: failed to write the contact diagnostics CSV '" +
                           path + "'.");
        }
    }

    return analysis::Outcome::success();
}
