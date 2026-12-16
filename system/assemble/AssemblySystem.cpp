// AssemblySystem.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "AssemblySystem.h"
#include "../element/FormulationRegistry.h"
#include "../prepare/PrepareAnalysis.h"
#include "../element/c3d8r/C3D8RStiffnessMatrix.h"
#include "../element/c3d8/C3D8StiffnessMatrix.h"
#include "../element/c3d8i/C3D8IStiffnessMatrix.h"
#include "../element/tet4/Tet4StiffnessMatrix.h"
#include "../element/tet10/Tet10StiffnessMatrix.h"
#include "../element/hex20/Hex20StiffnessMatrix.h"
#include "../element/c3d6/C3D6StiffnessMatrix.h"
#include "../../data_center/DofMap.h"
#include "../../data_center/TopologyData.h"
#include "../../data_center/components/mesh_components.h"
#include "../../data_center/components/material_components.h"
#include "../../data_center/components/property_components.h"
#include <spdlog/spdlog.h>
#include <cmath>
#include <cstring>
#include <stdexcept>

// The element formulation is resolved once during analysis preparation and
// stored in the SolvePlan; assembly only consumes that binding. Without a
// prepared plan there is no discrete problem to assemble (docs/design.md P6).
namespace {
formulation::StiffnessKernel resolve_stiffness_kernel(const entt::registry& registry,
                                                      entt::entity element_entity,
                                                      std::string* error_msg) {
    const prepare::SolvePlan* plan = prepare::plan(registry);
    if (plan == nullptr) {
        if (error_msg) {
            *error_msg = "no prepared solve plan; the discrete problem must be "
                         "prepared before assembly";
        }
        return formulation::StiffnessKernel::None;
    }
    const prepare::ElementBinding* binding = plan->binding(element_entity);
    if (binding == nullptr) {
        if (error_msg) *error_msg = "element is not bound in the prepared solve plan";
        return formulation::StiffnessKernel::None;
    }
    return binding->stiffness_kernel;
}
} // namespace

// -------------------------------------------------------------------
// **Dispatcher: dispatch stiffness computation by element type**
// Returns false on failure. When error_msg is provided the failure
// reason is written there instead of being logged per element, so
// that batch assembly can aggregate errors into a single log line.
// Unknown element types throw std::runtime_error instead of returning
// false: skipping them silently would leave zero-stiffness rows in the
// global matrix (singular system / meaningless results).
// -------------------------------------------------------------------
bool AssemblySystem::compute_element_stiffness_dispatcher(
    entt::registry& registry,
    entt::entity element_entity,
    double* Ke_raw,
    int& element_dofs,
    std::string* error_msg
) {
    auto fail = [error_msg](const std::string& msg) {
        if (error_msg) {
            *error_msg = msg;
        } else {
            spdlog::error(msg);
        }
        return false;
    };

    if (!registry.all_of<Component::ElementType>(element_entity)) {
        return fail("Element entity missing ElementType component");
    }

    // The kernel comes from the prepared discrete problem; without a plan there
    // is nothing to dispatch (docs/design.md P6).
    if (prepare::plan(registry) == nullptr) {
        return fail("no prepared solve plan; the discrete problem must be prepared "
                    "before assembly");
    }

    int type_id = registry.get<Component::ElementType>(element_entity).type_id;

    if (!registry.all_of<Component::ElementUid>(element_entity)) {
        return fail("Element entity missing ElementUid component");
    }
    if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
        return fail("TopologyData not found. Run topology extraction to build element-material bindings.");
    }
    auto& topology = *registry.ctx().get<std::unique_ptr<TopologyData>>();
    int eid = registry.get<Component::ElementUid>(element_entity).value;
    if (eid < 0 || static_cast<size_t>(eid) >= topology.element_uid_to_material_map.size()) {
        return fail("Element ID " + std::to_string(eid) + " out of range for element_uid_to_material_map");
    }
    entt::entity mat_entity = topology.element_uid_to_material_map[static_cast<size_t>(eid)];
    if (mat_entity == entt::null) {
        return fail("No material bound to element ID " + std::to_string(eid));
    }

    if (!registry.all_of<Component::LinearElasticMatrix>(mat_entity)) {
        return fail("Material entity missing LinearElasticMatrix component. "
                    "Please call LinearElasticMatrixSystem::compute_linear_elastic_matrix() first.");
    }

    const auto& material_matrix = registry.get<Component::LinearElasticMatrix>(mat_entity);
    if (!material_matrix.is_initialized) {
        return fail("Material D matrix not initialized. "
                    "Please call LinearElasticMatrixSystem::compute_linear_elastic_matrix() first.");
    }

    Eigen::Map<Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> D(const_cast<double*>(material_matrix.D));

    // Kernel selection comes from the prepared formulation identity, never from
    // the integration-point count.
    std::string kernel_error;
    const formulation::StiffnessKernel kernel =
        resolve_stiffness_kernel(registry, element_entity, &kernel_error);

    switch (kernel) {
        case formulation::StiffnessKernel::C3D8R: {
            try {
                // Call the raw-buffer C3D8R kernel directly: everything stays
                // on the stack, no heap allocation and no element-wise copy.
                compute_c3d8r_stiffness_matrix(registry, element_entity, D, Ke_raw);
                element_dofs = 24;
                return true;
            } catch (const std::exception& e) {
                return fail(std::string("Error computing C3D8R stiffness matrix: ") + e.what());
            }
        }

        case formulation::StiffnessKernel::C3D8: {
            // C3D8 full integration (2×2×2 Gauss). Invalid geometry
            // (degenerate / negative Jacobian) must abort the analysis
            // with an error naming the element (t09): let the exception
            // propagate — main() converts it to exit code 1.
            compute_c3d8_stiffness_matrix(registry, element_entity, D, Ke_raw);
            element_dofs = 24;
            return true;
        }

        case formulation::StiffnessKernel::C3D8I: {
            // C3D8I incompatible modes: 13 internal dofs condensed per element,
            // so the assembled contribution is still 24x24. Invalid geometry
            // aborts the analysis (same convention as C3D8).
            compute_c3d8i_stiffness_matrix(registry, element_entity, D, Ke_raw);
            element_dofs = 24;
            return true;
        }

        case formulation::StiffnessKernel::Tet4: {
            const auto& conn = registry.get<Component::Connectivity>(element_entity);
            if (conn.nodes.size() != 4) {
                return fail("Tet4 stiffness: Connectivity is not 4 nodes");
            }

            double coords[12];
            for (int a = 0; a < 4; ++a) {
                const entt::entity n = conn.nodes[static_cast<size_t>(a)];
                if (!registry.all_of<Component::Position>(n)) {
                    return fail("Tet4 stiffness: node missing Position");
                }
                const auto& p = registry.get<Component::Position>(n);
                coords[3 * a] = p.x;
                coords[3 * a + 1] = p.y;
                coords[3 * a + 2] = p.z;
            }

            const double volume = compute_tet4_stiffness(coords, D.data(), Ke_raw);
            if (!(volume > 0.0) || !std::isfinite(volume)) {
                return fail("Tet4 stiffness: invalid volume for element ID " + std::to_string(eid));
            }
            element_dofs = 12;
            return true;
        }

        case formulation::StiffnessKernel::Tet10: {
            // 几何非法（退化 / 负 Jacobian）时核内抛异常并中止分析
            //（与 C3D8 的 t09 约定一致）。
            compute_tet10_stiffness_matrix(registry, element_entity, D, Ke_raw);
            element_dofs = 30;
            return true;
        }

        case formulation::StiffnessKernel::Hex20: {
            // 几何非法（退化 / 负 Jacobian）时核内抛异常并中止分析。
            compute_hex20_stiffness_matrix(registry, element_entity, D, Ke_raw);
            element_dofs = 60;
            return true;
        }

        case formulation::StiffnessKernel::C3D6: {
            // 6 节点楔形（penta）：三角形重心 × 轴向 t=±1/√3 两点积分。
            // 几何非法（退化 / 负 Jacobian）时核内抛异常并中止分析
            //（与 C3D8 的 t09 约定一致）。
            compute_c3d6_stiffness_matrix(registry, element_entity, D, Ke_raw);
            element_dofs = 18;
            return true;
        }

        case formulation::StiffnessKernel::None:
        default:
            // No stiffness contribution would leave zero-stiffness rows in the
            // global matrix (singular or meaningless solution). Abort instead
            // of skipping: main() converts the exception to exit code 1.
            throw std::runtime_error(
                "Element ID " + std::to_string(eid) + " (topology " +
                std::to_string(type_id) + ") has no linear stiffness kernel" +
                (kernel_error.empty() ? std::string() : ": " + kernel_error) +
                ". Analysis aborted.");
    }
}

// -------------------------------------------------------------------
// **Assembly Loop: unified stiffness assembly**
// -------------------------------------------------------------------
void AssemblySystem::assemble_stiffness(
    entt::registry& registry,
    SparseMatrix& K_global
) {
    spdlog::info("AssemblySystem: Starting stiffness matrix assembly...");

    if (prepare::plan(registry) == nullptr) {
        throw std::runtime_error(
            "AssemblySystem: no prepared solve plan; the discrete problem must be "
            "prepared before assembly.");
    }

    // 1. Get the ready-made DofMap from the Context (DofNumberingSystem must run first)
    if (!registry.ctx().contains<DofMap>()) {
        spdlog::error("DofMap not found in Context! Please run DofNumberingSystem::build_dof_map() first.");
        K_global.resize(0, 0);
        return;
    }

    const auto& dof_map = registry.ctx().get<DofMap>();

    if (dof_map.num_total_dofs == 0) {
        spdlog::warn("AssemblySystem: DofMap has zero total DOFs");
        K_global.resize(0, 0);
        return;
    }

    spdlog::info("AssemblySystem: Using DofMap with {} total DOFs", dof_map.num_total_dofs);

    // 2. Prepare the triplet list (for efficient sparse matrix construction)
    // Estimate: for C3D8R each node is shared by ~8 elements on average,
    // 3 DOFs per node -> roughly 3 * 27 = 81 non-zeros per row.
    // Reserve 60 per DOF to stay below the theoretical upper bound.
    std::vector<Triplet> triplets;
    triplets.reserve(dof_map.num_total_dofs * 60);

    // 3. Stack-allocated element stiffness buffer (row-major): no heap
    //    allocation per element on any code path.
    double Ke_raw[MAX_ELEMENT_DOFS * MAX_ELEMENT_DOFS];
    int element_dofs = 0;


    auto view = registry.view<Component::Connectivity, Component::ElementType>();

    size_t element_count = 0;
    size_t skipped_count = 0;
    std::string first_error;

    for (auto entity : view) {
        element_count++;

        std::string error_msg;
        if (!compute_element_stiffness_dispatcher(registry, entity, Ke_raw, element_dofs, &error_msg)) {
            skipped_count++;
            if (first_error.empty()) {
                first_error = error_msg;
            }
            continue;
        }

        const auto& conn = view.get<Component::Connectivity>(entity);
        constexpr int num_dofs_per_node = 3;

        int bases[MAX_ELEMENT_DOFS / num_dofs_per_node];
        bool mapped = true;
        for (int n = 0; n < element_dofs / num_dofs_per_node; ++n) {
            bases[n] = dof_map.get_dof_index(conn.nodes[n], 0);
            if (bases[n] < 0) mapped = false;
        }
        if (!mapped) {
            ++skipped_count;
            if (first_error.empty()) first_error = "element node missing from current DOF map";
            continue;
        }
        for (int i = 0; i < element_dofs; ++i) {
            int local_node_i = i / num_dofs_per_node;
            int local_dof_i = i % num_dofs_per_node;

            int global_row = bases[local_node_i] + local_dof_i;

            const double* Ke_row = Ke_raw + i * element_dofs;

            for (int j = 0; j < element_dofs; ++j) {
                double value = Ke_row[j];
                if (std::abs(value) > 1.0e-15) {
                    int local_node_j = j / num_dofs_per_node;
                    int local_dof_j = j % num_dofs_per_node;

                    int global_col = bases[local_node_j] + local_dof_j;

                    triplets.emplace_back(global_row, global_col, value);
                }
            }
        }
    }

    // 4. Aggregate report: a single summary line instead of one error log
    //    per failed element (a million skipped elements would otherwise
    //    produce a million error messages).
    if (skipped_count > 0) {
        spdlog::warn("AssemblySystem: skipped {} of {} elements during assembly. First failure: {}",
                     skipped_count, element_count, first_error);
    }
    spdlog::info("AssemblySystem: Processed {} elements, skipped {}", element_count, skipped_count);
    spdlog::info("AssemblySystem: Collected {} triplets", triplets.size());

    // 5. Build the global sparse matrix
    K_global.resize(dof_map.num_total_dofs, dof_map.num_total_dofs);
    K_global.setFromTriplets(triplets.begin(), triplets.end());
    K_global.makeCompressed();  // compressed storage for later solve performance

    spdlog::info("AssemblySystem: Global stiffness matrix assembled: {}x{} with {} non-zeros",
                K_global.rows(), K_global.cols(), K_global.nonZeros());
}
