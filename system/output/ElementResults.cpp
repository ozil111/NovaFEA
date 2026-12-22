// system/output/ElementResults.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#include "output/ElementResults.h"

#include "TopologyData.h"
#include "components/element_state_components.h"
#include "components/material_components.h"
#include "components/mesh_components.h"
#include "element/FormulationRegistry.h"
#include "element/c3d6/C3D6StiffnessMatrix.h"
#include "element/c3d8/C3D8StiffnessMatrix.h"
#include "element/c3d8i/C3D8IStiffnessMatrix.h"
#include "element/c3d8r/C3D8RStiffnessMatrix.h"
#include "element/hex20/Hex20StiffnessMatrix.h"
#include "element/tet10/Tet10StiffnessMatrix.h"
#include "element/tet4/Tet4StiffnessMatrix.h"
#include "prepare/PrepareAnalysis.h"
#include "state/StateManager.h"

#include <memory>

namespace output {

namespace {

constexpr int kTet4 = 304;
constexpr int kWedge6 = 306;
constexpr int kHex8 = 308;
constexpr int kTet10 = 310;
constexpr int kHex20 = 320;

/// 逐积分点场写入结果；单元值取各积分点的算术均值（与写文件方原有口径一致）。
template <typename MatrixType>
void assign_ip_field(ElementResult& result, const MatrixType& stress, const MatrixType& strain) {
    const int n_ip = static_cast<int>(stress.rows());
    result.n_ip = n_ip;
    result.stress_ip.resize(static_cast<std::size_t>(n_ip) * 6);
    result.strain_ip.resize(static_cast<std::size_t>(n_ip) * 6);
    for (int ip = 0; ip < n_ip; ++ip) {
        for (int c = 0; c < 6; ++c) {
            const std::size_t index = static_cast<std::size_t>(ip) * 6 + static_cast<std::size_t>(c);
            result.stress_ip[index] = stress(ip, c);
            result.strain_ip[index] = strain(ip, c);
        }
    }
    result.stress = stress.colwise().mean().transpose();
    result.strain = strain.colwise().mean().transpose();
}

/// 单值场（已接受历史中的单点状态）写入结果。
void assign_single(ElementResult& result, const double* stress, const double* strain) {
    result.n_ip = 1;
    result.stress_ip.assign(stress, stress + 6);
    result.strain_ip.assign(strain, strain + 6);
    for (int c = 0; c < 6; ++c) {
        result.stress[c] = stress[c];
        result.strain[c] = strain[c];
    }
}

/// 恢复内核已直接写入 result.stress / result.strain 时，补齐逐积分点第 0 行。
void finalize_single(ElementResult& result) {
    result.n_ip = 1;
    result.stress_ip.assign(result.stress.data(), result.stress.data() + 6);
    result.strain_ip.assign(result.strain.data(), result.strain.data() + 6);
}

}  // namespace

bool ElementCoverage::accepts(int type_id) const {
    switch (type_id) {
        case kTet4:   return tet4;
        case kWedge6: return wedge6;
        case kHex8:   return hex8;
        case kTet10:  return tet10;
        case kHex20:  return hex20;
        default:      return false;
    }
}

ElementResult read_element_result(const entt::registry& registry, entt::entity element,
                                  const ElementCoverage& coverage) {
    ElementResult result;
    if (!registry.valid(element) || !registry.all_of<Component::ElementType>(element))
        return result;

    result.type_id = registry.get<Component::ElementType>(element).type_id;
    result.uid = registry.all_of<Component::ElementUid>(element)
        ? registry.get<Component::ElementUid>(element).value
        : -1;
    if (!coverage.accepts(result.type_id))
        return result;

    // 单元必须属于已准备的离散问题 (AGENTS.md P6): 材料、公式身份与积分规则都
    // 取自绑定; 未绑定的单元不得由模型组件重新推导。
    const prepare::SolvePlan* plan = prepare::plan(registry);
    const prepare::ElementBinding* binding =
        plan != nullptr ? plan->binding(element) : nullptr;
    if (binding == nullptr) {
        result.unbound = true;
        return result;
    }

    // ---- 1. 已接受历史优先（docs/state.md；对应 UEL SVARS 提交值）----
    // 单元历史按稳定单元标识读取，不由当前位移重建。
    const state::StateManager* manager = state::StateManager::find(registry);
    const state::AcceptedState* accepted = manager == nullptr ? nullptr : &manager->accepted();
    if (accepted != nullptr) {
        if (result.type_id == kHex8) {
            // C3D8I 大变形：逐积分点历史，LE 已含不相容模式贡献，按存储值读取。
            if (const Component::C3D8ILGState* incomp = accepted->incompatible_history(result.uid)) {
                Eigen::Matrix<double, 8, 6> stress;
                Eigen::Matrix<double, 8, 6> strain;
                for (int ip = 0; ip < 8; ++ip) {
                    for (int c = 0; c < 6; ++c) {
                        stress(ip, c) = incomp->stress[ip][c];
                        strain(ip, c) = incomp->le_strain[ip][c];
                    }
                }
                assign_ip_field(result, stress, strain);
                result.evol = incomp->evol;
                result.strain_measure = StrainMeasure::LogStrain;
                result.valid = true;
                return result;
            }
            // C3D8 全积分大变形：逐积分点历史状态。
            if (const Component::C3D8FullLGState* full = accepted->full_history(result.uid)) {
                Eigen::Matrix<double, 8, 6> stress;
                Eigen::Matrix<double, 8, 6> strain;
                for (int ip = 0; ip < 8; ++ip) {
                    for (int c = 0; c < 6; ++c) {
                        stress(ip, c) = full->stress[ip][c];
                        strain(ip, c) = full->le_strain[ip][c];
                    }
                }
                assign_ip_field(result, stress, strain);
                result.evol = full->evol;
                result.strain_measure = StrainMeasure::LogStrain;
                result.valid = true;
                return result;
            }
        }
        if (result.type_id == kTet10) {
            // C3D10 大变形：4 个高斯点的 Cauchy 应力与对数应变是历史量
            // (Hughes-Winget 旋转后的 Cauchy 应力)，不能由 B*u 重建，
            // 直接读已接受单元状态。
            if (const Component::C3D10LGState* tet10 = accepted->tet10_history(result.uid)) {
                Eigen::Matrix<double, 4, 6> stress;
                Eigen::Matrix<double, 4, 6> strain;
                for (int ip = 0; ip < 4; ++ip) {
                    for (int c = 0; c < 6; ++c) {
                        stress(ip, c) = tet10->stress[ip][c];
                        strain(ip, c) = tet10->le_strain[ip][c];
                    }
                }
                assign_ip_field(result, stress, strain);
                result.evol = tet10->evol;
                result.strain_measure = StrainMeasure::LogStrain;
                result.valid = true;
                return result;
            }
        }
        if (result.type_id == kHex20) {
            // C3D20 大变形：27 个高斯点的 Cauchy 应力与对数应变是历史量
            // (Hughes-Winget 旋转后的 Cauchy 应力)，不能由 B*u 重建，
            // 直接读已接受单元状态。
            if (const Component::C3D20LGState* hex20 = accepted->hex20_history(result.uid)) {
                Eigen::Matrix<double, 27, 6> stress;
                Eigen::Matrix<double, 27, 6> strain;
                for (int ip = 0; ip < 27; ++ip) {
                    for (int c = 0; c < 6; ++c) {
                        stress(ip, c) = hex20->stress[ip][c];
                        strain(ip, c) = hex20->le_strain[ip][c];
                    }
                }
                assign_ip_field(result, stress, strain);
                result.evol = hex20->evol;
                result.strain_measure = StrainMeasure::LogStrain;
                result.valid = true;
                return result;
            }
        }
        if (result.type_id == kHex8 || result.type_id == kTet4) {
            // C3D8R / Tet4 大变形：应力是历史量（Hughes-Winget 旋转后的 Cauchy
            // 应力），不能由 B*u 重建，直接读已接受单元状态。
            if (const Component::C3D8LGState* reduced = accepted->reduced_history(result.uid)) {
                assign_single(result, reduced->stress, reduced->le_strain);
                result.evol = reduced->evol;
                result.strain_measure = StrainMeasure::LogStrain;
                result.valid = true;
                return result;
            }
        }
    }

    // ---- 2. 小应变恢复：复用各单元已有的恢复内核 ----
    // 材料与公式身份取自已准备的离散问题 (P6)。
    const entt::entity material_entity = binding->material.material;
    if (material_entity == entt::null ||
        !registry.all_of<Component::LinearElasticMatrix>(material_entity))
        return result;
    const auto& material = registry.get<Component::LinearElasticMatrix>(material_entity);
    if (!material.is_initialized)
        return result;

    Eigen::Map<const Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> D(material.D);

    const int integration_points = binding->integration_points;
    if (result.type_id == kHex8 && integration_points > 1) {
        // C3D8I 与 C3D8 共享 308 / 8 点拓扑，但公式不同：按公式身份分派，
        // 避免把 C3D8I 静默算成 C3D8 全积分。
        const bool incompatible_modes =
            binding->stiffness_kernel == formulation::StiffnessKernel::C3D8I;
        Eigen::Matrix<double, 8, 6> stress;
        Eigen::Matrix<double, 8, 6> strain;
        double evol = 0.0;
        const bool ok = incompatible_modes
            ? compute_c3d8i_stress_strain_ip(registry, element, D, stress, strain, evol)
            : compute_c3d8_stress_strain_ip(registry, element, D, stress, strain, evol);
        if (ok) {
            assign_ip_field(result, stress, strain);
            result.evol = evol;
            result.valid = true;
        }
    } else if (result.type_id == kHex8) {
        result.valid = compute_c3d8r_stress_strain(registry, element, D,
                                                   result.stress, result.strain, &result.evol);
        if (result.valid)
            finalize_single(result);
    } else if (result.type_id == kTet10) {
        Eigen::Matrix<double, 4, 6> stress;
        Eigen::Matrix<double, 4, 6> strain;
        double evol = 0.0;
        if (compute_tet10_stress_strain_ip(registry, element, D, stress, strain, evol)) {
            assign_ip_field(result, stress, strain);
            result.evol = evol;
            result.valid = true;
        }
    } else if (result.type_id == kHex20) {
        Eigen::Matrix<double, 27, 6> stress;
        Eigen::Matrix<double, 27, 6> strain;
        double evol = 0.0;
        if (compute_hex20_stress_strain_ip(registry, element, D, stress, strain, evol)) {
            assign_ip_field(result, stress, strain);
            result.evol = evol;
            result.valid = true;
        }
    } else if (result.type_id == kWedge6) {
        // C3D6（楔形）：三角形重心 × 轴向两点 Gauss，2 个积分点 + EVOL。
        Eigen::Matrix<double, 2, 6> stress;
        Eigen::Matrix<double, 2, 6> strain;
        double evol = 0.0;
        if (compute_c3d6_stress_strain_ip(registry, element, D, stress, strain, evol)) {
            assign_ip_field(result, stress, strain);
            result.evol = evol;
            result.valid = true;
        }
    } else if (result.type_id == kTet4) {
        result.valid = compute_tet4_stress_strain(registry, element, D,
                                                  result.stress, result.strain, &result.evol);
        if (result.valid)
            finalize_single(result);
    }

    return result;
}

ElementResultCache::ElementResultCache(const entt::registry& registry, ElementCoverage coverage)
    : registry_(registry), coverage_(coverage) {}

const ElementResult& ElementResultCache::get(entt::entity element) {
    auto it = results_.find(element);
    if (it == results_.end()) {
        it = results_.emplace(element, read_element_result(registry_, element, coverage_)).first;
        if (it->second.unbound) ++unbound_count_;
    }
    return it->second;
}

}  // namespace output
