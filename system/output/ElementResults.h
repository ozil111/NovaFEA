// system/output/ElementResults.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <cstddef>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>
#include <entt/entt.hpp>

/**
 * @brief 单元结果读取与恢复的唯一入口（CSV / legacy VTK / VTU 共用）
 * @details 设计原则 P2/P4：结果输出的物理语义只在这里实现一次——读已接受历史
 *          还是做小应变恢复、用哪个公式核、积分点序列、应变度量、EVOL——各写
 *          文件方只负责格式、顺序和字段命名。
 *
 *          - 历史量优先读 `state::StateManager::accepted()`（docs/state.md），
 *            不从 registry 的临时组件读取。
 *          - 小应变路径复用各单元已有的恢复内核；Hex8 拓扑按公式身份区分
 *            C3D8R / C3D8 / C3D8I，不按积分点数猜测。
 *          - 本层只读，不写任何状态，不跨越增量提交边界。
 */
namespace output {

/// 应变度量：写文件方据此决定使用 E 还是 LE 字段名。
enum class StrainMeasure {
    SmallStrain,  ///< 小应变恢复得到的工程应变 (E)
    LogStrain,    ///< 已接受历史中的空间对数应变 (LE)
};

/// 单元拓扑覆盖范围：某个写文件方当前承诺输出哪些拓扑的单元场。
struct ElementCoverage {
    bool tet4 = true;    ///< 304
    bool wedge6 = true;  ///< 306 (C3D6)
    bool hex8 = true;    ///< 308 (C3D8R / C3D8 / C3D8I)
    bool tet10 = true;   ///< 310
    bool hex20 = true;   ///< 320

    bool accepts(int type_id) const;
};

/**
 * @brief 单个单元的结果
 * @details 分量一律使用内核的内部 Voigt 顺序 XX,YY,ZZ,XY,YZ,XZ（剪应变为工程
 *          剪应变），写文件方各自映射到自己的分量名与分量顺序。
 */
struct ElementResult {
    int uid = -1;      ///< 稳定单元标识 (Component::ElementUid)，缺失时为 -1
    int type_id = 0;   ///< 拓扑 id (Component::ElementType)
    bool valid = false;  ///< false 表示没有可用结果，写文件方按缺失值处理
    /// true 表示该单元不属于已准备的离散问题 (没有计划或计划未绑定它)。
    /// 写文件方必须把这种情况报告为导出失败, 而不是输出看似有效的结果。
    bool unbound = false;
    StrainMeasure strain_measure = StrainMeasure::SmallStrain;
    int n_ip = 1;      ///< 真实积分点个数
    double evol = 0.0; ///< 单元体积（Abaqus EVOL 口径）

    /// 单元值：n_ip == 1 时为唯一结果，n_ip > 1 时为各积分点的算术均值。
    Eigen::Vector<double, 6> stress = Eigen::Vector<double, 6>::Zero();
    Eigen::Vector<double, 6> strain = Eigen::Vector<double, 6>::Zero();

    /// 逐积分点结果，行优先（ip * 6 + 分量），共 n_ip * 6 项；
    /// 积分点顺序与恢复内核一致。n_ip == 1 时第 0 行即单元值。
    std::vector<double> stress_ip;
    std::vector<double> strain_ip;

    double ip_stress(int ip, int c) const {
        return stress_ip[static_cast<std::size_t>(ip) * 6 + static_cast<std::size_t>(c)];
    }
    double ip_strain(int ip, int c) const {
        return strain_ip[static_cast<std::size_t>(ip) * 6 + static_cast<std::size_t>(c)];
    }
};

/**
 * @brief 读取单个单元的结果
 * @param registry  模型与离散问题的 registry（只读）
 * @param element   单元实体
 * @param coverage  调用方支持的拓扑范围；范围外的单元返回无效结果
 * @details 需要已准备的离散问题：材料、公式身份与积分规则都取自
 *          prepare::SolvePlan 的单元绑定。计划缺失或未绑定该单元时返回
 *          unbound=true 的无效结果 (AGENTS.md P6)，不得由模型组件重新推导。
 */
ElementResult read_element_result(const entt::registry& registry, entt::entity element,
                                  const ElementCoverage& coverage = ElementCoverage{});

/**
 * @brief 一次求解状态下的单元结果缓存
 * @details 终态同时输出 CSV 与 VTK/VTU 时共用一个缓存，单元结果只提取一次。
 *          缓存只对构造时的已接受状态有效；过程帧各自按输出时点新建。
 */
class ElementResultCache {
public:
    explicit ElementResultCache(const entt::registry& registry,
                                ElementCoverage coverage = ElementCoverage{});

    ElementResultCache(const ElementResultCache&) = delete;
    ElementResultCache& operator=(const ElementResultCache&) = delete;

    /// 读取（并缓存）单元结果；返回的引用在缓存存活期间保持有效。
    const ElementResult& get(entt::entity element);

    /// 已请求但未绑定到离散问题的单元个数；> 0 时写文件方必须失败。
    std::size_t unbound_count() const { return unbound_count_; }

private:
    const entt::registry& registry_;
    ElementCoverage coverage_;
    std::unordered_map<entt::entity, ElementResult> results_;
    std::size_t unbound_count_ = 0;
};

}  // namespace output
