// TopologySystems.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include "TopologyData.h"
#include <entt/entt.hpp>
#include "components/mesh_components.h"

// -------------------------------------------------------------------
// **逻辑系统 (Systems)**
// 这个类是无状态的，所有函数都是静态的�?
// 它操作EnTT registry，从中读取基础组件数据�?
// 生成派生的TopologyData，并存储在registry的上下文中�?
// -------------------------------------------------------------------
class TopologySystems {
public:
    /**
     * @brief [System 1] 从registry中的基础组件提取拓扑关系�?
     * @details 遍历所有单元实体，识别出唯一的面，并构建单元与面之间的双向查找表�?
     * 生成的TopologyData将存储在registry.ctx()中�?
     * @param registry EnTT registry，包含所有节点和单元实体
     */
    static void extract_topology(entt::registry& registry);

    /**
     * @brief [System 2] 基于拓扑关系查找所有连续的网格体�?
     * @details 使用洪水填充算法，通过共享内部面来遍历和分组单元�?
     * 从registry.ctx()中获取TopologyData，并更新其连通性信息�?
     * @param registry EnTT registry，其上下文中必须包含TopologyData
     */
    static void find_continuous_bodies(entt::registry& registry);

public:
    /**
     * @brief 辅助函数：根据单元的节点和类型，提取其所有的面（或边）
     * @param element_nodes 组成单元的节点列表（使用外部ID，顺序为单元连接顺序）
     * @param element_type 单元的类型ID，用于决定如何提取面
     * @return 一个包含多个面的列表，每个面由其节点ID列表定义（保持单元局部面节点序，
     *         未排序；供接触预处理等需要有序面节点的系统使用）
     */
    static std::vector<FaceKey> get_faces_from_element(
        const std::vector<NodeID>& element_nodes,
        int element_type
    );

    /**
     * @brief 辅助函数：按与 get_faces_from_element 相同的局部面序返回完整面节点
     * @details 二阶实体（C3D10/C3D20）返回含边中点的面：C3D20 每面 8 节点
     *          （Q8），C3D10 每面 6 节点（T6），节点序为 Abaqus 面定义
     *          （4/3 个角点在前，随后是按当前角点序的边中点）。其余单元类型
     *          与 get_faces_from_element 相同（仅角点）。
     *          该函数只服务于需要完整面插值的系统（如双 mortar Tie），
     *          拓扑连通性仍使用角点面键。
     * @return 每个面的节点 ID 列表（保持单元局部面节点序）；类型或节点数
     *         不匹配时返回空列表
     */
    static std::vector<FaceKey> get_face_nodes_quadratic(
        const std::vector<NodeID>& element_nodes,
        int element_type
    );
};