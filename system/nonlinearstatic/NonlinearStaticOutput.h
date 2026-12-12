// NonlinearStaticOutput.h
// Nonlinear static (NLGEOM) frame output lifecycle
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */

#pragma once

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <entt/entt.hpp>

struct DataContext;
struct DofMap;

namespace nonlinearstatic {

/**
 * @brief 非线性静力求解的帧输出生命周期封装
 * @details 与显式求解器一致: CLI 输出时写 .vtu 序列 + .pvd 集合,
 *          否则写 result/ 下的 legacy .vtk 帧序列; 另含接触诊断 CSV。
 *
 *          构形语义: Position 是参考构形, 求解器不写它。本类只把位移写回
 *          Component::Displacement; 当前构形由导出器按 Position + Displacement
 *          派生, 因此帧输出不会污染后续增量的接触/载荷几何。
 */
class NonlinearStaticOutput {
public:
    NonlinearStaticOutput(DataContext& data_context,
                          entt::registry& registry,
                          const DofMap& dof_map,
                          int ndof,
                          double endtime);

    /** 初始帧 (do_output=false 时 no-op): 建目录、写回零位移、保存第 0 帧 */
    void begin_frame_series();

    /** 接受增量后的定时帧输出: 写回位移并导出 (内部自判输出时刻) */
    void output_frame_if_due(double t, const Eigen::VectorXd& u);

    /** 兜底: endtime 未落在输出网格上时补一帧最终状态 */
    void write_final_frame_if_needed(double t, const Eigen::VectorXd& u);

    /** PVD 时间序列集合 (有 CLI 输出且存在帧记录时) */
    void write_pvd();

    /** 接触诊断 CSV (命令行指定 --output-csv 且存在接触时) */
    void write_contact_csv(bool has_contact);

    /** 求解结束: 位移写回 Component::Displacement, 供 main 后续输出 */
    void write_final_displacements(const Eigen::VectorXd& u);

private:
    std::filesystem::path frame_path(int index) const;
    void save_frame(const std::filesystem::path& path) const;
    void write_back_displacements(const Eigen::VectorXd& u);

    DataContext& data_context_;
    entt::registry& registry_;
    const DofMap& dof_map_;
    int ndof_;

    bool has_cli_output_;
    bool do_output_;
    double output_interval_;
    std::filesystem::path cli_output_path_;
    std::filesystem::path frame_dir_;
    std::string frame_stem_;
    std::string frame_ext_;

    int output_index_ = 0;
    double next_output_time_ = 0.0;
    std::vector<std::pair<double, std::string>> frame_records_;
};

}  // namespace nonlinearstatic
