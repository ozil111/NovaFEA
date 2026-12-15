// NonlinearStaticOutput.cpp
// Nonlinear static (NLGEOM) frame output lifecycle
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */

#include "NonlinearStaticOutput.h"

#include <spdlog/spdlog.h>
#include "DataContext.h"
#include "components/mesh_components.h"
#include "components/analysis_component.h"
#include "dof/DofNumberingSystem.h"
#include "contact/ContactSystem.h"
#include "output/CsvExporter.h"
#include "output/VtkExporter.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace nonlinearstatic {

NonlinearStaticOutput::NonlinearStaticOutput(DataContext& data_context,
                                             entt::registry& registry,
                                             const DofMap& dof_map,
                                             int ndof,
                                             double endtime)
    : data_context_(data_context),
      registry_(registry),
      dof_map_(dof_map),
      ndof_(ndof),
      has_cli_output_(!data_context.cli_output_path.empty()),
      do_output_(data_context.output_entity != entt::null &&
                 registry.valid(data_context.output_entity)),
      output_interval_(endtime > 0.0 ? endtime / 10.0 : 1.0),
      frame_dir_("result"),
      frame_stem_("static"),
      frame_ext_(has_cli_output_ ? ".vtu" : ".vtk") {
    if (do_output_ && registry_.all_of<Component::OutputIntervalTime>(data_context_.output_entity)) {
        output_interval_ = registry_.get<Component::OutputIntervalTime>(data_context_.output_entity).interval_time;
    }

    if (has_cli_output_) {
        cli_output_path_ = data_context_.cli_output_path;
        frame_dir_ = cli_output_path_.parent_path().empty()
                        ? std::filesystem::path(".")
                        : cli_output_path_.parent_path();
        frame_stem_ = cli_output_path_.stem().string();
    }
}

std::filesystem::path NonlinearStaticOutput::frame_path(int index) const {
    std::ostringstream oss;
    oss << frame_stem_ << '_' << std::setfill('0') << std::setw(4) << index << frame_ext_;
    return frame_dir_ / oss.str();
}

bool NonlinearStaticOutput::save_frame(const std::filesystem::path& path) const {
    const bool ok = has_cli_output_
        ? VtkExporter::save_xml(path.string(), data_context_, data_context_.output_entity)
        : VtkExporter::save(path.string(), data_context_, data_context_.output_entity);
    if (!ok) {
        spdlog::error("NonlinearStatic: failed to write frame '{}'.", path.string());
    }
    return ok;
}

// 位移写回 (帧输出与求解结束时共用)。只写 Component::Displacement:
// Position 是参考构形, 求解器不写它, 当前构形由导出器派生。
void NonlinearStaticOutput::write_back_displacements(const Eigen::VectorXd& u) {
    auto node_view = registry_.view<Component::Position>();
    for (auto node_entity : node_view) {
        if (!dof_map_.has_node(node_entity)) continue;

        const int ix = dof_map_.get_dof_index(node_entity, 0);
        const int iy = dof_map_.get_dof_index(node_entity, 1);
        const int iz = dof_map_.get_dof_index(node_entity, 2);

        const double dx = (ix >= 0 && ix < ndof_) ? u[ix] : 0.0;
        const double dy = (iy >= 0 && iy < ndof_) ? u[iy] : 0.0;
        const double dz = (iz >= 0 && iz < ndof_) ? u[iz] : 0.0;

        if (!registry_.all_of<Component::Displacement>(node_entity)) {
            registry_.emplace<Component::Displacement>(node_entity, dx, dy, dz);
        } else {
            auto& disp = registry_.get<Component::Displacement>(node_entity);
            disp.dx = dx;
            disp.dy = dy;
            disp.dz = dz;
        }
    }
}

bool NonlinearStaticOutput::begin_frame_series() {
    if (!do_output_) return true;
    std::filesystem::create_directories(frame_dir_);
    // 初始帧前写回零位移, 保证第 0 帧也输出 Displacement 字段 (与显式路径一致)
    write_back_displacements(Eigen::VectorXd::Zero(ndof_));
    if (!save_frame(frame_path(0))) return false;
    next_output_time_ = output_interval_;
    frame_records_.emplace_back(0.0, frame_path(0).filename().string());
    return true;
}

void NonlinearStaticOutput::request_exact_output_times(std::vector<double> intervals,
                                                       double time_tolerance) {
    exact_output_intervals_ = std::move(intervals);
    exact_time_tolerance_ = time_tolerance;
}

bool NonlinearStaticOutput::is_requested_output_time(double t) const {
    if (exact_output_intervals_.empty()) return false;
    for (const double interval : exact_output_intervals_) {
        if (!(interval > 0.0)) continue;
        const double k = std::round(t / interval);
        if (k < 1.0) continue;  // t=0 的初始帧已由 begin_frame_series 写出
        if (std::abs(t - k * interval) <= exact_time_tolerance_) return true;
    }
    return false;
}

bool NonlinearStaticOutput::output_frame_if_due(double t, const Eigen::VectorXd& u) {
    if (!do_output_) return true;
    const bool on_grid = t >= next_output_time_ - 1.0e-12;
    // 用户声明的精确输出时刻必须实际写出结果 (P1/P2): 求解器已按它截断增量,
    // 这里不能因为采样网格未到而丢掉这一帧。
    const bool requested = is_requested_output_time(t);
    if (!on_grid && !requested) return true;
    // 同一时刻只写一帧: 网格与精确时刻同时命中时避免重复。
    if (!frame_records_.empty() &&
        std::abs(frame_records_.back().first - t) <=
            std::max(exact_time_tolerance_, 1.0e-12)) {
        if (on_grid) next_output_time_ += output_interval_;
        return true;
    }
    ++output_index_;
    write_back_displacements(u);
    // 写失败的帧不进入结果索引: PVD 不得引用不存在的帧 (docs/design.md P5)。
    if (!save_frame(frame_path(output_index_))) return false;
    if (on_grid) next_output_time_ += output_interval_;
    frame_records_.emplace_back(t, frame_path(output_index_).filename().string());
    return true;
}

bool NonlinearStaticOutput::write_final_frame_if_needed(double t, const Eigen::VectorXd& u) {
    if (!do_output_) return true;
    if (!(frame_records_.empty() ||
          frame_records_.back().first < t - 1.0e-12)) return true;
    ++output_index_;
    write_back_displacements(u);
    if (!save_frame(frame_path(output_index_))) return false;
    frame_records_.emplace_back(t, frame_path(output_index_).filename().string());
    return true;
}

// PVD 时间序列集合 (有 CLI 输出时), 与显式求解器一致
bool NonlinearStaticOutput::write_pvd() {
    if (!has_cli_output_ || frame_records_.empty()) return true;
    std::filesystem::path pvd_path = cli_output_path_;
    pvd_path.replace_extension(".pvd");
    std::ofstream pvd(pvd_path);
    if (pvd.is_open()) {
        pvd << "<?xml version=\"1.0\"?>\n";
        pvd << "<VTKFile type=\"Collection\" version=\"0.1\">\n";
        pvd << "  <Collection>\n";
        for (const auto& [frame_time, frame_name] : frame_records_) {
            pvd << "    <DataSet timestep=\"" << frame_time
                << "\" part=\"0\" file=\"" << frame_name << "\"/>\n";
        }
        pvd << "  </Collection>\n";
        pvd << "</VTKFile>\n";
        pvd.flush();
        if (!pvd) {
            spdlog::error("Failed to write PVD collection: {}", pvd_path.string());
            return false;
        }
        spdlog::info("Wrote VTK time series collection: {}", pvd_path.string());
        return true;
    }
    spdlog::error("Failed to write PVD collection: {}", pvd_path.string());
    return false;
}

// 接触诊断 CSV (命令行指定 --output-csv 且存在接触时)
bool NonlinearStaticOutput::write_contact_csv(bool has_contact) {
    if (!has_contact ||
        data_context_.cli_output_csv_prefix.empty() ||
        !registry_.ctx().contains<ContactHistory>()) return true;
    const auto& history = registry_.ctx().get<ContactHistory>();
    const std::string path = data_context_.cli_output_csv_prefix + "_contact.csv";
    if (!CsvExporter::write_contact_csv(path, history.rows)) {
        spdlog::error("NonlinearStatic: failed to write the contact diagnostics CSV '{}'.",
                      path);
        return false;
    }
    return true;
}

void NonlinearStaticOutput::write_final_displacements(const Eigen::VectorXd& u) {
    spdlog::info("Writing displacements back to registry...");
    write_back_displacements(u);
}

}  // namespace nonlinearstatic
