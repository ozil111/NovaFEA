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

void NonlinearStaticOutput::save_frame(const std::filesystem::path& path) const {
    if (has_cli_output_)
        VtkExporter::save_xml(path.string(), data_context_, data_context_.output_entity);
    else
        VtkExporter::save(path.string(), data_context_, data_context_.output_entity);
}

// 帧导出后恢复 Position 到初始构型: 隐式求解以 "Position=x0 + 位移向量"
// 为几何基准 (如 ImplicitContact 的试扰坐标 x0 + u), 循环内更新 Position
// 仅用于导出, 不能污染后续增量的接触/载荷几何。
void NonlinearStaticOutput::restore_positions() {
    auto node_view = registry_.view<Component::Position, Component::InitialPosition>();
    for (auto node_entity : node_view) {
        const auto& x0 = registry_.get<Component::InitialPosition>(node_entity);
        auto& pos = registry_.get<Component::Position>(node_entity);
        pos.x = x0.x0;
        pos.y = x0.y0;
        pos.z = x0.z0;
    }
}

// 位移写回 (帧输出与求解结束时共用)
void NonlinearStaticOutput::write_back_displacements(const Eigen::VectorXd& u) {
    auto node_view = registry_.view<Component::Position>();
    for (auto node_entity : node_view) {
        if (!dof_map_.has_node(node_entity)) continue;

        auto& pos = registry_.get<Component::Position>(node_entity);
        if (!registry_.all_of<Component::InitialPosition>(node_entity)) {
            registry_.emplace<Component::InitialPosition>(node_entity, pos.x, pos.y, pos.z);
        }
        const auto& x0 = registry_.get<Component::InitialPosition>(node_entity);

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

        pos.x = x0.x0 + dx;
        pos.y = x0.y0 + dy;
        pos.z = x0.z0 + dz;
    }
}

void NonlinearStaticOutput::begin_frame_series() {
    if (!do_output_) return;
    std::filesystem::create_directories(frame_dir_);
    // 初始帧前写回零位移, 保证第 0 帧也输出 Displacement 字段 (与显式路径一致)
    write_back_displacements(Eigen::VectorXd::Zero(ndof_));
    save_frame(frame_path(0));
    next_output_time_ = output_interval_;
    frame_records_.emplace_back(0.0, frame_path(0).filename().string());
}

void NonlinearStaticOutput::output_frame_if_due(double t, const Eigen::VectorXd& u) {
    if (!do_output_ || t < next_output_time_ - 1.0e-12) return;
    ++output_index_;
    write_back_displacements(u);
    save_frame(frame_path(output_index_));
    restore_positions();
    next_output_time_ += output_interval_;
    frame_records_.emplace_back(t, frame_path(output_index_).filename().string());
}

void NonlinearStaticOutput::write_final_frame_if_needed(double t, const Eigen::VectorXd& u) {
    if (!do_output_) return;
    if (!(frame_records_.empty() ||
          frame_records_.back().first < t - 1.0e-12)) return;
    ++output_index_;
    write_back_displacements(u);
    save_frame(frame_path(output_index_));
    frame_records_.emplace_back(t, frame_path(output_index_).filename().string());
}

// PVD 时间序列集合 (有 CLI 输出时), 与显式求解器一致
void NonlinearStaticOutput::write_pvd() {
    if (!has_cli_output_ || frame_records_.empty()) return;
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
        spdlog::info("Wrote VTK time series collection: {}", pvd_path.string());
    } else {
        spdlog::warn("Failed to write PVD collection: {}", pvd_path.string());
    }
}

// 接触诊断 CSV (命令行指定 --output-csv 且存在接触时)
void NonlinearStaticOutput::write_contact_csv(bool has_contact) {
    if (!has_contact ||
        data_context_.cli_output_csv_prefix.empty() ||
        !registry_.ctx().contains<ContactHistory>()) return;
    const auto& history = registry_.ctx().get<ContactHistory>();
    CsvExporter::write_contact_csv(data_context_.cli_output_csv_prefix + "_contact.csv",
                                   history.rows);
}

void NonlinearStaticOutput::write_final_displacements(const Eigen::VectorXd& u) {
    spdlog::info("Writing displacements back to registry...");
    write_back_displacements(u);
}

}  // namespace nonlinearstatic
