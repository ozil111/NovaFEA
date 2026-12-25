// system/output/CsvExporter.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#include "output/CsvExporter.h"
#include "output/ElementResults.h"
#include "DataContext.h"
#include "components/mesh_components.h"
#include "contact/ContactSystem.h"
#include "TopologyData.h"
#include <spdlog/spdlog.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <cmath>
#include <memory>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>

namespace {

/** Map internal Voigt index [XX,YY,ZZ,XY,YZ,XZ] -> Abaqus order [S11,S22,S33,S12,S13,S23] */
static constexpr int g_abaqus_order[6] = {0, 1, 2, 3, 5, 4};

/** Abaqus component names for stress and strain */
static const char* g_stress_comps[6] = {"S11","S22","S33","S12","S13","S23"};
static const char* g_strain_comps[6] = {"E11","E22","E33","E12","E13","E23"};

static constexpr const char* INSTANCE_NAME = "PART-1-1";

class FastCellWriter {
public:
    explicit FastCellWriter(std::ofstream& out) : out_(out), buf_(1u << 20) {}
    ~FastCellWriter() { flush(); }

    void flush() {
        if (pos_ == 0) return;
        out_.write(buf_.data(), static_cast<std::streamsize>(pos_));
        pos_ = 0;
    }

    void raw(const char* s, std::size_t n) {
        if (n > buf_.size()) {
            flush();
            out_.write(s, static_cast<std::streamsize>(n));
            return;
        }
        if (pos_ + n > buf_.size()) flush();
        std::memcpy(buf_.data() + pos_, s, n);
        pos_ += n;
    }
    void str(const char* s) { raw(s, std::strlen(s)); }
    void ch(char c) {
        if (pos_ == buf_.size()) flush();
        buf_[pos_++] = c;
    }
    void i64(long long v) {
        char tmp[32];
        const auto r = std::to_chars(tmp, tmp + sizeof(tmp), v);
        raw(tmp, static_cast<std::size_t>(r.ptr - tmp));
    }
    void dbl(double v) {
        char tmp[64];
        const auto r = std::to_chars(tmp, tmp + sizeof(tmp), v,
                                     std::chars_format::general, 17);
        if (r.ec == std::errc()) {
            raw(tmp, static_cast<std::size_t>(r.ptr - tmp));
            return;
        }
        const int n = std::snprintf(tmp, sizeof(tmp), "%.17g", v);
        if (n > 0) raw(tmp, static_cast<std::size_t>(n));
    }

private:
    std::ofstream& out_;
    std::vector<char> buf_;
    std::size_t pos_ = 0;
};

} // namespace

bool CsvExporter::save(const std::string& prefix, const DataContext& data_context,
                       output::ElementResultCache* element_results) {
    const auto& registry = data_context.registry;

    // 单元结果必须来自已准备的离散问题 (AGENTS.md P6): 先取出全部单元结果, 未绑定
    // 的单元使整次导出失败, 不写出看似有效的部分结果。
    output::ElementResultCache local_results(registry);
    output::ElementResultCache& results =
        element_results != nullptr ? *element_results : local_results;
    for (auto e : registry.view<Component::ElementUid, Component::ElementType>()) {
        results.get(e);
    }
    if (results.unbound_count() > 0) {
        spdlog::error("CsvExporter: {} element(s) are not bound in the prepared discrete "
                      "problem; result export aborted.", results.unbound_count());
        return false;
    }

    // ---- Disp CSV ----
    {
        std::string path = prefix + "_disp.csv";
        std::ofstream out(path);
        if (!out.is_open()) {
            spdlog::error("CsvExporter: cannot open {}", path);
            return false;
        }
        FastCellWriter w(out);
        w.str("instance,node_label,u1,u2,u3,mag\n");

        // Collect nodes with NodeID, sorted by NodeID
        auto node_view = registry.view<Component::NodeUid>();
        std::vector<std::pair<int, entt::entity>> sorted_nodes;
        sorted_nodes.reserve(node_view.size());
        for (auto e : node_view) {
            sorted_nodes.emplace_back(registry.get<Component::NodeUid>(e).value, e);
        }
        std::sort(sorted_nodes.begin(), sorted_nodes.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        for (const auto& [nid, entity] : sorted_nodes) {
            double dx = 0.0, dy = 0.0, dz = 0.0;
            if (registry.all_of<Component::Displacement>(entity)) {
                const auto& d = registry.get<Component::Displacement>(entity);
                dx = d.dx;
                dy = d.dy;
                dz = d.dz;
            }
            const double mag = std::sqrt(dx * dx + dy * dy + dz * dz);
            w.str(INSTANCE_NAME);
            w.ch(',');
            w.i64(nid);
            w.ch(',');
            w.dbl(dx);
            w.ch(',');
            w.dbl(dy);
            w.ch(',');
            w.dbl(dz);
            w.ch(',');
            w.dbl(mag);
            w.ch('\n');
        }
        w.flush();
        out.flush();
        if (!out) {
            spdlog::error("CsvExporter: failed while writing {}", path);
            return false;
        }
        spdlog::info("CsvExporter: wrote {} ({} nodes)", path, sorted_nodes.size());
    }

    // ---- Elements CSV ----
    {
        std::string path = prefix + "_elements.csv";
        std::ofstream out(path);
        if (!out.is_open()) {
            spdlog::error("CsvExporter: cannot open {}", path);
            return false;
        }
        FastCellWriter w(out);
        w.str("variable,component,location,instance,element_label,node_label,integration_point,value\n");

        // Need TopologyData for D matrix lookup
        if (!registry.ctx().contains<std::unique_ptr<TopologyData>>()) {
            // 表头-only 的结果文件不是有效结果: 明确失败 (docs/design.md P5)。
            spdlog::error("CsvExporter: TopologyData not found; cannot write {}", path);
            return false;
        }

        // 单元结果统一由 output/ElementResults 读取与恢复（已接受历史优先，
        // 小应变走各单元恢复内核）；CSV 只负责排序与 Abaqus 行序。
        // Collect elements with ElementID, sorted
        auto elem_view = registry.view<Component::ElementUid, Component::ElementType>();
        std::vector<std::pair<int, entt::entity>> sorted_elems;
        sorted_elems.reserve(elem_view.size_hint());
        for (auto e : elem_view) {
            sorted_elems.emplace_back(registry.get<Component::ElementUid>(e).value, e);
        }
        std::sort(sorted_elems.begin(), sorted_elems.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        // 单元结果按排序后的单元顺序取出；无效结果（不支持的拓扑、缺材料等）不写行。
        // Output matches Abaqus ODB extraction order:
        //   All S components (element-major -> IP-major -> component-minor),
        //   then all E components, then LE / EVOL.
        // LG (NLGEOM) elements carry S (Cauchy) + LE (log strain) + EVOL from
        //   their accepted history state (C3D8R / Tet4 单值；C3D8 全积分与 C3D8I
        //   为 8 个积分点，97 行/单元，对齐 Abaqus 提取); small-strain elements
        //   carry E and compute EVOL geometrically (Abaqus EVOL 口径).
        // A mixed model emits each element's own fields, mirroring Abaqus ODB
        // element output; pure models degenerate to the historical single-group
        // layout unchanged.
        std::vector<const output::ElementResult*> elem_data;
        elem_data.reserve(sorted_elems.size());
        for (const auto& entry : sorted_elems) {
            elem_data.push_back(&results.get(entry.second));
        }

        // Second pass: output in Abaqus order (all S element-major/IP-major,
        // then all E, then LE/EVOL). Stress: all 6 components for elem1 IP1..n,
        // then elem2, ...
        for (const auto* ed : elem_data) {
            if (!ed->valid) continue;
            for (int ip = 0; ip < ed->n_ip; ++ip) {
                for (int c = 0; c < 6; ++c) {
                    const int idx = g_abaqus_order[c];
                    w.str("S,");
                    w.str(g_stress_comps[c]);
                    w.str(",element,");
                    w.str(INSTANCE_NAME);
                    w.ch(',');
                    w.i64(ed->uid);
                    w.str(",,");
                    w.i64(ip + 1);
                    w.ch(',');
                    w.dbl(ed->ip_stress(ip, idx));
                    w.ch('\n');
                }
            }
        }
        // Strain output is per-element: LG (NLGEOM) elements carry LE (log
        // strain) + EVOL from their accepted history state, small-strain
        // elements carry E.
        static const char* g_le_comps[6] = {"LE11","LE22","LE33","LE12","LE13","LE23"};
        for (const auto* ed : elem_data) {
            if (!ed->valid || ed->strain_measure != output::StrainMeasure::SmallStrain) continue;
            for (int ip = 0; ip < ed->n_ip; ++ip) {
                for (int c = 0; c < 6; ++c) {
                    const int idx = g_abaqus_order[c];
                    w.str("E,");
                    w.str(g_strain_comps[c]);
                    w.str(",element,");
                    w.str(INSTANCE_NAME);
                    w.ch(',');
                    w.i64(ed->uid);
                    w.str(",,");
                    w.i64(ip + 1);
                    w.ch(',');
                    w.dbl(ed->ip_strain(ip, idx));
                    w.ch('\n');
                }
            }
        }
        for (const auto* ed : elem_data) {
            if (!ed->valid || ed->strain_measure != output::StrainMeasure::LogStrain) continue;
            // C3D8 全积分 / C3D8I LG: 逐 IP 输出 (n_ip=8)；单点 LG 元素 (n_ip=1)
            // 沿用单值。
            for (int ip = 0; ip < ed->n_ip; ++ip) {
                for (int c = 0; c < 6; ++c) {
                    const int idx = g_abaqus_order[c];
                    w.str("LE,");
                    w.str(g_le_comps[c]);
                    w.str(",element,");
                    w.str(INSTANCE_NAME);
                    w.ch(',');
                    w.i64(ed->uid);
                    w.str(",,");
                    w.i64(ip + 1);
                    w.ch(',');
                    w.dbl(ed->ip_strain(ip, idx));
                    w.ch('\n');
                }
            }
        }
        for (const auto* ed : elem_data) {
            if (!ed->valid) continue;
            // EVOL 行无 integration_point (Abaqus 提取格式: 空列)；
            // 与 Abaqus 基准一致，所有实体单元（LG 与小应变、hex 与 tet）都输出
            w.str("EVOL,value,element,");
            w.str(INSTANCE_NAME);
            w.ch(',');
            w.i64(ed->uid);
            w.str(",,,");
            w.dbl(ed->evol);
            w.ch('\n');
        }
        w.flush();
        out.flush();
        if (!out) {
            spdlog::error("CsvExporter: failed while writing {}", path);
            return false;
        }
        spdlog::info("CsvExporter: wrote {}", path);
    }
    return true;
}

bool CsvExporter::write_contact_csv(const std::string& path,
                                    const std::vector<ContactHistoryRow>& rows) {
    std::ofstream out(path);
    if (!out.is_open()) {
        spdlog::error("CsvExporter: cannot open {}", path);
        return false;
    }

    out << std::scientific << std::setprecision(17);

    // Header: fixed columns + per-surface force triples
    size_t surface_count = 0;
    if (!rows.empty()) {
        surface_count = rows.front().surface_force.size() / 3;
    }
    out << "time,active_pairs,max_penetration,px,py,pz,ke";
    for (size_t s = 0; s < surface_count; ++s) {
        out << ",s" << s << "_fx,s" << s << "_fy,s" << s << "_fz";
    }
    out << '\n';

    for (const ContactHistoryRow& row : rows) {
        out << row.time << ',' << row.active_pairs << ',' << row.max_penetration
            << ',' << row.px << ',' << row.py << ',' << row.pz << ',' << row.ke;
        for (double value : row.surface_force) {
            out << ',' << value;
        }
        out << '\n';
    }

    out.flush();
    if (!out) {
        spdlog::error("CsvExporter: failed while writing {}", path);
        return false;
    }
    spdlog::info("CsvExporter: wrote {} ({} rows, {} surface(s))",
                 path, rows.size(), surface_count);
    return true;
}
