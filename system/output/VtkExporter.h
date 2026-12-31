// system/output/VtkExporter.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */
#pragma once

#include <string>
#include <entt/entt.hpp>

struct DataContext;

namespace output {
class ElementResultCache;
}

/**
 * @brief Legacy VTK format exporter (UnstructuredGrid, ASCII)
 * @details Writes .vtk files in legacy VTK format for ParaView/HyperView compatibility.
 *          Format: # vtk DataFile Version 3.0, ASCII, DATASET UNSTRUCTURED_GRID.
 */
class VtkExporter {
public:
    enum class Fields { Configured, StaticSnapshot, ExplicitSnapshot };

    /**
     * @param element_results  Optional shared element-result cache (see output/ElementResults.h).
     *                         Pass one cache when several writers read the same accepted state
     *                         so the element results are extracted once; nullptr builds a private
     *                         cache for this call.
     */
    static bool save(const std::string& filepath, const DataContext& data_context,
                     entt::entity output_entity = entt::null,
                     output::ElementResultCache* element_results = nullptr,
                     Fields fields = Fields::Configured);

    /**
     * @brief XML VTK format exporter (UnstructuredGrid, ASCII .vtu)
     * @details Writes .vtu files (XML UnstructuredGrid) usable inside .pvd
     *          time-series collections read by ParaView.
     */
    static bool save_xml(const std::string& filepath, const DataContext& data_context,
                         entt::entity output_entity = entt::null,
                         output::ElementResultCache* element_results = nullptr);
};
