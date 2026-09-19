// ElementRegistry.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <stdexcept>
#include <string>

/**
 * @brief Element type ID scheme (Simdroid mesh.dat convention)
 * @details The numeric element type IDs follow the Simdroid mesh.dat format:
 *   <family><node count>, where the family digit encodes the dimensionality:
 *     - 1xx: 1D elements (lines)
 *     - 2xx: 2D elements (triangles / quads)
 *     - 3xx: 3D elements (tets / wedges / hexes)
 *   Examples: 304 = solid family with 4 nodes (Tetra4),
 *             308 = solid family with 8 nodes (Hexa8),
 *             310 = solid family with 10 nodes (Tetra10),
 *             320 = Hexa20 (20-node hex, keeps 3xx family digit).
 */
struct ElementProperties {
    int type_id;      // Element type ID (see scheme above)
    int numNodes;     // Number of nodes per element
    int dimension;    // Topological dimension: 1 / 2 / 3
    const char* name; // Human-readable element name
};

// Fixed table of all supported element types (compile-time constant).
namespace ElementTypeId {
    inline constexpr int LINE2      = 102;
    inline constexpr int LINE3      = 103;
    inline constexpr int TRIANGLE3  = 203;
    inline constexpr int QUAD4      = 204;
    inline constexpr int QUAD8      = 208;
    inline constexpr int TETRA4     = 304;
    inline constexpr int PENTA6     = 306;  // wedge/penta with 6 nodes (family digit 3)
    inline constexpr int HEXA8      = 308;
    inline constexpr int TETRA10    = 310;
    inline constexpr int HEXA20     = 320;
}

inline constexpr ElementProperties kElementPropertiesTable[] = {
    {ElementTypeId::LINE2,     2, 1, "Line2"},
    {ElementTypeId::LINE3,     3, 1, "Line3"},
    {ElementTypeId::TRIANGLE3, 3, 2, "Triangle3"},
    {ElementTypeId::QUAD4,     4, 2, "Quad4"},
    {ElementTypeId::QUAD8,     8, 2, "Quad8"},
    {ElementTypeId::TETRA4,    4, 3, "Tetra4"},
    {ElementTypeId::PENTA6,    6, 3, "Penta6"},
    {ElementTypeId::HEXA8,     8, 3, "Hexa8"},
    {ElementTypeId::TETRA10,  10, 3, "Tetra10"},
    {ElementTypeId::HEXA20,   20, 3, "Hexa20"},
};

/**
 * @brief Look up the fixed properties of an element type by type ID
 * @throws std::runtime_error if the type ID is not in the table
 */
inline const ElementProperties& get_element_properties(int type_id) {
    for (const auto& props : kElementPropertiesTable) {
        if (props.type_id == type_id) {
            return props;
        }
    }
    throw std::runtime_error("Unknown element type ID: " + std::to_string(type_id));
}
