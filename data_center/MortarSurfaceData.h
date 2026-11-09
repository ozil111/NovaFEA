// MortarSurfaceData.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <unordered_map>
#include <vector>
#include <entt/entt.hpp>

#include "ContactSurfaceData.h"  // ContactSurfaceData::Face

/**
 * @brief Materialized runtime mortar segment-to-segment contact data
 * @details Built once by ContactPreprocessor from the ContactMortar definition
 *          entities (Puso & Laursen 2003). The slave side is the non-mortar
 *          surface (constraints + pressure interpolation), the master side the
 *          mortar surface. Slave face node orderings are oriented outward
 *          (away from the parent element centroid) so the nodally averaged
 *          normal v_A (Appendix A) consistently points out of the slave body.
 *          No solver state is stored here.
 */
struct MortarSurfaceData {
    int ctid = 0;

    /** Slave (non-mortar) side: outward-oriented exterior faces. */
    std::vector<ContactSurfaceData::Face> slave_faces;
    /** Deduped slave surface nodes. */
    std::vector<entt::entity> slave_nodes;

    /**
     * @brief One facet corner attached to a slave node (for the averaged normal)
     * @details face = index into slave_faces, index = node position within the
     *          face's cyclic node ordering. The two corner edge vectors at
     *          runtime are (x[prev] - x[A], x[next] - x[A]) with
     *          prev/next taken cyclically from the face ordering.
     */
    struct CornerRef {
        int face = -1;
        int index = -1;
    };

    /** Slave node -> attached facet corners (Appendix A averaged normal). */
    std::unordered_map<entt::entity, std::vector<CornerRef>> slave_node_corners;

    /** Master (mortar) side: exterior faces of the master eleset. */
    std::vector<ContactSurfaceData::Face> master_faces;

    double stiffness_scale = 1.0;
    bool augmented_lagrange = false;

    /** Slave-side reference Young's modulus (penalty modulus scaling). */
    double e_ref = 0.0;

    /** Max master face extent: bucket-grid cell size hint for the runtime
     *  segment-to-segment candidate screen. */
    double search_cell_size = 0.0;
};

/** Collection of all materialized mortar contact definitions (registry.ctx()). */
struct MortarSurfaceCollection {
    std::vector<MortarSurfaceData> contacts;
};
