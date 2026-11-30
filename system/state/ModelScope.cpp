// system/state/ModelScope.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "DataContext.h"

#include <memory>

#include "ContactSurfaceData.h"
#include "DofMap.h"
#include "MortarSurfaceData.h"
#include "TieMortarData.h"
#include "TiePairData.h"
#include "TopologyData.h"
#include "contact/ContactState.h"
#include "contact/ContactSystem.h"
#include "prepare/PrepareAnalysis.h"
#include "state/StateManager.h"

namespace data {

namespace {

template <typename T>
void drop(entt::registry& registry) {
    if (registry.ctx().contains<T>()) registry.ctx().erase<T>();
}

}  // namespace

void reset_derived(entt::registry& registry) {
    // Discrete problem and mesh-derived data.
    drop<std::unique_ptr<TopologyData>>(registry);
    drop<DofMap>(registry);
    drop<prepare::SolvePlan>(registry);
    drop<ContactSurfaceCollection>(registry);
    drop<MortarSurfaceCollection>(registry);
    drop<TiePairCollection>(registry);
    drop<TieMortarCollection>(registry);
    // Solver state layer and output-side scratch that described this model.
    drop<state::StateManager>(registry);
    drop<ContactHistory>(registry);
    drop<ContactDiagnostics>(registry);
}

}  // namespace data
