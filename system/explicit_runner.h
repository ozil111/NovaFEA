// explicit_runner.h
// Header for explicit solver logic
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */

#pragma once

#include "AnalysisOutcome.h"

// Forward declaration
struct DataContext;

/**
 * @brief Run explicit dynamics solver
 * @param data_context The data context containing the mesh and analysis configuration
 * @return Outcome; on failure the caller must abort result export and return a
 *         nonzero exit code (docs/design.md P5). Frame files written before the
 *         failure are kept for diagnosis but are marked incomplete in the log.
 */
analysis::Outcome run_explicit_solver(DataContext& data_context);
