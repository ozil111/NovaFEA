// nonlinearstatic_runner.h
// Nonlinear static (NLGEOM) solver driver
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */

#pragma once

#include "AnalysisOutcome.h"

// Forward declaration
struct DataContext;

/**
 * @brief Run the geometrically nonlinear static solver
 * @details Load stepping + Newton-Raphson iterations + cutback on
 *          element geometry failure or divergence, with per-element
 *          history state commit on convergence (UEL NEED_STATE_UPDATE
 *          semantics). Dispatched when analysis_type=="static" and
 *          Component::Nlgeom is true.
 * @param data_context The data context containing the mesh and analysis configuration
 * @return Outcome; success only when every increment converged and its state
 *         was committed. On failure the caller must abort result export and
 *         return a nonzero exit code (docs/design.md P5).
 */
analysis::Outcome run_nonlinearstatic_solver(DataContext& data_context);
