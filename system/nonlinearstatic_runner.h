// nonlinearstatic_runner.h
// Nonlinear static (NLGEOM) solver driver
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 */

#pragma once

// Forward declaration
struct DataContext;

/**
 * @brief Run the geometrically nonlinear static solver
 * @details Load stepping + Newton-Raphson iterations + cutback on
 *          element geometry failure or divergence, with per-element
 *          history state commit on convergence (UEL NEED_STATE_UPDATE
 *          semantics). Dispatched when analysis_type=="static" and
 *          Component::Nlgeom is true.
 *          Mortar ties with retained nonzero initial gaps are rejected until
 *          a current-orientation gap constraint and tangent are implemented.
 * @param data_context The data context containing the mesh and analysis configuration
 * @return true when every increment converged and results were committed
 */
bool run_nonlinearstatic_solver(DataContext& data_context);
