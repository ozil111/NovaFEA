// modal_runner.h
// Modal (linear perturbation *FREQUENCY) solver driver
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */

#pragma once

// Forward declaration
struct DataContext;

/**
 * @brief Run modal extraction (K phi = lambda M phi with SPC + tie constraints)
 * @param data_context The data context containing the mesh and analysis configuration
 * @details Reuses the linear static path for stiffness assembly (SPC + tie
 *          penalty / dual mortar elimination) and the explicit lumped mass
 *          for the diagonal mass matrix. Solves for the lowest eigenvalues
 *          by subspace iteration and writes <prefix>_frequency.csv when a
 *          CLI CSV prefix is given.
 * @throws std::runtime_error On any fatal setup/solve failure: mortar tie
 *         preprocessing or elimination failure (including an ADJUST move
 *         that would invalidate reference element geometry), failed DOF
 *         map build, zero DOFs, zero total mass (missing *DENSITY),
 *         stiffness size mismatch, all DOFs constrained, eigenvalue
 *         extraction failure, or a frequency CSV write failure. Batch
 *         callers get a nonzero exit status and no stale result files.
 */
void run_modal_solver(DataContext& data_context);
