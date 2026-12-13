// AnalysisOutcome.h
// Failure channel shared by every analysis procedure
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <string>
#include <utility>

/**
 * @brief Outcome of an analysis procedure
 * @details Design principle P5: a problem that makes the analysis fail must
 *          reach the caller through the failure state of the entry point.
 *          Every analysis runner returns this type instead of mixing bool,
 *          void and exceptions; the entry point turns a failed outcome into a
 *          nonzero exit status and aborts result export, so a failed run can
 *          never be mistaken for a successful one.
 *
 *          Exceptions thrown by numerical kernels are still possible; the
 *          entry point catches them as the last safety net.
 */
namespace analysis {

struct Outcome {
    bool ok = true;
    /// Why the analysis failed; empty on success.
    std::string error;

    bool failed() const { return !ok; }

    static Outcome success() { return Outcome{}; }
    static Outcome failure(std::string reason) {
        Outcome outcome;
        outcome.ok = false;
        outcome.error = std::move(reason);
        return outcome;
    }
};

}  // namespace analysis
