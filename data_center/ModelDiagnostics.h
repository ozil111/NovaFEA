// data_center/ModelDiagnostics.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <entt/entt.hpp>

#include <cstddef>
#include <string>
#include <vector>

/**
 * @brief Diagnostics collected while reading a model and while preparing it
 * @details Model semantics (design principle P1/P2/P6): an input declaration
 *          that changes the physics must be either honoured or reported with
 *          its source. Parsers append issues as they read blocks; the analysis
 *          preparation stage promotes severity Error into a hard rejection
 *          before any assembly or solve happens.
 *
 *          Severity contract:
 *            - Info:    report/structure keywords with no effect on the answer
 *                       (e.g. *OUTPUT, *RESTART, WRITE, *HEADING);
 *            - Warning: recognised declarations that do NOT take effect in the
 *                       current implementation (e.g. *CONTROLS, *BULK VISCOSITY,
 *                       a non-EAS hourglass mode) — the solve continues and the
 *                       analysis summary lists them;
 *            - Error:   declarations that would change the physics but are not
 *                       implemented (e.g. *DLOAD, unknown load typeid, unknown
 *                       element type, unsupported formulation for the requested
 *                       analysis). The preparation stage refuses the analysis.
 */
namespace model {

enum class Severity { Info, Warning, Error };

struct Issue {
    Severity severity = Severity::Warning;
    std::string where;    // source location, e.g. "*ELEMENT,TYPE=C3D8I (line 42)"
    std::string subject;  // affected object, e.g. "element 17" / "ELSET EALL"
    std::string message;
};

struct Diagnostics {
    std::vector<Issue> issues;

    void add(Severity severity, std::string where, std::string subject,
             std::string message) {
        issues.push_back(
            Issue{severity, std::move(where), std::move(subject), std::move(message)});
    }

    bool has_errors() const {
        for (const auto& issue : issues) {
            if (issue.severity == Severity::Error) return true;
        }
        return false;
    }

    std::size_t count(Severity severity) const {
        std::size_t n = 0;
        for (const auto& issue : issues) {
            if (issue.severity == severity) ++n;
        }
        return n;
    }
};

/// Registry-scoped accessor: creates the store on first use.
inline Diagnostics& diagnostics(entt::registry& registry) {
    if (registry.ctx().contains<Diagnostics>()) {
        return registry.ctx().get<Diagnostics>();
    }
    return registry.ctx().emplace<Diagnostics>();
}

/// Read-only lookup; returns nullptr when nothing has been recorded.
inline const Diagnostics* find_diagnostics(const entt::registry& registry) {
    return registry.ctx().contains<Diagnostics>()
               ? &registry.ctx().get<Diagnostics>()
               : nullptr;
}

/// Drop all recorded issues (a full import replaces the model and its issues).
inline void clear_diagnostics(entt::registry& registry) {
    if (registry.ctx().contains<Diagnostics>()) {
        registry.ctx().erase<Diagnostics>();
    }
}

inline const char* severity_name(Severity severity) {
    switch (severity) {
        case Severity::Info:    return "info";
        case Severity::Warning: return "warning";
        case Severity::Error:   return "error";
    }
    return "unknown";
}

}  // namespace model
