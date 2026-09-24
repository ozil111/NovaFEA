// CurveSystem.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#include "CurveSystem.h"
#include "../../data_center/components/load_components.h"
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>

double CurveSystem::evaluate_curve(entt::registry& registry, entt::entity curve_entity, double t) {
    // Check if curve entity exists and has Curve component
    if (!registry.all_of<Component::Curve>(curve_entity)) {
        spdlog::warn("Curve entity missing Curve component. Returning 1.0.");
        return 1.0;
    }

    const auto& curve = registry.get<Component::Curve>(curve_entity);

    // Check if curve data is valid (periodic curves pack parameters in x, y is empty)
    const bool is_periodic = (curve.type == "periodic");
    if (!is_periodic &&
        (curve.x.empty() || curve.y.empty() || curve.x.size() != curve.y.size())) {
        spdlog::warn("Invalid curve data. Returning 1.0.");
        return 1.0;
    }

    // Handle different curve types
    if (curve.type == "linear") {
        // Linear interpolation
        const auto& x = curve.x;
        const auto& y = curve.y;

        // Check if time is before first point
        if (t <= x[0]) {
            return y[0];
        }

        // Check if time is after last point
        if (t >= x.back()) {
            return y.back();
        }

        // Find the interval containing t
        for (size_t i = 0; i < x.size() - 1; ++i) {
            if (t >= x[i] && t <= x[i + 1]) {
                // Linear interpolation: y = y0 + (y1 - y0) * (t - x0) / (x1 - x0)
                double x0 = x[i];
                double x1 = x[i + 1];
                double y0 = y[i];
                double y1 = y[i + 1];
                
                if (std::abs(x1 - x0) < 1e-12) {
                    return y0;  // Avoid division by zero
                }
                
                return y0 + (y1 - y0) * (t - x0) / (x1 - x0);
            }
        }

        // Should not reach here, but return last value as fallback
        return y.back();
    } else if (curve.type == "periodic") {
        // Abaqus *AMPLITUDE, DEFINITION=PERIODIC:
        //   amp(t) = A0 + sum_{n=1..N} [ An*cos(n*w*(t-t0)) + Bn*sin(n*w*(t-t0)) ]
        // Parameter packing (Abaqus data-line order): x = [N, w, t0, A0, A1, B1, A2, B2, ...]
        const auto& p = curve.x;
        if (p.size() < 4 || (p.size() - 4) % 2 != 0) {
            spdlog::warn("Invalid periodic curve data. Returning 1.0.");
            return 1.0;
        }
        const int n_terms = static_cast<int>(p[0]);
        const double w = p[1];
        const double t0 = p[2];
        const double a0 = p[3];
        const size_t available = (p.size() - 4) / 2;
        double amp = a0;
        for (int n = 1; n <= n_terms; ++n) {
            if (static_cast<size_t>(n) > available) break;
            const double an = p[4 + 2 * (n - 1)];
            const double bn = p[4 + 2 * (n - 1) + 1];
            const double phase = n * w * (t - t0);
            amp += an * std::cos(phase) + bn * std::sin(phase);
        }
        return amp;
    } else {
        spdlog::warn("Unknown curve type: '{}'. Returning 1.0.", curve.type);
        return 1.0;
    }
}
