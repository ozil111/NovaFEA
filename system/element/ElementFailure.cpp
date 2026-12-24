// system/element/ElementFailure.cpp
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 NovaFEA. All rights reserved.
 */
#include "ElementFailure.h"

#include <sstream>

namespace element {

const char* configuration_text(Configuration configuration) {
    switch (configuration) {
        case Configuration::Reference: return "reference";
        case Configuration::AcceptedStart: return "accepted start";
        case Configuration::TrialMidpoint: return "trial midpoint";
        case Configuration::TrialEndpoint: return "trial endpoint";
    }
    return "configuration";
}

const char* element_failure_kind_text(ElementFailureKind kind) {
    switch (kind) {
        case ElementFailureKind::Geometry: return "geometry";
        case ElementFailureKind::Kinematics: return "kinematics";
        case ElementFailureKind::Condensation: return "condensation";
        case ElementFailureKind::Material: return "material";
    }
    return "evaluation";
}

ElementFailure make_geometry_failure(const geometry_check::GeometryCheckResult& check,
                                     Configuration configuration) {
    ElementFailure failure;
    failure.failed = true;
    failure.kind = ElementFailureKind::Geometry;
    failure.configuration = configuration;
    failure.disposition = disposition_for(configuration);
    failure.check = check;
    return failure;
}

ElementFailure make_formula_failure(ElementFailureKind kind, Configuration configuration,
                                    const char* reason) {
    ElementFailure failure;
    failure.failed = true;
    failure.kind = kind;
    failure.configuration = configuration;
    failure.disposition = disposition_for(configuration);
    failure.reason = reason;
    return failure;
}

bool check_geometry_configuration(const geometry_check::GeometrySpec& spec,
                                  const double* node_major_coordinates,
                                  Configuration configuration,
                                  ElementFailure* failure) {
    const geometry_check::GeometryCheckResult check =
        geometry_check::check_element(spec, node_major_coordinates);
    if (check.ok) return true;
    if (failure != nullptr) {
        *failure = make_geometry_failure(check, configuration);
    }
    return false;
}

std::string describe_failure(const ElementFailure& failure) {
    std::ostringstream os;
    os << configuration_text(failure.configuration) << ": ";
    if (failure.reason != nullptr) {
        os << failure.reason;
    } else if (!failure.check.ok ||
               failure.check.kind != geometry_check::FailureKind::None) {
        os << geometry_check::describe_check_failure(failure.check);
    } else {
        os << "element evaluation failed";
    }
    return os.str();
}

}  // namespace element
