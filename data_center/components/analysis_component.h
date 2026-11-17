// analysis_component.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <vector>
#include <string>
#include <entt/entt.hpp>

/**
 * @namespace Component
 * @brief Contains all ECS components for analysis representation
 * @details Components are organized by domain:
 *   - Analysis components: AnalysisType, EndTime, FixedTimeStep   
 */
namespace Component {

    // ===================================================================
    // Analysis Components
    // ===================================================================

    /**
     * @brief Analysis type component
     * @details Attached to entities representing analysis type
     */
    struct AnalysisType {
        std::string value;
    };

    /**
     * @brief Stores the analysis ID from the input file
     * @details Attached to entities representing analysis ID
     */
    struct AnalysisID {
        int value;
    };
    /**
     * @brief End time component
     * @details Attached to entities representing end time
     */
    struct EndTime {
        double value;
    };

    /**
     * @brief Fixed time step component
     * @details Attached to entities representing fixed time step
     */
    struct FixedTimeStep {
        double value;
    };

    /**
     * @brief Minimum increment size component (*STATIC data line, 3rd item)
     * @details Attached to analysis entities, lower bound for automatic cutback
     */
    struct MinTimeStep {
        double value;
    };

    /**
     * @brief Maximum increment size component (*STATIC data line, 4th item)
     * @details Attached to analysis entities, upper bound for the increment size
     */
    struct MaxTimeStep {
        double value;
    };

    /**
     * @brief Direct incrementation flag component (*STATIC, DIRECT)
     * @details Attached to analysis entities; when true, automatic cutback is
     *          disabled and the increment size stays fixed at the value given
     *          on the data line (Abaqus direct user control semantics).
     */
    struct DirectIncrement {
        bool value;
    };

    /**
     * @brief NLGEOM flag component
     * @details Attached to analysis entities, indicates whether geometric nonlinearity is enabled
     */
    struct Nlgeom {
        bool value;
    };

    /**
     * @brief Requested number of eigenvalues (*FREQUENCY data line, 1st item)
     * @details Attached to modal analysis entities; the modal runner extracts
     *          the lowest modes up to this count.
     */
    struct NumEigenvalues {
        int value;
    };

    /**
     * @brief Node output component
     * @details Attached to entities representing output
     */
    struct NodeOutput {
        std::vector<std::string> node_output;
    };

    struct ElementOutput {
        std::vector<std::string> element_output;
    };

    struct OutputIntervalTime {
        double interval_time;
    };  

    // [新增] Output control (e.g. d3plot interval)
    struct OutputControl {
        double interval;
    };

} // namespace Component

