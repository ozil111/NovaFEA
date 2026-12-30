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
     * @brief 平衡迭代收敛判据 (*CONTROLS, PARAMETERS=FIELD 第一行的子集)
     * @details 存在该组件时, 非线性静力求解按 Abaqus/Standard 公开判据检查平衡:
     *          - 归一化节点残差 phi = r_max / q_tilde <= residual_ratio;
     *          - 位移修正 c_max <= correction_ratio * du_max (du_max 为本增量
     *            节点变量最大变化);
     *          - 残差达标而修正未达标时, 用最近两次残差估计"再做一次迭代"的
     *            修正量 c_est, c_est <= correction_ratio * du_max 亦接受;
     *          - 归一化残差 phi <= linear_residual_ratio 时本增量响应视为线性,
     *            不再检查位移修正即接受 (该判据与 residual_ratio 相互独立,
     *            residual_ratio 更严时同样以线性判据为准)。
     *          q_tilde 为时间平均力: 已完成增量各自最后一次迭代的空间平均力
     *          q_bar 与本次迭代 q_bar 的算术平均; q_bar <= flux_epsilon * q_tilde
     *          的增量不参与统计, 全部为零通量时保留 initial_avg_flux。
     *          未提供该组件的模型沿用求解器原有的紧容差判据。
     */
    struct ConvergenceControl {
        double residual_ratio = 5.0e-3;        // R_n: 力残差比
        double correction_ratio = 1.0e-2;      // C_n: 位移修正比
        double initial_avg_flux = 1.0e-2;      // q_0: 时间平均力初值 (首步)
        double user_avg_flux = 0.0;            // q_u: 用户指定平均力; <=0 表示未指定
        double flux_epsilon = 1.0e-5;          // eps: 零通量判定 (相对时间平均力)
        double zero_flux_residual = 1.0e-5;    // 零通量时的残差判据 (绝对量)
        double zero_flux_correction = 1.0e-3;  // C_eps: 零通量时的位移修正比
        double linear_residual_ratio = 1.0e-8; // R_l: 线性增量的残差比 (数据行第 8 项)
    };

    /**
     * @brief 增量初值外推控制 (*STEP, EXTRAPOLATION 与 *CONTROLS 的 D_E)
     * @details enabled=false 对应 EXTRAPOLATION=NO; PARABOLIC/VELOCITY PARABOLIC
     *          未实现, 按线性外推处理并由解析器报告。步长比
     *          dt_new <= min_increment_ratio * dt_prev 时放弃外推 (D_E 默认 0.1)。
     */
    struct ExtrapolationControl {
        bool enabled = true;
        double min_increment_ratio = 0.1;
    };

    /**
     * @brief *STEP, UNSYMM 的矩阵存储策略 (三态)
     * @details Auto 表示 *STEP 未给出 UNSYMM; Symmetric 对应 UNSYMM=NO;
     *          Unsymmetric 对应 UNSYMM=YES。缺省与显式 NO 必须保留区别。
     */
    enum class UnsymmMode {
        Auto = 0,
        Symmetric = 1,
        Unsymmetric = 2,
    };

    struct UnsymmControl {
        UnsymmMode mode = UnsymmMode::Auto;
    };

    /**
     * @brief 精确输出时刻请求 (*OUTPUT 的 TIME INTERVAL)
     */
    struct ExactOutputTimes {
        std::vector<double> intervals;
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

