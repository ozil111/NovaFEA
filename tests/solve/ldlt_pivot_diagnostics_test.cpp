// Regression and calibration coverage for the LDLT pivot diagnostic shared by
// the linear static SPC path and the tie-elimination solve.
#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>

#include <spdlog/logger.h>
#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/spdlog.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "DataContext.h"
#include "components/mesh_components.h"
#include "contact/TieMortar.h"
#include "element/FormulationRegistry.h"
#include "linearstatic_runner.h"
#include "parser_abaqus/AbaqusParser.h"
#include "prepare/PrepareAnalysis.h"
#include "solve/LdltPivotDiagnostics.h"

namespace {

struct LogCapture {
    std::ostringstream log;
    std::shared_ptr<spdlog::logger> previous = spdlog::default_logger();

    LogCapture() {
        auto logger = std::make_shared<spdlog::logger>(
            "ldlt_pivot_diagnostics_test",
            std::make_shared<spdlog::sinks::ostream_sink_mt>(log));
        logger->set_level(spdlog::level::debug);
        logger->set_pattern("%v");
        spdlog::set_default_logger(logger);
    }
    ~LogCapture() { spdlog::set_default_logger(previous); }
};

struct RunResult {
    bool parsed = false;
    bool prepared = false;
    std::string prepare_error;
    analysis::Outcome outcome;
    std::string log;
};

int temp_counter() {
    static int counter = 0;
    return ++counter;
}

RunResult run_linear_static(const std::string& inp, const std::string& tag) {
    RunResult result;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("novafea_pivot_" + tag + "_" + std::to_string(temp_counter()));
    std::filesystem::create_directories(dir);
    const auto path = dir / "model.inp";
    {
        std::ofstream out(path);
        out << inp;
    }
    {
        DataContext context;
        result.parsed = AbaqusParser::parse(path.string(), context);
        if (result.parsed) {
            context.cli_output_path = (dir / "result.vtk").string();
            const auto prepared = prepare::prepare(
                context, formulation::AnalysisKind::LinearStatic);
            result.prepared = prepared.ok;
            if (!prepared.ok && !prepared.errors.empty()) {
                result.prepare_error = prepared.errors.front();
            }
            if (result.prepared) {
                std::string captured;
                {
                    LogCapture capture;
                    result.outcome = run_linearstatic_solver(context);
                    captured = capture.log.str();
                }
                result.log = std::move(captured);
            }
        }
    }
    std::filesystem::remove_all(dir);
    return result;
}

// Parses every "numerical singularity warning: node <n> dof U<c>" occurrence.
std::vector<std::pair<int, int>> singular_warning_nodes(const std::string& log) {
    std::vector<std::pair<int, int>> nodes;
    const std::string key = "numerical singularity warning: ";
    size_t pos = 0;
    while ((pos = log.find(key, pos)) != std::string::npos) {
        pos += key.size();
        int node = -1;
        int component = -1;
        if (std::sscanf(log.c_str() + pos, "node %d dof U%d", &node, &component) == 2) {
            nodes.emplace_back(node, component);
        }
    }
    return nodes;
}

bool has_pivot_warning(const std::string& log) {
    return log.find("numerical singularity warning") != std::string::npos ||
           log.find("ill-conditioning warning") != std::string::npos;
}

double max_pivot_ratio(const std::string& log) {
    const std::string key = "max ratio ";
    const size_t pos = log.find(key);
    if (pos == std::string::npos) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::stod(log.substr(pos + key.size()));
}

// Exact copy of test_case/implicit/tie/node2seg/suite/n18_warp_l_gap0 with a
// switch for the explicit POSITION TOLERANCE: with `wide_tolerance=false` the
// default tolerance binds only slave nodes 9 and 13, leaving the slave body
// free to rotate about their connecting line (the original under-constrained
// N18); with the explicit 0.1 tolerance all four slave nodes are tied.
std::string n18_input(bool wide_tolerance) {
    std::string text = R"INP(*HEADING
node2seg tie suite: n18_warp_l_gap0
*NODE
1,0,0,-1
2,0,0,0
3,1,0,-1
4,1,0,0.2
5,1,1,-1
6,1,1,0
7,0,1,-1
8,0,1,-0.2
9,0.3,0.3,0
10,0.3,0.3,0.5
11,0.7,0.3,0
12,0.7,0.3,0.5
13,0.7,0.7,0
14,0.7,0.7,0.5
15,0.3,0.7,0
16,0.3,0.7,0.5
*ELEMENT, TYPE=C3D8R
1,1,3,5,7,2,4,6,8
2,9,11,13,15,10,12,14,16
*ELSET, ELSET=EMASTER
1
*ELSET, ELSET=ESLAVE
2
*ELSET, ELSET=_SURF_SURFMASTER_S2
1
*SURFACE, NAME=SURFMASTER, TYPE=ELEMENT
_SURF_SURFMASTER_S2,S2
*NSET, NSET=_SURF_SURFSLAVE
9,11,13,15
*SURFACE, TYPE=NODE, NAME=SURFSLAVE
_SURF_SURFSLAVE
*TIE, NAME = TIE-1,POSITION TOLERANCE = 0.1,ADJUST=NO,TYPE=NODE TO SURFACE
SURFSLAVE,SURFMASTER
*NSET, NSET=NFIX
1,3,5,7
*MATERIAL, NAME=MAT-1
*ELASTIC, TYPE = ISOTROPIC
21000000,0.3
*SECTION CONTROLS, NAME = EC-1, HOURGLASS = ENHANCED, SECOND ORDER ACCURACY = YES, KINEMATIC SPLIT = AVERAGE STRAIN, ELEMENT DELETION = NO
1.0,1.0
*SOLID SECTION, ELSET=EMASTER, CONTROLS = EC-1, MATERIAL=MAT-1
,
*SOLID SECTION, ELSET=ESLAVE, CONTROLS = EC-1, MATERIAL=MAT-1
,
*STEP, NAME = Step-1, NLGEOM = NO
*STATIC
1.0,1.0
*BOUNDARY
NFIX,1,3,0.0
2,1,1,0.001
4,1,1,0.002
6,1,1,0.003
8,1,1,0.004
*OUTPUT, FIELD, VARIABLE = PRESELECT
*OUTPUT, FIELD
*ELEMENT OUTPUT
EVOL
*OUTPUT, HISTORY, VARIABLE = PRESELECT
*RESTART, WRITE, FREQUENCY = 0
*END STEP
)INP";
    if (!wide_tolerance) {
        const std::string wide = ",POSITION TOLERANCE = 0.1";
        const size_t pos = text.find(wide);
        if (pos != std::string::npos) {
            text.erase(pos, wide.size());
        }
    }
    return text;
}

// One C3D8R cube [0,1]^3 with the given boundary data lines and optional load.
std::string cube_input(const std::string& boundary, const std::string& load) {
    std::ostringstream s;
    s << "*NODE\n"
         "1,0,0,0\n2,1,0,0\n3,1,1,0\n4,0,1,0\n"
         "5,0,0,1\n6,1,0,1\n7,1,1,1\n8,0,1,1\n"
         "*ELEMENT, TYPE=C3D8R\n1,1,2,3,4,5,6,7,8\n"
         "*ELSET, ELSET=EALL\n1\n"
         "*MATERIAL, NAME=M\n*ELASTIC\n1000000,0.3\n"
         "*SOLID SECTION, ELSET=EALL, MATERIAL=M\n"
         "*STEP\n*STATIC\n1,1\n"
      << boundary << load << "*END STEP\n";
    return s.str();
}

// 4x1x1 C3D8R cantilever along x; the first two elements use E_left, the last
// two E_right; x=0 face fixed and a z load on the x=4 tip.
std::string beam_input(double e_left, double e_right) {
    std::ostringstream s;
    s << "*NODE\n";
    auto node = [](int i, int j, int k) { return i * 4 + j * 2 + k + 1; };
    for (int i = 0; i <= 4; ++i) {
        for (int j = 0; j <= 1; ++j) {
            for (int k = 0; k <= 1; ++k) {
                s << node(i, j, k) << ',' << i << ',' << j << ',' << k << '\n';
            }
        }
    }
    s << "*ELEMENT, TYPE=C3D8R\n";
    int element = 0;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 1; ++j) {
            for (int k = 0; k < 1; ++k) {
                ++element;
                s << element << ','
                  << node(i, j, k) << ',' << node(i + 1, j, k) << ','
                  << node(i + 1, j + 1, k) << ',' << node(i, j + 1, k) << ','
                  << node(i, j, k + 1) << ',' << node(i + 1, j, k + 1) << ','
                  << node(i + 1, j + 1, k + 1) << ',' << node(i, j + 1, k + 1)
                  << '\n';
            }
        }
    }
    s << "*ELSET, ELSET=E1\n1,2\n*ELSET, ELSET=E2\n3,4\n"
         "*MATERIAL, NAME=M1\n*ELASTIC\n"
      << e_left << ",0.3\n"
         "*MATERIAL, NAME=M2\n*ELASTIC\n"
      << e_right << ",0.3\n"
         "*SOLID SECTION, ELSET=E1, MATERIAL=M1\n"
         "*SOLID SECTION, ELSET=E2, MATERIAL=M2\n"
         "*STEP\n*STATIC\n1,1\n*BOUNDARY\n";
    for (int nid = 1; nid <= 8; ++nid) {
        s << nid << ",1,3,0\n";
    }
    s << "*CLOAD\n";
    for (int j = 0; j <= 1; ++j) {
        for (int k = 0; k <= 1; ++k) {
            s << node(4, j, k) << ",3,100\n";
        }
    }
    s << "*END STEP\n";
    return s.str();
}

Eigen::SparseMatrix<double> to_sparse(const Eigen::MatrixXd& dense) {
    return dense.sparseView();
}

}  // namespace

// ---------------------------------------------------------------------------
// Pivot check core
// ---------------------------------------------------------------------------

TEST(LdltPivotDiagnostics, ThresholdBandsAndRatioDefinition) {
    const double diag = 4.0;
    // Well below the ill-conditioning threshold: no finding.
    {
        const double d = diag / 9.9e9;
        const auto report = solve::check_ldlt_pivots(1, &d, nullptr, &diag);
        ASSERT_TRUE(report.available);
        EXPECT_TRUE(report.findings.empty());
        EXPECT_NEAR(report.max_ratio, 9.9e9, 9.9e9 * 1e-12);
    }
    // [1e10, 1e12): ill-conditioning warning.
    {
        const double d = diag / 1.01e10;
        const int to_dof = 7;
        const auto report = solve::check_ldlt_pivots(1, &d, nullptr, &diag, &to_dof);
        ASSERT_TRUE(report.available);
        ASSERT_EQ(report.findings.size(), 1u);
        EXPECT_TRUE(report.has_ill_conditioned());
        EXPECT_FALSE(report.has_singular());
        EXPECT_EQ(report.findings[0].severity, solve::PivotSeverity::IllConditioned);
        EXPECT_EQ(report.findings[0].anomaly, solve::PivotAnomaly::Ratio);
        EXPECT_EQ(report.findings[0].global_dof, 7);
        EXPECT_DOUBLE_EQ(report.findings[0].ratio, std::abs(diag) / std::abs(d));
    }
    // >= 1e12: numerical singularity warning.
    {
        const double d = diag / 1.01e12;
        const auto report = solve::check_ldlt_pivots(1, &d, nullptr, &diag);
        ASSERT_TRUE(report.available);
        ASSERT_EQ(report.findings.size(), 1u);
        EXPECT_TRUE(report.has_singular());
        EXPECT_EQ(report.findings[0].severity, solve::PivotSeverity::Singular);
    }
}

TEST(LdltPivotDiagnostics, ZeroAndNonFinitePivotsAreSeparateWithoutDivision) {
    const double one = 1.0;
    // Zero pivot with nonzero original diagonal: ratio is +inf, no division.
    {
        const double d = 0.0;
        const double diag = 4.0;
        const auto report = solve::check_ldlt_pivots(1, &d, nullptr, &diag);
        ASSERT_EQ(report.findings.size(), 1u);
        EXPECT_EQ(report.findings[0].anomaly, solve::PivotAnomaly::ZeroPivot);
        EXPECT_EQ(report.findings[0].severity, solve::PivotSeverity::Singular);
        EXPECT_TRUE(std::isinf(report.findings[0].ratio));
        EXPECT_GT(report.findings[0].ratio, 0.0);
    }
    // Zero pivot and zero original diagonal: NaN ratio, still flagged.
    {
        const double d = 0.0;
        const double diag = 0.0;
        const auto report = solve::check_ldlt_pivots(1, &d, nullptr, &diag);
        ASSERT_EQ(report.findings.size(), 1u);
        EXPECT_EQ(report.findings[0].anomaly, solve::PivotAnomaly::ZeroPivot);
        EXPECT_TRUE(std::isnan(report.findings[0].ratio));
    }
    // Non-finite pivot.
    {
        const double d = std::numeric_limits<double>::infinity();
        const auto report = solve::check_ldlt_pivots(1, &d, nullptr, &one);
        ASSERT_EQ(report.findings.size(), 1u);
        EXPECT_EQ(report.findings[0].anomaly, solve::PivotAnomaly::NonFinitePivot);
        EXPECT_TRUE(std::isnan(report.findings[0].ratio));
        EXPECT_TRUE(report.has_singular());
    }
    // Non-finite original diagonal.
    {
        const double diag = std::numeric_limits<double>::quiet_NaN();
        const auto report = solve::check_ldlt_pivots(1, &one, nullptr, &diag);
        ASSERT_EQ(report.findings.size(), 1u);
        EXPECT_EQ(report.findings[0].anomaly,
                  solve::PivotAnomaly::NonFiniteOriginalDiagonal);
        EXPECT_TRUE(report.has_singular());
    }
    // Zero original diagonal with a finite nonzero pivot: ratio 0, no finding.
    {
        const double zero = 0.0;
        const auto report = solve::check_ldlt_pivots(1, &one, nullptr, &zero);
        ASSERT_TRUE(report.available);
        EXPECT_TRUE(report.findings.empty());
    }
}

TEST(LdltPivotDiagnostics, FailedFactorizationIsNotRead) {
    Eigen::SparseMatrix<double> singular(2, 2);
    singular.insert(0, 0) = 1.0;
    singular.insert(0, 1) = 1.0;
    singular.insert(1, 0) = 1.0;
    singular.insert(1, 1) = 1.0;
    singular.makeCompressed();

    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower,
                         Eigen::NaturalOrdering<int>>
        ldlt;
    ldlt.compute(singular);
    ASSERT_NE(ldlt.info(), Eigen::Success);

    const auto report = solve::check_ldlt_pivots(ldlt, singular, nullptr);
    EXPECT_FALSE(report.available);
    EXPECT_TRUE(report.findings.empty());
}

TEST(LdltPivotDiagnostics, PermutationRestoresOriginalEquationAndDof) {
    Eigen::SparseMatrix<double> a(2, 2);
    a.insert(0, 0) = 1.0;
    a.insert(0, 1) = 1.0;
    a.insert(1, 0) = 1.0;
    a.insert(1, 1) = 1.0 + 1.0e-13;
    a.makeCompressed();

    // Natural ordering: the second equation is the one whose pivot collapses.
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower,
                         Eigen::NaturalOrdering<int>>
        natural;
    natural.compute(a);
    ASSERT_EQ(natural.info(), Eigen::Success);
    const int equation_to_dof[2] = {10, 20};
    const auto report = solve::check_ldlt_pivots(natural, a, equation_to_dof);
    ASSERT_TRUE(report.available);
    ASSERT_TRUE(report.has_singular());
    ASSERT_EQ(report.findings.size(), 1u);
    const auto& finding = report.findings[0];
    EXPECT_EQ(finding.equation, 1);
    EXPECT_EQ(finding.global_dof, 20);
    EXPECT_DOUBLE_EQ(finding.original_diag, a.coeff(1, 1));
    EXPECT_DOUBLE_EQ(finding.pivot, natural.vectorD()[1]);
    EXPECT_EQ(report.max_ratio_equation, 1);

    // Default AMD ordering: verify the reported equation is the inverse of the
    // decomposition permutation and that the dof mapping is taken at that
    // original equation index, independent of the ordering Eigen picked.
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> amd;
    amd.compute(a);
    ASSERT_EQ(amd.info(), Eigen::Success);
    const auto amd_report = solve::check_ldlt_pivots(amd, a, equation_to_dof);
    ASSERT_TRUE(amd_report.available);
    ASSERT_TRUE(amd_report.has_singular());
    const auto& inverse_permutation = amd.permutationPinv();
    const Eigen::VectorXd d = amd.vectorD();
    for (const auto& f : amd_report.findings) {
        ASSERT_GE(f.equation, 0);
        ASSERT_LT(f.equation, 2);
        EXPECT_EQ(f.global_dof, equation_to_dof[f.equation]);
        EXPECT_DOUBLE_EQ(f.original_diag, a.coeff(f.equation, f.equation));
        bool found_position = false;
        for (int k = 0; k < 2; ++k) {
            if (inverse_permutation.indices()[k] == f.equation) {
                found_position = true;
                EXPECT_DOUBLE_EQ(f.pivot, d[k]);
                EXPECT_NEAR(f.ratio,
                            std::abs(a.coeff(f.equation, f.equation)) / std::abs(d[k]),
                            1e-12 * f.ratio);
            }
        }
        EXPECT_TRUE(found_position);
    }
}

namespace {

// Ordering whose inverse permutation is the 3-cycle [1, 2, 0]: permuted
// position k holds original equation permutation[k].  Two equations could not
// distinguish a permutation from its inverse; a 3-cycle can.
struct ThreeCycleOrdering {
    template <typename MatrixType, typename PermutationType>
    void operator()(const MatrixType&, PermutationType& permutation) const {
        permutation.resize(3);
        permutation.indices() << 1, 2, 0;
    }
};

}  // namespace

TEST(LdltPivotDiagnostics, ThreeCyclePermutationUsesInverseMapping) {
    // Original order 0, 1, 2; permuted order holds original equations 1, 2, 0.
    // Equations 0 and 1 are nearly dependent: after eliminating original 1
    // (first pivot), original 0 has a tiny pivot D[2], so its ratio A(0,0)/D[2]
    // is ~1e13 while the wrong inverse mapping would read original 1's small
    // diagonal (~1) and report a ratio ~1e7, suppressing the warning.
    const double a00 = 1.0e6;
    const double a11 = 1.0 + 1.0e-13;
    const double coupling = 1.0e3;
    Eigen::SparseMatrix<double> matrix(3, 3);
    matrix.insert(0, 0) = a00;
    matrix.insert(0, 1) = coupling;
    matrix.insert(1, 0) = coupling;
    matrix.insert(1, 1) = a11;
    matrix.insert(2, 2) = 7.0;
    matrix.makeCompressed();

    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower,
                         ThreeCycleOrdering>
        ldlt;
    ldlt.compute(matrix);
    ASSERT_EQ(ldlt.info(), Eigen::Success);
    ASSERT_EQ(ldlt.permutationPinv().size(), 3);
    ASSERT_EQ(ldlt.permutationPinv().indices()[0], 1);
    ASSERT_EQ(ldlt.permutationPinv().indices()[1], 2);
    ASSERT_EQ(ldlt.permutationPinv().indices()[2], 0);

    const int equation_to_dof[3] = {100, 200, 300};
    const auto report = solve::check_ldlt_pivots(ldlt, matrix, equation_to_dof);
    ASSERT_TRUE(report.available);
    ASSERT_TRUE(report.has_singular());
    ASSERT_EQ(report.findings.size(), 1u);
    const auto& finding = report.findings[0];
    EXPECT_EQ(finding.equation, 0);
    EXPECT_EQ(finding.global_dof, 100);
    EXPECT_DOUBLE_EQ(finding.original_diag, a00);
    EXPECT_DOUBLE_EQ(finding.pivot, ldlt.vectorD()[2]);
    EXPECT_NEAR(finding.ratio, a00 / ldlt.vectorD()[2],
                1e-9 * (a00 / ldlt.vectorD()[2]));
    EXPECT_EQ(report.max_ratio_equation, 0);
}

// ---------------------------------------------------------------------------
// Tie elimination: retained equation -> global dof mapping
// ---------------------------------------------------------------------------

TEST(TieEliminationPivotDiagnostic, ReportsRetainedDofMapping) {
    constexpr int ndof = 6;
    // Prescribed: 0, 1. Tie row: 4 = 0.5*2 + 0.5*3. Retained: 2, 3, 5.
    const std::vector<int> prescribed = {0, 1};
    std::vector<tiemortar::TieRow> rows = {{4, {{2, 0.5}, {3, 0.5}}}};
    tiemortar::TieEliminationTransform transform;
    ASSERT_TRUE(transform.init(ndof, rows, prescribed));
    const std::vector<int> retained = transform.retained_to_dof();
    ASSERT_EQ(retained, (std::vector<int>{2, 3, 5}));

    // Near-dependent block on retained dofs 2 and 3; dof 5 is independent.
    Eigen::MatrixXd dense = Eigen::MatrixXd::Zero(ndof, ndof);
    dense(0, 0) = 1.0;
    dense(1, 1) = 1.0;
    dense(4, 4) = 1.0;
    dense(2, 2) = 1.0;
    dense(2, 3) = 1.0;
    dense(3, 2) = 1.0;
    dense(3, 3) = 1.0 + 1.0e-13;
    dense(5, 5) = 1.0;
    const Eigen::SparseMatrix<double> k_full = to_sparse(dense);
    const Eigen::SparseMatrix<double, Eigen::RowMajor> k_row = k_full;
    const Eigen::VectorXd f = Eigen::VectorXd::Zero(ndof);
    const Eigen::VectorXd prescribed_values = Eigen::VectorXd::Zero(2);

    Eigen::VectorXd u;
    solve::PivotReport report;
    ASSERT_TRUE(tiemortar::solve_with_tie_elimination(
        k_row, f, rows, prescribed, prescribed_values, u, &report));
    ASSERT_TRUE(report.available);
    ASSERT_TRUE(report.has_singular());
    ASSERT_FALSE(report.findings.empty());
    // The check runs on the reduced matrix K' = T^T K T handed to the solver.
    const Eigen::SparseMatrix<double> k_reduced = transform.apply_tangent(k_row);
    for (const auto& finding : report.findings) {
        ASSERT_GE(finding.equation, 0);
        ASSERT_LT(finding.equation, static_cast<int>(retained.size()));
        EXPECT_EQ(retained[static_cast<size_t>(finding.equation)],
                  finding.global_dof);
        EXPECT_TRUE(finding.global_dof == 2 || finding.global_dof == 3)
            << finding.global_dof;
        EXPECT_NEAR(finding.original_diag,
                    k_reduced.coeff(finding.equation, finding.equation),
                    1e-15 * std::abs(finding.original_diag));
    }
}

// ---------------------------------------------------------------------------
// Model-level coverage through the linear static runner
// ---------------------------------------------------------------------------

TEST(LinearStaticPivotDiagnostic, UnderConstrainedN18WarnsAndFixedN18IsClean) {
    // Original under-constrained N18: only slave nodes 9 and 13 are tied, so
    // the slave body can rotate about the 9-13 line at zero energy.
    const RunResult under = run_linear_static(n18_input(false), "n18_under");
    ASSERT_TRUE(under.parsed);
    ASSERT_TRUE(under.prepared) << under.prepare_error;
    ASSERT_TRUE(under.outcome.ok) << under.outcome.error;
    EXPECT_NE(under.log.find("numerical singularity warning"),
              std::string::npos)
        << under.log;
    const auto warnings = singular_warning_nodes(under.log);
    ASSERT_FALSE(warnings.empty()) << under.log;
    // The only null mode is a rotation of slave nodes 10, 11, 12, 14, 15, 16
    // about the tied diagonal 9-13; the reported equation must belong to that
    // support regardless of the ordering Eigen picked.
    const auto in_support = [](int node) {
        return node == 10 || node == 11 || node == 12 || node == 14 ||
               node == 15 || node == 16;
    };
    for (const auto& [node, component] : warnings) {
        EXPECT_TRUE(in_support(node)) << "node " << node;
        EXPECT_GE(component, 1);
        EXPECT_LE(component, 3);
    }

    // Same model with POSITION TOLERANCE=0.1: all four slave nodes tied.
    const RunResult fixed = run_linear_static(n18_input(true), "n18_fixed");
    ASSERT_TRUE(fixed.parsed);
    ASSERT_TRUE(fixed.prepared) << fixed.prepare_error;
    ASSERT_TRUE(fixed.outcome.ok) << fixed.outcome.error;
    EXPECT_FALSE(has_pivot_warning(fixed.log)) << fixed.log;
    EXPECT_LT(max_pivot_ratio(fixed.log), solve::kPivotIllConditionedRatio)
        << fixed.log;
}

TEST(LinearStaticPivotDiagnostic, FreeSolidAndMissingRotationWarn) {
    // Completely free cube: six rigid modes.
    const RunResult free = run_linear_static(
        cube_input("", "*CLOAD\n7,3,100\n"), "free_solid");
    ASSERT_TRUE(free.parsed);
    ASSERT_TRUE(free.prepared) << free.prepare_error;
    ASSERT_TRUE(free.outcome.ok) << free.outcome.error;
    EXPECT_NE(free.log.find("numerical singularity warning"), std::string::npos)
        << free.log;
    const auto free_warnings = singular_warning_nodes(free.log);
    EXPECT_GE(free_warnings.size(), 1u) << free.log;
    for (const auto& [node, component] : free_warnings) {
        EXPECT_GE(node, 1);
        EXPECT_LE(node, 8);
        EXPECT_GE(component, 1);
        EXPECT_LE(component, 3);
    }

    // Nodes 1 and 2 fixed: rotation about their shared x-parallel edge is the
    // single missing rotation constraint; free nodes 3..8 support that mode.
    const RunResult one_rotation = run_linear_static(
        cube_input("*BOUNDARY\n1,1,3,0\n2,1,3,0\n", "*CLOAD\n7,3,100\n"),
        "one_missing_rotation");
    ASSERT_TRUE(one_rotation.parsed);
    ASSERT_TRUE(one_rotation.prepared) << one_rotation.prepare_error;
    ASSERT_TRUE(one_rotation.outcome.ok) << one_rotation.outcome.error;
    EXPECT_NE(one_rotation.log.find("numerical singularity warning"),
              std::string::npos)
        << one_rotation.log;
    const auto warnings = singular_warning_nodes(one_rotation.log);
    ASSERT_FALSE(warnings.empty()) << one_rotation.log;
    for (const auto& [node, component] : warnings) {
        EXPECT_GE(node, 3);
        EXPECT_LE(node, 8);
        EXPECT_GE(component, 1);
        EXPECT_LE(component, 3);
    }
}

TEST(LinearStaticPivotDiagnostic, IsolatedDofFailsTheAnalysis) {
    std::string boundary = "*BOUNDARY\n";
    for (int n = 1; n <= 8; ++n) {
        boundary += std::to_string(n) + ",1,3,0\n";
    }
    std::string inp = cube_input(boundary, "*CLOAD\n9,1,1.0\n");
    // Add an isolated node 9 not referenced by any element.
    const std::string node_line = "9,5,5,5\n";
    const size_t nodes_end = inp.find("*ELEMENT");
    inp.insert(nodes_end, node_line);

    const RunResult isolated = run_linear_static(inp, "isolated_dof");
    ASSERT_TRUE(isolated.parsed);
    ASSERT_TRUE(isolated.prepared) << isolated.prepare_error;
    // Zero pivot: LDLT fails, the SparseLU fallback also fails, and the
    // analysis reaches the caller as a failure instead of a zero answer.
    EXPECT_FALSE(isolated.outcome.ok);
    EXPECT_NE(isolated.log.find("SimplicialLDLT failed"), std::string::npos)
        << isolated.log;
    EXPECT_NE(isolated.log.find("Failed to solve the linear system"),
              std::string::npos)
        << isolated.log;
    EXPECT_NE(isolated.outcome.error.find("failed to solve"), std::string::npos)
        << isolated.outcome.error;
}

TEST(LinearStaticPivotDiagnostic, CantileverAndStiffnessRatioHaveNoFalsePositive) {
    // Normal cantilever: measured max ratio ~14 (far below 1e10).
    const RunResult cantilever =
        run_linear_static(beam_input(2.1e6, 2.1e6), "cantilever");
    ASSERT_TRUE(cantilever.parsed);
    ASSERT_TRUE(cantilever.prepared) << cantilever.prepare_error;
    ASSERT_TRUE(cantilever.outcome.ok) << cantilever.outcome.error;
    EXPECT_FALSE(has_pivot_warning(cantilever.log)) << cantilever.log;
    const double cantilever_ratio = max_pivot_ratio(cantilever.log);
    ASSERT_FALSE(std::isnan(cantilever_ratio)) << cantilever.log;
    EXPECT_LT(cantilever_ratio, 1.0e2) << cantilever.log;

    // Fully constrained model with an 1e8 stiffness ratio across the beam:
    // measured max ratio ~9.9e7, still below the 1e10 warning threshold.
    const RunResult stiff =
        run_linear_static(beam_input(2.1e6, 2.1e14), "stiffness_ratio");
    ASSERT_TRUE(stiff.parsed);
    ASSERT_TRUE(stiff.prepared) << stiff.prepare_error;
    ASSERT_TRUE(stiff.outcome.ok) << stiff.outcome.error;
    EXPECT_FALSE(has_pivot_warning(stiff.log)) << stiff.log;
    const double stiff_ratio = max_pivot_ratio(stiff.log);
    ASSERT_FALSE(std::isnan(stiff_ratio)) << stiff.log;
    EXPECT_LT(stiff_ratio, solve::kPivotIllConditionedRatio) << stiff.log;
}
