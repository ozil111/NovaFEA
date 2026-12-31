/**
 * NovaFEA batch solver entry point.
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 *
 * Two modes:
 *   - Batch mode   (-i): parse -> solve -> export results
 *   - Script mode  (-s): model-preparation commands only
 *     (import / save / export_abaqus / json_apply / info).
 *     Interactive editing and Simdroid workflows live in novafea_pre.
 */
#include <spdlog/spdlog.h>
#include "spdlog/sinks/basic_file_sink.h"
#include "spdlog/sinks/stdout_color_sinks.h"
#include "AnalysisOutcome.h"             // Shared failure channel of the analysis runners
#include "parser_json/JsonParser.h"       // JSON parser
#include "parser_abaqus/AbaqusParser.h"   // Abaqus .inp parser
#include "exporter_json/JsonExporter.h"
#include "exporter_abaqus/AbaqusExporter.h"
#include "DataContext.h"                  // Introduce ECS data center
#include "components/mesh_components.h"   // Introduce component definitions
#include "components/analysis_component.h"
#include "output/VtkExporter.h"           // Legacy VTK result output
#include "output/CsvExporter.h"           // CSV result output (Abaqus format)
#include "output/ElementResults.h"        // Shared element result extraction
#include "explicit_runner.h"              // Explicit solver logic
#include "linearstatic_runner.h"          // Linear static solver logic
#include "nonlinearstatic_runner.h"       // Nonlinear static (NLGEOM) solver logic
#include "modal_runner.h"                 // Modal (*FREQUENCY) solver logic
#include "prepare/PrepareAnalysis.h"      // Formulation binding / capability checks
#include "element/FormulationRegistry.h"  // AnalysisKind + capability definitions
#include "state/StateManager.h"           // Accepted/trial state (--explain)
#include <algorithm>
#include <exception>
#include <iostream>
#include <sstream>
#include <string>
#include <memory>
#include <optional>
#include <vector>
#include <filesystem>
#include <cstdlib>
#include <fstream>

// Function to print the startup banner
static void print_banner() {
    std::cout << R"(
    _   __                 ______  ______      _    
   / | / /___ _   ______ _/ ____/ / ____/___ _/ |   
  /  |/ / __ \ | / / __ `/ /_    / __/ / __ `/ /    
 / /|  / /_/ / |/ / /_/ / __/   / /___/ /_/ / /     
/_/ |_/\____/|___/\__,_/_/    /_____/\__,_/_/      
)" << std::endl;
    std::cout << "  NovaFEA Version: 0.0.1" << std::endl;
    std::cout << "  Author: xiaotong wang" << std::endl;
    std::cout << "  Email:  xiaotongwang98@gmail.com" << std::endl;
    std::cout << "---------------------------------------------------------" << std::endl << std::endl;
}

// Function to print help information
static void print_help() {
    std::cout << "Usage: NovaFEA_app [options]" << std::endl;
    std::cout << "Options:" << std::endl;
    std::cout << "  --input-file, -i <file>    Specify input file (.json/.jsonc/.inp)" << std::endl;
    std::cout << "  --export, -e <file>        Export preprocessed mesh (.json/.jsonc)" << std::endl;
    std::cout << "  --output, -o <file>        Result .vtk (default for static/explicit INP: beside input)" << std::endl;
    std::cout << "  --output-csv <prefix>      Output CSV results with given prefix (<prefix>_disp.csv, <prefix>_elements.csv)" << std::endl;
    std::cout << "  --explain                  Print the prepared discrete problem (formulations, materials, constraints, contacts, loads) and exit" << std::endl;
    std::cout << "  --output-file <file>       [deprecated] Alias for --export (.json/.jsonc)" << std::endl;
    std::cout << "  --log-level, -l <level>    Set log level (trace, debug, info, warn, error, critical)" << std::endl;
    std::cout << "  --log-directory, -d <path> Set log file path" << std::endl;
    std::cout << "  --script, -s <file>        Run model-prep commands from a script file (import/save/export_abaqus/json_apply/info)" << std::endl;
    std::cout << "  --help, -h                 Show this help message" << std::endl;
    std::cout << std::endl;
    std::cout << "Supported Input Formats:" << std::endl;
    std::cout << "  .json  - JSON format (recommended)" << std::endl;
    std::cout << "  .jsonc - JSON with comments (recommended)" << std::endl;
    std::cout << "  .inp   - Abaqus input format" << std::endl;
    std::cout << std::endl;
    std::cout << "Examples:" << std::endl;
    std::cout << "  NovaFEA_app --input-file case/model.jsonc --export case/output.jsonc" << std::endl;
    std::cout << "  NovaFEA_app --input-file case/model.jsonc --output case/result.vtk" << std::endl;
}

namespace {

std::string trim_str(const std::string& s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

// ---------------------------------------------------------------------
// Minimal solver-side script commands (model preparation only).
// Message strings mirror the interactive command handlers so that log
// based expectations keep working.
// ---------------------------------------------------------------------

bool script_import(DataContext& data, bool& mesh_loaded, const std::string& file_path) {
    if (!std::filesystem::exists(file_path)) {
        spdlog::error("File does not exist: {}", file_path);
        return false;
    }
    data.clear();
    spdlog::info("Importing mesh from: {}", file_path);

    std::filesystem::path path(file_path);
    std::string extension = path.extension().string();
    bool parse_success = false;

    if (extension == ".json" || extension == ".jsonc") {
        spdlog::info("Detected JSON format, using JsonParser...");
        parse_success = JsonParser::parse(file_path, data);
    } else if (extension == ".inp") {
        spdlog::info("Detected Abaqus .inp format, using AbaqusParser...");
        parse_success = AbaqusParser::parse(file_path, data);
    } else {
        spdlog::error("Unsupported file format: {}. Supported: .json, .jsonc, .inp", extension);
        return false;
    }

    if (parse_success) {
        mesh_loaded = true;
        auto node_count = data.registry.view<Component::Position>().size();
        auto element_count = data.registry.view<Component::Connectivity>().size();
        spdlog::info("Successfully imported mesh. {} nodes, {} elements.", node_count, element_count);
    } else {
        spdlog::error("Failed to import mesh from: {}", file_path);
    }
    return parse_success;
}

bool script_json_apply(DataContext& data, bool& mesh_loaded, const std::string& file_path) {
    if (!std::filesystem::exists(file_path)) {
        spdlog::error("File does not exist: {}", file_path);
        return false;
    }
    std::filesystem::path path(file_path);
    std::string ext = path.extension().string();
    if (ext != ".json" && ext != ".jsonc") {
        spdlog::error("json_apply expects .json or .jsonc, got: {}", ext);
        return false;
    }
    spdlog::info("Applying JSON fragment from: {}", file_path);
    if (!JsonParser::apply_fragment(file_path, data)) {
        spdlog::error("json_apply failed for: {}", file_path);
        return false;
    }
    if (!mesh_loaded) {
        mesh_loaded = data.registry.view<Component::Position>().size() > 0;
    }
    spdlog::info("json_apply completed.");
    return true;
}

bool script_save(DataContext& data, bool mesh_loaded, const std::string& file_path) {
    if (!mesh_loaded) {
        spdlog::error("No mesh loaded to save. Please 'import' a mesh first.");
        return false;
    }
    spdlog::info("Exporting mesh data to: {}", file_path);
    if (JsonExporter::save(file_path, data)) {
        spdlog::info("Successfully exported mesh data.");
        return true;
    }
    spdlog::error("Failed to export mesh data to: {}", file_path);
    return false;
}

bool script_export_abaqus(DataContext& data, bool mesh_loaded, const std::string& file_path) {
    if (!mesh_loaded) {
        spdlog::error("No mesh loaded. Please 'import' a mesh first.");
        return false;
    }
    std::filesystem::path out_path(file_path);
    if (out_path.extension().empty()) {
        out_path += ".inp";
    }
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path());
    }
    spdlog::info("Exporting Abaqus .inp to: {}", out_path.string());
    if (AbaqusExporter::save(out_path.string(), data)) {
        spdlog::info("Abaqus export successful.");
        return true;
    }
    spdlog::error("Abaqus export failed.");
    return false;
}

void script_info(DataContext& data, bool mesh_loaded) {
    if (!mesh_loaded) {
        spdlog::warn("No mesh loaded.");
        return;
    }
    auto node_count = data.registry.view<Component::Position>().size();
    auto element_count = data.registry.view<Component::Connectivity>().size();
    auto set_count = data.registry.view<Component::SetName>().size();
    spdlog::info("Mesh loaded: {} nodes, {} elements, {} sets",
                 node_count, element_count, set_count);
}

// Script files authored on Windows use '\' as path separator. POSIX treats it
// as an ordinary filename character, so such paths never resolve there;
// translate it to '/' so the same script works on every platform.
static std::string normalize_script_path(const std::string& path) {
#if defined(_WIN32)
    return path;
#else
    std::string out(path);
    std::replace(out.begin(), out.end(), '\\', '/');
    return out;
#endif
}

int run_solver_script(const std::string& script_file_path) {
    spdlog::info("Running in Script Mode.");
    spdlog::info("Executing script file: {}", script_file_path);

    DataContext data;
    bool mesh_loaded = false;

    std::ifstream script_file(script_file_path);
    if (!script_file.is_open()) {
        spdlog::error("Cannot open script file: {}", script_file_path);
        return 1;
    }

    std::string line;
    int line_num = 0;
    while (std::getline(script_file, line)) {
        ++line_num;
        // Skip blank lines and comments (lines whose first non-whitespace char is '#')
        size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        if (line[first] == '#') continue;

        spdlog::info("[script:{}]> {}", line_num, line);

        std::istringstream ss(line);
        std::string command;
        ss >> command;
        std::string rest;
        std::getline(ss, rest);
        rest = normalize_script_path(trim_str(rest));

        if (command == "quit" || command == "exit") {
            break;
        } else if (command == "import") {
            script_import(data, mesh_loaded, rest);
        } else if (command == "json_apply") {
            script_json_apply(data, mesh_loaded, rest);
        } else if (command == "save") {
            script_save(data, mesh_loaded, rest);
        } else if (command == "export_abaqus") {
            script_export_abaqus(data, mesh_loaded, rest);
        } else if (command == "info") {
            script_info(data, mesh_loaded);
        } else {
            spdlog::error("Unknown command '{}'. NovaFEA_app script mode supports: "
                          "import, json_apply, save, export_abaqus, info, quit/exit. "
                          "Model-editing commands require novafea_pre.", command);
        }
    }
    spdlog::info("Script execution finished. {} lines processed.", line_num);
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    // --- Step 1: Proceed with argument parsing and logger setup ---
    spdlog::level::level_enum log_level = spdlog::level::info;
    std::string log_file_path = "logs/NovaFEA.log";
    std::string input_file_path;
    std::string export_file_path;
    std::string output_result_path;
    std::string output_csv_prefix;
    std::string script_file_path;
    bool explain_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_help();
            return 0;
        } else if (arg == "--input-file" || arg == "-i") {
            if (i + 1 < argc) {
                input_file_path = argv[++i];

                // Validate file extension (supports .json, .jsonc, .inp —
                // same formats as script-mode "import")
                std::filesystem::path file_path(input_file_path);
                std::string extension = file_path.extension().string();
                if (extension != ".json" && extension != ".jsonc" && extension != ".inp") {
                    std::cerr << "Error: Input file must have .json, .jsonc or .inp extension" << std::endl;
                    std::cerr << "Provided file: " << input_file_path << std::endl;
                    return 1;
                }

                // Validate file existence
                if (!std::filesystem::exists(file_path)) {
                    std::cerr << "Error: Input file does not exist: " << input_file_path << std::endl;
                    return 1;
                }
            } else {
                std::cerr << "Error: --input-file requires a file path argument" << std::endl;
                return 1;
            }
        } else if (arg == "--log-level" || arg == "-l") {
            if (i + 1 < argc) {
                std::string level_str = argv[++i];
                if (level_str == "trace") {
                    log_level = spdlog::level::trace;
                } else if (level_str == "debug") {
                    log_level = spdlog::level::debug;
                } else if (level_str == "info") {
                    log_level = spdlog::level::info;
                } else if (level_str == "warn" || level_str == "warning") {
                    log_level = spdlog::level::warn;
                } else if (level_str == "error") {
                    log_level = spdlog::level::err;
                } else if (level_str == "critical") {
                    log_level = spdlog::level::critical;
                } else {
                    std::cerr << "Unknown log level: " << level_str << std::endl;
                    std::cerr << "Valid levels: trace, debug, info, warn, error, critical" << std::endl;
                    return 1;
                }
            } 
        } else if (arg == "--export" || arg == "--output-file" || arg == "-e") {
            if (i + 1 < argc) {
                export_file_path = argv[++i];

                // Validate file extension (supports .json, .jsonc)
                std::filesystem::path file_path(export_file_path);
                auto ext = file_path.extension().string();
                if (ext != ".json" && ext != ".jsonc") {
                    std::cerr << "Error: Export file must have .json or .jsonc extension" << std::endl;
                    std::cerr << "Provided file: " << export_file_path << std::endl;
                    return 1;
                }
            } else {
                std::cerr << "Error: --export/--output-file requires a file path argument" << std::endl;
                return 1;
            }
        } else if (arg == "--output" || arg == "-o") {
            if (i + 1 < argc) {
                output_result_path = argv[++i];

                // Validate file extension (supports .vtk)
                std::filesystem::path file_path(output_result_path);
                auto ext = file_path.extension().string();
                if (ext != ".vtk") {
                    std::cerr << "Error: Output file must have .vtk extension" << std::endl;
                    std::cerr << "Provided file: " << output_result_path << std::endl;
                    return 1;
                }
            } else {
                std::cerr << "Error: --output requires a file path argument" << std::endl;
                return 1;
            }
        } else if (arg == "--log-directory" || arg == "-d") {
            if (i + 1 < argc) {
                log_file_path = argv[++i];
            } else {
                std::cerr << "Error: --log-directory requires a path argument" << std::endl;
                return 1;
            }
        } else if (arg == "--script" || arg == "-s") {
            if (i + 1 < argc) {
                script_file_path = argv[++i];
            } else {
                std::cerr << "Error: --script requires a file path argument" << std::endl;
                return 1;
            }
        } else if (arg == "--output-csv") {
            if (i + 1 < argc) {
                output_csv_prefix = argv[++i];
            } else {
                std::cerr << "Error: --output-csv requires a prefix argument" << std::endl;
                return 1;
            }
        } else if (arg == "--explain") {
            explain_only = true;
        } else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            std::cerr << "Use --help or -h for usage information" << std::endl;
            return 1;
        }
    }

    // Create multiple sinks: file and console
    std::vector<spdlog::sink_ptr> sinks;
    auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>(log_file_path, true);
    sinks.push_back(file_sink);
    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    sinks.push_back(console_sink);

    // Create logger and register
    auto logger = std::make_shared<spdlog::logger>("NovaFEA", begin(sinks), end(sinks));
    logger->set_level(log_level);
    logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] %v");
    spdlog::set_default_logger(logger);

    spdlog::info("Logger initialized. Application starting...");
    spdlog::info("Log level set to: {}", spdlog::level::to_string_view(log_level));

    // --- Mode decision: script mode > batch mode ---
    if (!script_file_path.empty()) {
        int rc = run_solver_script(script_file_path);
        if (rc != 0) return rc;
    } else if (!input_file_path.empty()) {
        // Banner is meaningful in batch mode output.
        print_banner();
        spdlog::info("Running in Batch Mode.");
        spdlog::info("Processing input file: {}", input_file_path);

        DataContext data_context;

        std::filesystem::path path(input_file_path);
        std::string extension = path.extension().string();
        bool parse_success = false;

        if (extension == ".json" || extension == ".jsonc") {
            spdlog::info("Detected JSON format, using JsonParser...");
            parse_success = JsonParser::parse(input_file_path, data_context);
        } else if (extension == ".inp") {
            spdlog::info("Detected Abaqus .inp format, using AbaqusParser...");
            parse_success = AbaqusParser::parse(input_file_path, data_context);
        }

        if (parse_success) {
            // CLI output options are assigned after parsing: a full-import parse
            // calls DataContext::clear(), which would otherwise wipe them.
            data_context.cli_output_path = output_result_path;
            data_context.cli_output_csv_prefix = output_csv_prefix;

            spdlog::info("Successfully parsed input file: {}", input_file_path);

            auto node_count = data_context.registry.view<Component::Position>().size();
            auto element_count = data_context.registry.view<Component::Connectivity>().size();
            auto set_count = data_context.registry.view<Component::SetName>().size();

            spdlog::info("Total nodes loaded: {}", node_count);
            spdlog::info("Total elements loaded: {}", element_count);
            spdlog::info("Total sets loaded: {}", set_count);

            // --- Prepare the discrete problem, then run the requested analysis ---
            // Preparation binds each element to a formulation for the required
            // capabilities and rejects unsupported declarations (loads, element
            // types, analysis/material combinations) before any assembly,
            // solve or result export happens.
            const bool has_analysis =
                data_context.analysis_entity != entt::null
                && data_context.registry.valid(data_context.analysis_entity)
                && data_context.registry.all_of<Component::AnalysisType>(data_context.analysis_entity);

            if (explain_only && !has_analysis) {
                // --explain must describe something: a model without an analysis
                // definition has no discrete problem to report.
                spdlog::error("--explain requires an analysis definition; the model declares none.");
                return 1;
            }

            auto vtk_fields = VtkExporter::Fields::Configured;
            if (has_analysis) {
                const auto& analysis =
                    data_context.registry.get<Component::AnalysisType>(data_context.analysis_entity);
                const bool nlgeom =
                    data_context.registry.all_of<Component::Nlgeom>(data_context.analysis_entity)
                    && data_context.registry.get<Component::Nlgeom>(data_context.analysis_entity).value;

                formulation::AnalysisKind kind = formulation::AnalysisKind::LinearStatic;
                bool kind_ok = true;
                if (analysis.value == "explicit" ||
                    (extension == ".inp" && analysis.value == "DynamicExplicit")) {
                    kind = formulation::AnalysisKind::Explicit;
                } else if (analysis.value == "static") {
                    kind = nlgeom ? formulation::AnalysisKind::NonlinearStatic
                                  : formulation::AnalysisKind::LinearStatic;
                } else if (analysis.value == "modal") {
                    kind = formulation::AnalysisKind::Modal;
                } else {
                    // The parser records the same problem as a model error; this
                    // guard keeps the dispatch honest when a model is built
                    // through another path.
                    spdlog::error("Unsupported analysis type '{}'; supported: static, modal, explicit.",
                                  analysis.value);
                    kind_ok = false;
                }

                if (!kind_ok) {
                    return 1;
                }

                // --explain 与求解走同一条准备路径: 观察的是同一份离散问题。
                const prepare::Result prepared = prepare::prepare(data_context, kind);
                if (!prepared.ok) {
                    spdlog::error("Analysis preparation failed; no solve or result export was performed.");
                    return 1;
                }

                if (explain_only) {
                    // Readable analysis description through the normal entry:
                    // what this analysis will actually solve, traced from the
                    // input objects (docs/state.md, "可读说明").
                    const prepare::SolvePlan* plan = prepare::plan(data_context.registry);
                    std::cout << "analysis: "
                              << formulation::analysis_name(kind) << "\n";
                    std::cout << "required capabilities: "
                              << formulation::capabilities_text(
                                     formulation::required_capabilities(kind))
                              << "\n";
                    std::cout << "elements bound: "
                              << (plan == nullptr ? 0 : plan->elements.size()) << "\n";
                    if (plan != nullptr) {
                        for (const auto& line : plan->summary) {
                            std::cout << line << "\n";
                        }
                    }
                    const state::StateManager* solver_state =
                        state::StateManager::find(data_context.registry);
                    std::cout << "state: accepted time "
                              << (solver_state == nullptr
                                      ? 0.0
                                      : solver_state->accepted().time)
                              << ", increment "
                              << (solver_state == nullptr
                                      ? 0
                                      : solver_state->accepted().increment)
                              << "\n";
                    return 0;
                }

                // Select only the final snapshot. Creating an output entity here
                // would also enable periodic frames and affect step scheduling.
                if (extension == ".inp" && kind != formulation::AnalysisKind::Modal) {
                    vtk_fields = kind == formulation::AnalysisKind::Explicit
                        ? VtkExporter::Fields::ExplicitSnapshot
                        : VtkExporter::Fields::StaticSnapshot;
                    if (output_result_path.empty() && output_csv_prefix.empty() && export_file_path.empty()) {
                        output_result_path = path.replace_extension(".vtk").string();
                        data_context.cli_output_path = output_result_path;
                    }
                }

                // Every analysis procedure reports through the same failure
                // channel (system/AnalysisOutcome.h). A failed outcome aborts
                // result export and returns a nonzero exit status, so a run
                // that did not finish can never be mistaken for a successful
                // one (docs/design.md P5). Exceptions from numerical kernels
                // are caught here as the last safety net.
                const char* analysis_label = "Analysis";
                try {
                    analysis::Outcome outcome;
                    if (kind == formulation::AnalysisKind::Explicit) {
                        analysis_label = "Explicit";
                        outcome = run_explicit_solver(data_context);
                    } else if (kind == formulation::AnalysisKind::NonlinearStatic) {
                        analysis_label = "Nonlinear static";
                        outcome = run_nonlinearstatic_solver(data_context);
                    } else if (kind == formulation::AnalysisKind::LinearStatic) {
                        analysis_label = "Linear static";
                        outcome = run_linearstatic_solver(data_context);
                    } else {
                        // Linear perturbation *FREQUENCY extraction
                        analysis_label = "Modal";
                        outcome = run_modal_solver(data_context);
                    }
                    if (outcome.failed()) {
                        spdlog::error("{} analysis failed; result export aborted.",
                                      analysis_label);
                        if (!outcome.error.empty()) {
                            spdlog::error("  {}", outcome.error);
                        }
                        return 1;
                    }
                } catch (const std::exception& e) {
                    spdlog::error("{} analysis failed; result export aborted: {}",
                                  analysis_label, e.what());
                    return 1;
                }
            }

            // --- Export the mesh if an export file is specified ---
            if (!export_file_path.empty()) {
                spdlog::info("Exporting mesh data to: {}", export_file_path);
                if (JsonExporter::save(export_file_path, data_context)) {
                    spdlog::info("Successfully exported mesh data.");
                } else {
                    spdlog::error("Failed to export mesh data to: {}", export_file_path);
                    return 1;
                }
            }

            // --- Export result if an output file is specified ---
            // 终态同时写 VTK 与 CSV 时共用一次单元结果提取（output/ElementResults.h）。
            std::optional<output::ElementResultCache> shared_element_results;
            if (!output_result_path.empty() && !output_csv_prefix.empty()) {
                shared_element_results.emplace(data_context.registry);
            }
            output::ElementResultCache* element_results =
                shared_element_results ? &*shared_element_results : nullptr;

            if (!output_result_path.empty()) {
                spdlog::info("Exporting legacy VTK result to: {}", output_result_path);
                bool export_ok = VtkExporter::save(output_result_path, data_context,
                                                   data_context.output_entity, element_results, vtk_fields);
                if (export_ok) {
                    spdlog::info("Successfully exported result.");
                } else {
                    spdlog::error("Failed to export result to: {}", output_result_path);
                    return 1;
                }
            }

            // --- Export CSV result if --output-csv is specified ---
            if (!output_csv_prefix.empty()) {
                spdlog::info("Exporting CSV results with prefix: {}", output_csv_prefix);
                if (CsvExporter::save(output_csv_prefix, data_context, element_results)) {
                    spdlog::info("Successfully exported CSV results.");
                } else {
                    spdlog::error("Failed to export CSV results.");
                    return 1;
                }
            }

        } else {
            spdlog::error("Failed to parse input file: {}", input_file_path);
            return 1;
        }
    } else {
        // No mode requested: interactive/model-editing workflows live in novafea_pre.
        print_help();
        spdlog::info("Nothing to do. Interactive model editing requires novafea_pre.");
    }

    spdlog::info("Application finished successfully.");
    return 0;
}
