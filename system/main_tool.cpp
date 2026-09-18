/**
 * Simdroid auxiliary tool entry point (interactive TUI + script mode).
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. 
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 *
 * The batch solver lives in NovaFEA_app (main_novafea.cpp); this tool covers
 * model inspection, Part graph analysis, part deletion, connection-preserving
 * remesh and Simdroid blueprint round-trip export.
 */
#include <spdlog/spdlog.h>
#include "spdlog/sinks/basic_file_sink.h"
#include "spdlog/sinks/stdout_color_sinks.h"
#include "DataContext.h"                  // Introduce ECS data center
#include "AppSession.h"                   // Introduce session state machine
#include "tui/ComponentTUI.h"
#include "CommandProcessor.h"
#include <iostream>
#include <string>
#include <memory>
#include <vector>
#include <filesystem>
#include <cstdlib>
#include <fstream>

// Function to print help information
static void print_tool_help() {
    std::cout << "Usage: simdroid_tool [options]" << std::endl;
    std::cout << "Simdroid model inspection / editing tool." << std::endl;
    std::cout << "Options:" << std::endl;
    std::cout << "  --script, -s <file>        Run commands from a script file (one per line, '#' for comments)" << std::endl;
    std::cout << "  --log-level, -l <level>    Set log level (trace, debug, info, warn, error, critical)" << std::endl;
    std::cout << "  --log-directory, -d <path> Set log file path" << std::endl;
    std::cout << "  --help, -h                 Show this help message" << std::endl;
    std::cout << std::endl;
    std::cout << "Without arguments the interactive TUI is started." << std::endl;
    std::cout << "Batch solving requires NovaFEA_app (-i <input.jsonc>)." << std::endl;
}

int main(int argc, char* argv[]) {
    // --- Step 1: Proceed with argument parsing and logger setup ---
    spdlog::level::level_enum log_level = spdlog::level::info;
    std::string log_file_path = "logs/NovaFEA.log";
    std::string script_file_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_tool_help();
            return 0;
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
        } else if (arg == "--input-file" || arg == "-i" || arg == "--output" || arg == "-o"
                || arg == "--output-csv" || arg == "--export" || arg == "-e") {
            std::cerr << "Error: " << arg << " belongs to the batch solver (NovaFEA_app), not simdroid_tool" << std::endl;
            return 1;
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

    // --- Mode decision: script mode > interactive mode ---
    if (!script_file_path.empty()) {
        // --- SCRIPT MODE EXECUTION ---
        spdlog::info("Running in Script Mode.");
        spdlog::info("Executing script file: {}", script_file_path);

        AppSession session;
        std::ifstream script_file(script_file_path);
        if (!script_file.is_open()) {
            spdlog::error("Cannot open script file: {}", script_file_path);
            return 1;
        }

        std::string line;
        int line_num = 0;
        while (session.is_running && std::getline(script_file, line)) {
            ++line_num;
            // Skip blank lines and comments (lines whose first non-whitespace char is '#')
            size_t first = line.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) continue;
            if (line[first] == '#') continue;

            spdlog::info("[script:{}]> {}", line_num, line);
            process_command(line, session);
        }
        spdlog::info("Script execution finished. {} lines processed.", line_num);
    } else {
        // In interactive mode we start the FTXUI TUI.
        // --- INTERACTIVE MODE EXECUTION ---
        tui::install_tui_log_sink();
        spdlog::info("No script file specified. Running in Interactive Mode.");

        AppSession session;
        tui::run_app_tui(session);
    }

    spdlog::info("Application finished successfully.");
    return 0;
}
