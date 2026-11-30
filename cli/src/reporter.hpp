#pragma once

#include "logger.hpp"
#include "types.hpp"
#include <string>
#include <vector>

namespace llama_opt {

struct ReportArtifacts {
    std::string report_dir;
    std::string json_path;
    std::string yaml_path;
    std::string markdown_path;
    std::string script_path;
    std::string checkpoint_path;
    std::string log_path;
    const ProbeResult* best_probe = nullptr;
};

const ProbeResult* select_best_probe(const std::vector<ProbeResult>& results);

std::string allocate_report_dir(const CliOptions& opts,
                                const AppConfig& app_cfg,
                                Logger& logger);

bool write_checkpoint_json(const std::string& report_dir,
                           const CliOptions& opts,
                           const std::vector<ProbeResult>& results,
                           double total_elapsed_sec,
                           const std::string& run_status,
                           int total_steps);

ReportArtifacts write_report_bundle(const CliOptions& opts,
                                    const HardwareProfile& hw,
                                    const GgufMetadata& gguf,
                                    const ServerCapabilities& caps,
                                    const AppConfig& app_cfg,
                                    const std::vector<ProbeResult>& results,
                                    double total_elapsed_sec,
                                    Logger& logger,
                                    const std::string& run_status = "completed",
                                    int total_planned_steps = 0);

} // namespace llama_opt
