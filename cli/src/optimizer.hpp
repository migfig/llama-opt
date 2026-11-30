#pragma once

#include "logger.hpp"
#include "types.hpp"
#include <functional>
#include <string>
#include <vector>

namespace llama_opt {

ModelRegime classify_model_regime(const HardwareProfile& hw,
                                  const GgufMetadata& gguf,
                                  int ctx_size,
                                  const AppConfig& app_cfg);

std::string regime_to_string(ModelRegime regime);

ServerCapabilities parse_server_capabilities_from_help(const std::string& help_text);

ServerCapabilities discover_server_capabilities(const std::string& llama_server_bin,
                                                bool dry_run,
                                                Logger& logger);

std::string canonical_server_arg_key(const std::string& flag);

std::vector<LlamaServerConfig> build_candidate_matrix(const CliOptions& opts,
                                                      const HardwareProfile& hw,
                                                      const GgufMetadata& gguf,
                                                      const ServerCapabilities& caps,
                                                      const AppConfig& app_cfg,
                                                      Logger& logger);

std::vector<std::string> build_llama_server_args(const LlamaServerConfig& cfg,
                                                 const CliOptions& opts,
                                                 const ServerCapabilities& caps,
                                                 bool include_runtime_bind = true);

double compute_efficiency_score(const ProbeResult& res,
                                OptimizationGoal goal,
                                const AppConfig& app_cfg);

using StepProgressSaveFn = std::function<void(const std::vector<ProbeResult>& results,
                                              double total_elapsed_sec,
                                              const std::string& run_status,
                                              int total_steps)>;

std::vector<ProbeResult> run_optimization_pipeline(const CliOptions& opts,
                                                   const HardwareProfile& hw,
                                                   const GgufMetadata& gguf,
                                                   const ServerCapabilities& caps,
                                                   const AppConfig& app_cfg,
                                                   Logger& logger,
                                                   const CheckpointData* checkpoint = nullptr,
                                                   const StepProgressSaveFn& on_step_saved = nullptr,
                                                   const std::function<bool()>& should_stop = nullptr);

} // namespace llama_opt
