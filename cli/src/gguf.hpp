#pragma once

#include "logger.hpp"
#include "types.hpp"
#include <string>

namespace llama_opt {

GgufMetadata inspect_gguf(const std::string& model_path,
                          bool dry_run,
                          const AppConfig& app_cfg,
                          Logger& logger);

ModelAuxiliaries discover_model_auxiliaries(const std::string& model_path,
                                            const GgufMetadata& base_meta,
                                            bool dry_run,
                                            const AppConfig& app_cfg,
                                            Logger& logger);

std::string scan_models_directory_json(const std::string& dir_path,
                                       const AppConfig& app_cfg,
                                       Logger& logger);

} // namespace llama_opt
