#pragma once

#include "logger.hpp"
#include "types.hpp"
#include <string>

namespace llama_opt {

AppConfig load_app_config(const std::string& explicit_path,
                          const std::string& argv0,
                          Logger& logger);

AppConfig parse_app_config_json(const std::string& json_text,
                                const std::string& source_path = "");

CheckpointData parse_checkpoint_json(const std::string& json_text,
                                     const std::string& report_dir = "");

CheckpointData load_checkpoint_json(const std::string& report_dir_or_file,
                                    Logger& logger);

} // namespace llama_opt
