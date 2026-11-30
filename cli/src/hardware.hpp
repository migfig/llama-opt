#pragma once

#include "logger.hpp"
#include "types.hpp"
#include <string>

namespace llama_opt {

HardwareProfile discover_hardware(const AppConfig& cfg, Logger& logger);

std::string format_hardware_summary(const HardwareProfile& hw);

} // namespace llama_opt
