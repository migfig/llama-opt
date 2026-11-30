#pragma once

#include "logger.hpp"
#include "types.hpp"
#include <functional>
#include <string>
#include <vector>

namespace llama_opt {

struct CodeEvalTask {
    std::string id;
    std::string title;
    std::string language;
    std::string required_export;
    std::string system_prompt;
    std::string prompt;
    std::string unit_test_harness;
    int total_assertions = 0;
    double max_points = 45.0;
    std::string dry_run_reference_code;
};

using TaskProgressCallback = std::function<void(int completed_tasks, int total_tasks, const std::string& task_id)>;

std::vector<CodeEvalTask> get_code_eval_suite();

std::string extract_code_block(const std::string& llm_output);

UnitTestResult verify_generated_code(const CodeEvalTask& task,
                                     const std::string& generated_code,
                                     Logger& logger);

std::vector<UnitTestResult> run_live_evaluation(const std::string& host,
                                                int port,
                                                const LlamaServerConfig& cfg,
                                                const ServerCapabilities& caps,
                                                int timeout_sec,
                                                const AppConfig& app_cfg,
                                                Logger& logger,
                                                const TaskProgressCallback& on_task_done = nullptr);

std::vector<UnitTestResult> run_dry_evaluation(const LlamaServerConfig& cfg,
                                               const HardwareProfile& hw,
                                               const GgufMetadata& gguf,
                                               Logger& logger,
                                               const TaskProgressCallback& on_task_done = nullptr);

} // namespace llama_opt
