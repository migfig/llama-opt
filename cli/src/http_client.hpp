#pragma once

#include <string>

namespace llama_opt {

struct HttpResponse {
    bool connected = false;
    int status_code = 0;
    std::string body;
    double elapsed_ms = 0.0;
    std::string error;
};

HttpResponse http_get(const std::string& host, int port, const std::string& path, int timeout_sec);
HttpResponse http_post_json(const std::string& host,
                            int port,
                            const std::string& path,
                            const std::string& json_body,
                            int timeout_sec);

// Lightweight JSON helpers for llama-server payloads & responses
std::string json_escape(const std::string& s);
bool json_extract_string(const std::string& json, const std::string& key, std::string& out);
bool json_extract_number(const std::string& json, const std::string& key, double& out);

} // namespace llama_opt
