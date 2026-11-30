#include "http_client.hpp"

#include <arpa/inet.h>
#include <cctype>
#include <chrono>
#include <cstring>
#include <netdb.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

namespace llama_opt {

namespace {

int connect_tcp(const std::string& host, int port, int timeout_sec, std::string& err) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    struct addrinfo* res = nullptr;
    const std::string port_str = std::to_string(port);
    int gai = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        err = std::string("getaddrinfo failed: ") + ::gai_strerror(gai);
        return -1;
    }

    int sock = -1;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        sock = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (sock < 0) continue;

        struct timeval tv{};
        tv.tv_sec = timeout_sec;
        tv.tv_usec = 0;
        ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        if (::connect(sock, p->ai_addr, p->ai_addrlen) == 0) {
            break;
        }
        ::close(sock);
        sock = -1;
    }

    ::freeaddrinfo(res);
    if (sock < 0) {
        err = "TCP connect failed to " + host + ":" + port_str;
    }
    return sock;
}

std::string decode_chunked(const std::string& raw) {
    std::string out;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t line_end = raw.find("\r\n", pos);
        if (line_end == std::string::npos) break;
        std::string hex_len = raw.substr(pos, line_end - pos);
        size_t semi = hex_len.find(';');
        if (semi != std::string::npos) hex_len = hex_len.substr(0, semi);
        size_t chunk_len = 0;
        try {
            chunk_len = std::stoul(hex_len, nullptr, 16);
        } catch (...) {
            break;
        }
        pos = line_end + 2;
        if (chunk_len == 0) break;
        if (pos + chunk_len > raw.size()) {
            out.append(raw.substr(pos));
            break;
        }
        out.append(raw.substr(pos, chunk_len));
        pos += chunk_len + 2;
    }
    return out;
}

HttpResponse do_request(const std::string& host,
                        int port,
                        const std::string& req_bytes,
                        int timeout_sec) {
    HttpResponse resp;
    const auto t0 = std::chrono::steady_clock::now();

    int sock = connect_tcp(host, port, timeout_sec, resp.error);
    if (sock < 0) {
        return resp;
    }
    resp.connected = true;

    size_t sent = 0;
    while (sent < req_bytes.size()) {
        ssize_t n = ::send(sock, req_bytes.data() + sent, req_bytes.size() - sent, 0);
        if (n <= 0) {
            resp.error = "Socket send failed";
            ::close(sock);
            return resp;
        }
        sent += static_cast<size_t>(n);
    }

    std::string raw;
    char buf[8192];
    ssize_t n = 0;
    while ((n = ::recv(sock, buf, sizeof(buf), 0)) > 0) {
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(sock);

    const auto t1 = std::chrono::steady_clock::now();
    resp.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    size_t header_end = raw.find("\r\n\r\n");
    if (header_end == std::string::npos) {
        resp.error = "Malformed HTTP response";
        return resp;
    }

    std::string headers = raw.substr(0, header_end);
    std::string body = raw.substr(header_end + 4);

    size_t sp1 = headers.find(' ');
    if (sp1 != std::string::npos) {
        try {
            resp.status_code = std::stoi(headers.substr(sp1 + 1, 3));
        } catch (...) {
            resp.status_code = 0;
        }
    }

    std::string lower_headers = headers;
    for (char& c : lower_headers) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lower_headers.find("transfer-encoding: chunked") != std::string::npos) {
        resp.body = decode_chunked(body);
    } else {
        resp.body = std::move(body);
    }

    return resp;
}

} // namespace

HttpResponse http_get(const std::string& host, int port, const std::string& path, int timeout_sec) {
    std::ostringstream req;
    req << "GET " << path << " HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n"
        << "Connection: close\r\n\r\n";
    return do_request(host, port, req.str(), timeout_sec);
}

HttpResponse http_post_json(const std::string& host,
                            int port,
                            const std::string& path,
                            const std::string& json_body,
                            int timeout_sec) {
    std::ostringstream req;
    req << "POST " << path << " HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << json_body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << json_body;
    return do_request(host, port, req.str(), timeout_sec);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

size_t find_json_key_colon(const std::string& json, const std::string& key, size_t start_from = 0) {
    size_t i = start_from;
    while (i < json.size()) {
        if (json[i] != '"') {
            ++i;
            continue;
        }
        const size_t str_start = i + 1;
        size_t j = str_start;
        bool has_escape = false;
        while (j < json.size()) {
            if (json[j] == '\\' && j + 1 < json.size()) {
                has_escape = true;
                j += 2;
            } else if (json[j] == '"') {
                break;
            } else {
                ++j;
            }
        }
        if (j >= json.size()) return std::string::npos;

        size_t after = j + 1;
        while (after < json.size() && std::isspace(static_cast<unsigned char>(json[after]))) {
            ++after;
        }
        if (after < json.size() && json[after] == ':') {
            size_t prev = i;
            while (prev > 0 && std::isspace(static_cast<unsigned char>(json[prev - 1]))) {
                --prev;
            }
            const bool valid_before = (prev == 0 || json[prev - 1] == '{' || json[prev - 1] == ',');
            if (valid_before && !has_escape && (j - str_start) == key.size() &&
                json.compare(str_start, key.size(), key) == 0) {
                return after;
            }
        }
        i = j + 1;
    }
    return std::string::npos;
}

bool json_extract_string(const std::string& json, const std::string& key, std::string& out) {
    const size_t colon_pos = find_json_key_colon(json, key, 0);
    if (colon_pos == std::string::npos) return false;

    size_t pos = colon_pos + 1;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    if (pos >= json.size() || json[pos] != '"') return false;
    ++pos;

    std::string res;
    while (pos < json.size()) {
        char c = json[pos++];
        if (c == '\\' && pos < json.size()) {
            char esc = json[pos++];
            switch (esc) {
                case '"':  res += '"'; break;
                case '\\': res += '\\'; break;
                case '/':  res += '/'; break;
                case 'b':  res += '\b'; break;
                case 'f':  res += '\f'; break;
                case 'n':  res += '\n'; break;
                case 'r':  res += '\r'; break;
                case 't':  res += '\t'; break;
                case 'u':
                    if (pos + 4 <= json.size()) {
                        unsigned int cp = 0;
                        try {
                            cp = static_cast<unsigned int>(std::stoul(json.substr(pos, 4), nullptr, 16));
                            pos += 4;
                            if (cp < 0x80) {
                                res += static_cast<char>(cp);
                            } else if (cp < 0x800) {
                                res += static_cast<char>(0xC0 | (cp >> 6));
                                res += static_cast<char>(0x80 | (cp & 0x3F));
                            } else {
                                res += static_cast<char>(0xE0 | (cp >> 12));
                                res += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                                res += static_cast<char>(0x80 | (cp & 0x3F));
                            }
                        } catch (...) {
                            res += "\\u";
                        }
                    }
                    break;
                default:   res += esc; break;
            }
        } else if (c == '"') {
            out = res;
            return true;
        } else {
            res += c;
        }
    }
    return false;
}

bool json_extract_number(const std::string& json, const std::string& key, double& out) {
    size_t search_from = 0;
    while (true) {
        const size_t colon_pos = find_json_key_colon(json, key, search_from);
        if (colon_pos == std::string::npos) return false;

        size_t pos = colon_pos + 1;
        while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
        if (pos >= json.size()) return false;

        size_t end = pos;
        while (end < json.size() &&
               (std::isdigit(static_cast<unsigned char>(json[end])) ||
                json[end] == '-' || json[end] == '+' || json[end] == '.' ||
                json[end] == 'e' || json[end] == 'E')) {
            ++end;
        }
        if (end > pos) {
            try {
                size_t parsed_len = 0;
                const double val = std::stod(json.substr(pos, end - pos), &parsed_len);
                if (parsed_len == end - pos) {
                    out = val;
                    return true;
                }
            } catch (...) {
                // Keep searching in case an earlier field wasn't numeric
            }
        }
        search_from = colon_pos + 1;
    }
}

} // namespace llama_opt
