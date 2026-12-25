#pragma once

// Tiny argument parser shared by the CLI apps.  Unknown options and malformed
// numbers are collected as errors so the app can exit with one clear message
// instead of silently using a default.

#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "pd/status.hpp"

namespace pdcli {

struct Args {
    std::map<std::string, std::string> values;
    std::set<std::string> flags;
    std::vector<std::string> errors;

    pd::Status parse(int argc, char** argv, const std::vector<std::string>& known_flags,
                     const std::vector<std::string>& known_keys) {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg.size() < 3 || arg.compare(0, 2, "--") != 0) {
                errors.push_back("unexpected argument: " + arg);
                continue;
            }
            std::string name = arg.substr(2);
            std::string value;
            bool has_value = false;
            const std::size_t eq = name.find('=');
            if (eq != std::string::npos) {
                value = name.substr(eq + 1);
                name = name.substr(0, eq);
                has_value = true;
            }

            bool is_flag = false;
            for (const std::string& f : known_flags) {
                if (f == name) is_flag = true;
            }
            bool is_key = false;
            for (const std::string& k : known_keys) {
                if (k == name) is_key = true;
            }
            if (!is_flag && !is_key) {
                errors.push_back("unknown option: --" + name);
                continue;
            }
            if (is_flag) {
                if (has_value) {
                    errors.push_back("option --" + name + " does not take a value");
                    continue;
                }
                flags.insert(name);
                continue;
            }
            if (!has_value) {
                if (i + 1 >= argc) {
                    errors.push_back("missing value for --" + name);
                    continue;
                }
                value = argv[++i];
            }
            values[name] = value;
        }
        return errors.empty() ? pd::Status::Ok()
                              : pd::Status(pd::ErrorCode::kInvalidArgument, errors.front());
    }

    bool flag(const std::string& name) const { return flags.count(name) > 0; }
    bool has(const std::string& key) const { return values.count(key) > 0; }

    std::string str(const std::string& key, const std::string& def) const {
        const auto it = values.find(key);
        return it == values.end() ? def : it->second;
    }

    double num(const std::string& key, double def) {
        const auto it = values.find(key);
        if (it == values.end()) return def;
        char* end = nullptr;
        const double v = std::strtod(it->second.c_str(), &end);
        if (end == it->second.c_str() || *end != '\0') {
            errors.push_back("--" + key + " is not a number: " + it->second);
            return def;
        }
        return v;
    }

    long integer(const std::string& key, long def) {
        const auto it = values.find(key);
        if (it == values.end()) return def;
        char* end = nullptr;
        const long v = std::strtol(it->second.c_str(), &end, 10);
        if (end == it->second.c_str() || *end != '\0') {
            errors.push_back("--" + key + " is not an integer: " + it->second);
            return def;
        }
        return v;
    }

    bool ok() const { return errors.empty(); }
    std::string error_text() const {
        std::string out;
        for (const std::string& e : errors) {
            if (!out.empty()) out += "; ";
            out += e;
        }
        return out;
    }
};

}  // namespace pdcli
