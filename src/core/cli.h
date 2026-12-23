#ifndef DGP_CLI_H
#define DGP_CLI_H

#include "random.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

struct CliOptions {
    std::string instance;
    std::string weights = "int";
    int scale = 1;
    bool scale_supplied = false;
    double time_limit = 0.0;
    std::string output;
};

inline CliOptions parse_cli(int argc, char** argv) {
    CliOptions options;
    std::optional<unsigned int> seed;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help") {
            std::cout << "--instance FILE --weights int|real --scale K --seed S "
                         "--time-limit T --output FILE\n";
            std::exit(0);
        }
        if (i + 1 >= argc) {
            throw std::invalid_argument("Missing value for " + key);
        }
        const std::string value = argv[++i];
        if (key == "--instance") options.instance = value;
        else if (key == "--weights") options.weights = value;
        else if (key == "--scale") {
            options.scale = std::stoi(value);
            options.scale_supplied = true;
        }
        else if (key == "--seed") seed = static_cast<unsigned int>(std::stoul(value));
        else if (key == "--time-limit") options.time_limit = std::stod(value);
        else if (key == "--output") options.output = value;
        else throw std::invalid_argument("Unknown option " + key);
    }
    if (options.instance.empty()) throw std::invalid_argument("--instance is required");
    if (options.weights != "int" && options.weights != "real") {
        throw std::invalid_argument("--weights must be int or real");
    }
    if (options.scale <= 0 || !std::isfinite(options.time_limit) || options.time_limit < 0) {
        throw std::invalid_argument("--scale must be positive and --time-limit nonnegative");
    }
    if (seed) Random::seed(*seed);
    return options;
}

inline void emit_result(double value, double seconds, long long nodes,
                        const std::string& status, const std::string& output,
                        std::optional<double> lower_bound = std::nullopt) {
    std::ostringstream row;
    row << std::setprecision(17) << "{\"value\":" << value << ",\"time\":" << seconds
        << ",\"nodes\":" << nodes << ",\"status\":\"" << status << '"';
    if (lower_bound) row << ",\"lower_bound\":" << *lower_bound;
    row << '}';
    std::cout << row.str() << '\n';
    if (!output.empty()) {
        std::ofstream file(output, std::ios::app);
        if (!file) throw std::runtime_error("Cannot open output file: " + output);
        file << row.str() << '\n';
    }
}

#endif
