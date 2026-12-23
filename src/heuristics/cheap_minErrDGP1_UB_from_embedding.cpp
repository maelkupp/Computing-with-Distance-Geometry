#include "cli.h"
#include "dgp.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>

int main(int argc, char* argv[]){
    try {
        const auto options = parse_cli(argc, argv);
        const auto start = std::chrono::steady_clock::now();
        auto [edges, vertex_ids, vertex_id_to_name] = parse_dgp_instance_dat_file(options.instance);
        const double extent = 2.0 * std::max(1.0, edges.empty() ? 1.0 : edges.front().weight);
        const auto points = generate_points(static_cast<int>(vertex_ids.size()), extent);
        const double value = optimized_projection_minErrDGP1_UB(edges, points);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        emit_result(value, elapsed.count(), 0, "complete", options.output);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}