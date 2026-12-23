#include "cli.h"
#include "dgp.h"
#include <chrono>


int main(int argc, char* argv[]){

    try {
    const auto options = parse_cli(argc, argv);
    const auto start = std::chrono::steady_clock::now();
    auto [edges, vertex_ids, vertex_id_to_name] = parse_dgp_instance_dat_file(options.instance);
    double UB_optimized_error = optimized_projection_minErrDGP1_UB(edges, vertex_ids);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    emit_result(UB_optimized_error, elapsed.count(), 0, "complete", options.output);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}