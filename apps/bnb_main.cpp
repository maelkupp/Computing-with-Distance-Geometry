#include "cli.h"
#include "dgp_bnb.h"

int main(int argc, char* argv[]){
    try {
        const auto options = parse_cli(argc, argv);
        const int scale = options.scale_supplied ? options.scale :
            (options.weights == "real" ? 10 : 1);
        const auto start = std::chrono::steady_clock::now();
        double lower_bound = 0.0;
        long long nodes = 0;
        const auto result = solve_minerr_dgp1(
            options.instance, options.weights == "int" ? 1 : 0, scale,
            options.time_limit, &lower_bound, &nodes);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        const std::string status = options.time_limit > 0 && lower_bound + 1e-9 < result.first
            ? "timeout" : "complete";
        emit_result(result.first, elapsed.count(), nodes, status, options.output, lower_bound);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}