#include "cli.h"
#include "dgp.h"


int main(int argc, char* argv[]){
    try {
    const auto options = parse_cli(argc, argv);
    const bool real_edge_weights = options.weights == "real";
    const auto start = std::chrono::steady_clock::now();
    auto [edges, vertex_ids, vertex_id_to_name] = parse_dgp_instance_dat_file(options.instance);
    std::unordered_map<int, std::vector<Adjacency>> adj_list = create_adjacency_list_from_edges(edges, vertex_ids.size());
    std::vector<std::vector<Edge>> spanning_tree_edges = get_spanning_forest(adj_list);
    auto greedy_cycles = get_greedy_edge_disjoint_cycles(spanning_tree_edges, adj_list);
    double min_errDGP_cycle_LB = compute_minErrDGP_cycle(greedy_cycles, real_edge_weights);

    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    emit_result(min_errDGP_cycle_LB, elapsed.count(), 0, "complete", options.output);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}