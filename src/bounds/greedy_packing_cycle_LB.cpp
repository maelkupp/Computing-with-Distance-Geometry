#include "cli.h"
#include "dgp.h"


int main(int argc, char* argv[]){
    try {
    const auto options = parse_cli(argc, argv);
    const auto start = std::chrono::steady_clock::now();

    auto [edges, vertex_ids, vertex_id_to_name] = parse_dgp_instance_dat_file(options.instance);

    std::unordered_map<int, std::vector<Adjacency>> adj_list = create_adjacency_list_from_edges(edges, vertex_ids.size());
    std::vector<std::vector<Edge>> spanning_tree_edges = get_spanning_forest(adj_list);
    auto cycle_basis = get_cycle_basis(spanning_tree_edges, adj_list);


    std::vector<std::vector<double>> cycle_errors; //represents the error of each cycle
    cycle_errors.resize(cycle_basis.size());
    for(int i=0; i<static_cast<int>(cycle_basis.size()); ++i){
        cycle_errors[i].resize(cycle_basis[i].size());
        for(int j=0; j<static_cast<int>(cycle_basis[i].size()); ++j){
            std::vector<double> cycle_values {};
            for(const Edge& e: cycle_basis[i][j]){
                cycle_values.push_back(e.weight);
            }
            cycle_errors[i][j] = DP_cycle_error(cycle_values);
        }
    }

    double greedy_packing_LB = greedy_packing_cycle_err(cycle_basis, cycle_errors);

    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    emit_result(greedy_packing_LB, elapsed.count(), 0, "complete", options.output);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}