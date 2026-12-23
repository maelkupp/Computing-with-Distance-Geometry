#include "cli.h"
#include "dgp.h"
#include <chrono>
#include <vector>
#include <queue>
#include <algorithm>
#include <unordered_set>

std::unordered_map<int, int> create_num_neighbours_map(std::unordered_map<int, std::vector<Adjacency>>&adj_list){
    std::unordered_map<int, int> num_neighbours_map;
    for(const auto& [vertex_id, adj_list]: adj_list){
        num_neighbours_map[vertex_id] = adj_list.size();
    }

    return num_neighbours_map;
}

std::vector<int> create_single_vertex_ordering(const std::unordered_map<int, std::vector<Adjacency>>& adj_list, const std::unordered_map<int, int>& degree, const std::set<int>& component)
{
    std::vector<int> ordering;
    std::unordered_set<int> placed;
    std::unordered_set<int> in_frontier;

    // find highest-degree vertex in component
    int root = *std::max_element(
        component.begin(), component.end(),
        [&](int a, int b){ return degree.at(a) < degree.at(b); }
    );

    ordering.push_back(root);
    placed.insert(root);

    // priority queue: max degree first
    std::priority_queue<std::pair<int,int>> frontier;

    for (const auto& adj : adj_list.at(root)) {
        if (component.count(adj.neighbourId)) {
            frontier.push({degree.at(adj.neighbourId), adj.neighbourId});
            in_frontier.insert(adj.neighbourId);
        }
    }

    while (!frontier.empty()) {
        auto [deg, v] = frontier.top();
        frontier.pop();

        if (placed.count(v)) continue;

        ordering.push_back(v);
        placed.insert(v);

        for (const auto& adj : adj_list.at(v)) {
            int u = adj.neighbourId;
            if (component.count(u) && !placed.count(u) && !in_frontier.count(u)) {
                frontier.push({degree.at(u), u});
                in_frontier.insert(u);
            }
        }
    }

    return ordering;
}

std::vector<std::vector<int>> create_vertex_orderings(std::unordered_map<int, std::vector<Adjacency>>& adj_list, std::vector<std::set<int>>& components, int num_vertices){
    std::unordered_map<int, int> num_neighbours_map = create_num_neighbours_map(adj_list);
    std::vector<std::vector<int>> orderings;
    for(const auto& component: components){
        orderings.push_back(create_single_vertex_ordering(adj_list, num_neighbours_map, component));
    }
    return orderings;
}




void backtrack_place(
    const std::vector<int>& ordering,
    int index,
    std::unordered_map<int, double>& current_embedding,
    double partial_error,
    BacktrackState& state,
    std::unordered_map<int, std::vector<Adjacency>>& adj_list,
    std::unordered_map<int,int>& pos,
    std::unordered_map<int, std::string> vertex_id_to_name){
    
    if(index == static_cast<int>(ordering.size())){
        if(partial_error < state.best_error){
            state.best_error = partial_error;
            state.best_embedding = current_embedding;
        }
        return;
    }

    if(index == 0){
        const int v = ordering[index];
        current_embedding[v] = 0.0;
        backtrack_place(ordering, 1, current_embedding, 0.0, state, adj_list, pos, vertex_id_to_name);
        current_embedding.erase(v);
        return;
    }

    if(index == 1){
        const int v = ordering[index];
        for(const auto& adj: adj_list[v]){
            if(adj.neighbourId == ordering[0]){
                current_embedding[v] = adj.dist;
                backtrack_place(ordering, 2, current_embedding, 0.0, state, adj_list, pos, vertex_id_to_name);
                current_embedding.erase(v);
                return;
            }
        }
        return;
    }

    if(partial_error > state.best_error){
        return; // we prune this branch as it cannot be the best one
    }
    const int v = ordering[index];

    //----- the general case now that it is not the first two vertices that we are placing
    double delta_error {0.0};
    for(const auto& adj: adj_list[v]){
        //iterating through all the neighbours of v
        if(current_embedding.find(adj.neighbourId) != current_embedding.end()){
            //we have already placed the neighbour so we can branch on this edge
            current_embedding[v] = current_embedding[adj.neighbourId] + adj.dist;
            delta_error = compute_vertex_embedding_error(v, current_embedding, adj_list, pos);
            if(partial_error + delta_error > state.best_error){
                continue; //to stop unnecessary recursion
            }
            backtrack_place(ordering, index+1, current_embedding, partial_error + delta_error, state, adj_list, pos, vertex_id_to_name);
            current_embedding.erase(v);

            current_embedding[v] = current_embedding[adj.neighbourId] - adj.dist;        
            delta_error = compute_vertex_embedding_error(v, current_embedding, adj_list, pos);
            if(partial_error + delta_error > state.best_error){
                continue; //to stop unnecessary recursion
            }
            backtrack_place(ordering, index+1, current_embedding, partial_error + delta_error, state, adj_list, pos, vertex_id_to_name);
            current_embedding.erase(v);
        }
    }
}

std::unordered_map<int, double> compute_min_Err_DGP1_UB(std::vector<std::vector<int>>& orderings,
    std::unordered_map<int, std::vector<Adjacency>>& adj_list, 
    double& min_error,
    std::unordered_map<int, std::string>& vertex_id_to_name){


    std::unordered_map<int, double> best_total_embedding;
    
    for(auto& ordering: orderings){
        //compute the best embedding for each distinct connected component, add the cumulative error and record the embeddings in one big hash map
        std::unordered_map<int, double> current_embedding;
        BacktrackState state;
        std::unordered_map<int,int> pos;
        for (int i = 0; i < (int)ordering.size(); ++i) {
            pos[ordering[i]] = i;
        }
        backtrack_place(ordering, 0, current_embedding, 0, state, adj_list, pos, vertex_id_to_name);

        //accumulate the total error
        min_error += state.best_error;

        for(const auto& [vertex_id, coord]: state.best_embedding){
            best_total_embedding[vertex_id] = coord;
        }
    }
    return best_total_embedding;


}

int main(int argc, char* argv[]){
    try {
    const auto options = parse_cli(argc, argv);
    const auto start = std::chrono::steady_clock::now();

    auto [edges, vertex_ids, vertex_id_to_name] = parse_dgp_instance_dat_file(options.instance);
    auto adj_list = create_adjacency_list_from_edges(edges, vertex_ids.size());

    auto components = get_connected_components(adj_list, vertex_ids);
    std::vector<std::vector<int>> orderings = create_vertex_orderings(adj_list, components, vertex_ids.size());

    double min_error {0.0};
    std::unordered_map<int, double> best_embedding = compute_min_Err_DGP1_UB(orderings, adj_list, min_error, vertex_id_to_name);

    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    emit_result(min_error, elapsed.count(), 0, "complete", options.output);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }

}