#include "bnb_types.h"
#include <cassert>
#include <cmath>
#include <vector>

static std::vector<IndexedEdge> make_edges(const std::vector<double>& weights, int scale) {
    std::vector<IndexedEdge> edges;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        edges.push_back({static_cast<int>(i), 1, 2, weights[i],
                         static_cast<int>(std::round(weights[i] * scale)), 0});
    }
    return edges;
}

int main() {
    const CycleID triangle{{0, 1, 2}, {1, -1, 1}};
    const std::vector<int> signs(3, 0);

    const auto integer_edges = make_edges({1.0, 1.0, 3.0}, 1);
    assert(std::abs(compute_cycle_packing_LB(
        {triangle}, signs, integer_edges, 1) - 1.0) < 1e-9);

    const auto half_integer_edges = make_edges({0.5, 0.5, 1.5}, 2);
    assert(std::abs(compute_cycle_packing_LB(
        {triangle}, signs, half_integer_edges, 2) - 0.5) < 1e-9);

    const auto rounded_edges = make_edges({1.2, 1.2, 3.2}, 1);
    assert(compute_cycle_packing_LB({triangle}, signs, rounded_edges, 1) == 0.0);
}
