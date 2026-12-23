#include "bnb_bounds.h"
#include <chrono>
#include <cmath>
#include <stdexcept>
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
    if (std::abs(compute_cycle_packing_LB(
            {triangle}, signs, integer_edges, 1) - 1.0) >= 1e-9) {
        throw std::runtime_error("integer cycle bound changed");
    }

    const auto half_integer_edges = make_edges({0.5, 0.5, 1.5}, 2);
    if (std::abs(compute_cycle_packing_LB(
            {triangle}, signs, half_integer_edges, 2) - 0.5) >= 1e-9) {
        throw std::runtime_error("half-integer cycle bound changed");
    }

    const auto rounded_edges = make_edges({1.2, 1.2, 3.2}, 1);
    if (compute_cycle_packing_LB({triangle}, signs, rounded_edges, 1) != 0.0) {
        throw std::runtime_error("rounded cycle bound must be clamped at zero");
    }

    const auto expired = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    try {
        compute_cycle_packing_LB({triangle}, signs, integer_edges, 1, &expired);
        throw std::runtime_error("expired bound deadline was ignored");
    } catch (const BnBTimeout&) {
    }
}
