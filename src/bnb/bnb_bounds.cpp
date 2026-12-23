#include "bnb_bounds.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>

struct WeightedCycleID {
    int cycle_idx;
    double error;
    std::vector<int> edge_ids;
};

double DP_cycle_error_with_fixed_signs(
    const CycleID& cycle,
    const std::vector<int>& fixed_signs,
    const std::vector<IndexedEdge>& edges
) {
    long long fixed_sum = 0;
    std::vector<int> free_weights;
    for (std::size_t k = 0; k < cycle.edge_ids.size(); ++k) {
        const int edge_id = cycle.edge_ids[k];
        const int sigma = cycle.coeff[k];
        const auto& edge = edges[edge_id];
        if (fixed_signs[edge_id] != 0) {
            fixed_sum += sigma * fixed_signs[edge_id] * edge.weight_int;
        } else {
            free_weights.push_back(static_cast<int>(std::abs(edge.weight_int)));
        }
    }

    const int sum = std::accumulate(free_weights.begin(), free_weights.end(), 0);
    if (sum == 0) return std::abs(fixed_sum);
    if (sum > 5'000'000) throw std::runtime_error("Cycle sum too large for DP");

    constexpr int word_bits = 64;
    const int word_count = (sum + word_bits) / word_bits;
    std::vector<std::uint64_t> reachable(word_count, 0);
    reachable[0] = 1;
    for (int weight : free_weights) {
        const int word_shift = weight / word_bits;
        const int bit_shift = weight % word_bits;
        std::vector<std::uint64_t> shifted(word_count, 0);
        for (int i = word_count - 1; i >= 0; --i) {
            const std::uint64_t value = reachable[i];
            if (value == 0) continue;
            const int target = i + word_shift;
            if (target >= word_count) continue;
            shifted[target] |= value << bit_shift;
            if (bit_shift && target + 1 < word_count) {
                shifted[target + 1] |= value >> (word_bits - bit_shift);
            }
        }
        for (int i = 0; i < word_count; ++i) reachable[i] |= shifted[i];
    }

    double best = std::numeric_limits<double>::infinity();
    for (int subset = 0; subset <= sum; ++subset) {
        if (reachable[subset / word_bits] & (std::uint64_t{1} << (subset % word_bits))) {
            best = std::min(best, static_cast<double>(std::abs(fixed_sum + 2 * subset - sum)));
        }
    }
    return best;
}

double compute_cycle_packing_LB(
    const std::vector<CycleID>& cycles,
    const std::vector<int>& fixed_signs,
    const std::vector<IndexedEdge>& edges,
    int scale
) {
    std::vector<WeightedCycleID> weighted_cycles;
    weighted_cycles.reserve(cycles.size());
    for (std::size_t i = 0; i < cycles.size(); ++i) {
        double error = DP_cycle_error_with_fixed_signs(cycles[i], fixed_signs, edges) / scale;
        bool rounded_weight = false;
        for (int edge_id : cycles[i].edge_ids) {
            if (std::abs(edges[edge_id].weight * scale - edges[edge_id].weight_int) > 1e-9) {
                rounded_weight = true;
                break;
            }
        }
        if (rounded_weight) {
            const double slack = static_cast<double>(cycles[i].edge_ids.size()) / (2.0 * scale);
            error = std::max(0.0, error - slack);
        }
        weighted_cycles.push_back({static_cast<int>(i), error, cycles[i].edge_ids});
    }

    std::sort(weighted_cycles.begin(), weighted_cycles.end(),
              [](const auto& lhs, const auto& rhs) { return lhs.error > rhs.error; });
    std::vector<bool> used_edges(edges.size(), false);
    double total = 0.0;
    for (const auto& cycle : weighted_cycles) {
        if (std::any_of(cycle.edge_ids.begin(), cycle.edge_ids.end(),
                        [&](int edge_id) { return used_edges[edge_id]; })) {
            continue;
        }
        total += cycle.error;
        for (int edge_id : cycle.edge_ids) used_edges[edge_id] = true;
    }
    return total;
}
