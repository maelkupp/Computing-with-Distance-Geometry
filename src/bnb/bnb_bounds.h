#ifndef DGP_BNB_BOUNDS_H
#define DGP_BNB_BOUNDS_H

#include "bnb_types.h"
#include <chrono>
#include <vector>

struct BnBTimeout {};

double DP_cycle_error_with_fixed_signs(
    const CycleID& cycle,
    const std::vector<int>& fixed_signs,
    const std::vector<IndexedEdge>& edges,
    const std::chrono::steady_clock::time_point* deadline = nullptr
);

double compute_cycle_packing_LB(
    const std::vector<CycleID>& cycles,
    const std::vector<int>& fixed_signs,
    const std::vector<IndexedEdge>& edges,
    int scale,
    const std::chrono::steady_clock::time_point* deadline = nullptr
);

#endif
