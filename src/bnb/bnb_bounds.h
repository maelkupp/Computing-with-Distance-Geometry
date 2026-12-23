#ifndef DGP_BNB_BOUNDS_H
#define DGP_BNB_BOUNDS_H

#include "bnb_types.h"
#include <vector>

double DP_cycle_error_with_fixed_signs(
    const CycleID& cycle,
    const std::vector<int>& fixed_signs,
    const std::vector<IndexedEdge>& edges
);

double compute_cycle_packing_LB(
    const std::vector<CycleID>& cycles,
    const std::vector<int>& fixed_signs,
    const std::vector<IndexedEdge>& edges,
    int scale
);

#endif
