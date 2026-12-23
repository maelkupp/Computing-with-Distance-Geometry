#ifndef DGP_BNB_TYPES_H
#define DGP_BNB_TYPES_H

#include <vector>

struct IndexedEdge {
    int id;
    int u;
    int v;
    double weight;
    int weight_int;
    int directed;
};

struct CycleID {
    std::vector<int> edge_ids;
    std::vector<int> coeff;
};

#endif
