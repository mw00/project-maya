// neon_fprev.hpp - discover the float summation tree of a black-box dot kernel (clean-room probing, P-8).
//
// Method (reveal the order of a floating point reduction from its outputs): a kernel adds n "leaf" terms t_0..t_{n-1} (one per weight block, each
// an integer-exact block sum times scales).  Give leaf i the value +M, leaf j the value -M and every other leaf the value 1 with M so large that
// M + k == M for the few ones that can meet it.  The result is then the number of ones that were added AFTER +M and -M had cancelled, so
// n - 2 - result ones were absorbed and the subtree below the last common ancestor of i and j has size L(i,j) = n - result.
// The matrix L determines the tree.  A node with more than two children (a fused multi-way add) shows up as equal L values.
#pragma once
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace fprev {

// run(values) -> kernel result, where values[b] is the wanted float term of leaf b (each is 0, +-1 or +-2^30 here)
using Runner = std::function<float(const std::vector<float>&)>;

inline std::vector<std::vector<int>> matrix(int n, const Runner& run, float M = 1073741824.0f) {
    std::vector<std::vector<int>> L(n, std::vector<int>(n, 0));
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            std::vector<float> v(n, 1.0f);
            v[i] = M;
            v[j] = -M;
            const float r = run(v);
            L[i][j] = L[j][i] = n - (int)r;
        }
    return L;
}

// the tree as a nested string, e.g. ((0 1) (2 3)); children of an n-ary node are listed in order of first leaf
inline std::string tree(const std::vector<std::vector<int>>& L, std::vector<int> set) {
    if (set.size() == 1) return std::to_string(set[0]);
    const int sz = (int)set.size();
    // leaves belong to the same child of the root iff L(i,j) < sz
    std::vector<std::vector<int>> groups;
    std::vector<bool> used(set.size(), false);
    for (size_t a = 0; a < set.size(); ++a) {
        if (used[a]) continue;
        std::vector<int> g{set[a]};
        used[a] = true;
        bool grew = true;
        while (grew) {
            grew = false;
            for (size_t b = 0; b < set.size(); ++b) {
                if (used[b]) continue;
                for (int m : g)
                    if (L[m][set[b]] < sz) {
                        g.push_back(set[b]);
                        used[b] = true;
                        grew = true;
                        break;
                    }
            }
        }
        groups.push_back(g);
    }
    if (groups.size() == 1) return "?" + std::to_string(sz);   // inconsistent matrix
    std::string s = "(";
    for (size_t k = 0; k < groups.size(); ++k) {
        if (k) s += " ";
        s += tree(L, groups[k]);
    }
    return s + ")";
}

inline std::string tree_of(int n, const Runner& run) {
    auto L = matrix(n, run);
    std::vector<int> all(n);
    for (int i = 0; i < n; ++i) all[i] = i;
    return tree(L, all);
}

}  // namespace fprev
