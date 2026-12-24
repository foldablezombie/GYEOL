#pragma once
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

namespace pullback {
// Optional wall-clock comparison. Charge both engines for graph construction,
// the full coarse pass and refinement. Stop only at a complete fine step.
struct LayoutBudget {
    using Clock = std::chrono::steady_clock;
    double seconds = 0;
    Clock::time_point start{};
    bool reached(int fineSteps) const {
        if (!seconds) return false;
        double elapsed = std::chrono::duration<double>(Clock::now()-start).count();
        if (elapsed < seconds) return false;
        std::printf("[budget] L0 steps=%d elapsed=%.6f\n",fineSteps,elapsed);
        return true;
    }
};

struct Options {
    LayoutBudget budget;
    bool enabled = false;
    bool fineOnly = false;   // Use the unchanged CPU solver for coarse initialization.
    bool field = false;
    bool strengthMass = false;  // Use the field source d_i as motion cost.
    unsigned metricPower = 1;   // Relation block A r r^T / q^p, p = 1 or 2.
    unsigned meshSide = 128;
    float meshStep = 0.25f;  // In units of length, fixed throughout integration.
    float theta = 0.75f;
    float length = 100.f;
    bool fixedLayout = false; // Keep D geometry and final step for the affinity ablation.
    unsigned axes = 3;  // For MDL, constrain the Metal solve to the selected subspace.
    std::string affinity = "tree"; // tree, plain, shuffle, mdl
    std::string output;
    uint32_t seed = 42;
};

// Coordinates enter and leave in the simulator's original length units.
// Graph is a symmetric CSR, address is in the same order as x/y/z.
void evolve(const Options& opt, int level, int steps, int depth,
            const std::vector<uint64_t>& offset, const std::vector<uint32_t>& adj,
            const std::vector<uint64_t>& address, std::vector<float>& x,
            std::vector<float>& y, std::vector<float>& z);
}
