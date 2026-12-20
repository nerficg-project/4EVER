#pragma once

#include "helper_math.h"

#define DEF inline constexpr

namespace faster_htgs::densification::config {
    DEF bool debug = false;
    // mcmc constants
    DEF int mcmc_max_n_samples = 50;
    // color initialization constants
    DEF float color_initialization_min_depth = 0.2f;
    DEF float color_initialization_max_radius = 16.0f; // sigma in pixels
    // block size constants
    DEF int block_size_relocation = 256;
    DEF int block_size_add_noise = 256;
    DEF int block_size_color_initialization_targets = 256;
}

namespace config = faster_htgs::densification::config;

#undef DEF
