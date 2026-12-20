#pragma once

#include "helper_math.h"

#define DEF inline constexpr

namespace faster_htgs4d::densification::config {
    DEF bool debug = false;
    // mcmc constants
    DEF int mcmc_max_n_samples = 50;
    DEF float truncation_sigma = 3.3290429936f;  // sqrt(rasterization::config::max_cutoff_sq)
    // color initialization constants
    DEF float color_initialization_min_depth = 0.2f;
    DEF float color_initialization_max_radius = 16.0f;  // sigma in pixels
    // block size constants
    DEF int block_size_relocation = 256;
    DEF int block_size_dead_mask = 256;
    DEF int block_size_color_initialization_targets = 256;
}

namespace config = faster_htgs4d::densification::config;

#undef DEF
