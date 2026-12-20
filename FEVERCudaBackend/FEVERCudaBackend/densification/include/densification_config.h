#pragma once

#include "helper_math.h"

#define DEF inline constexpr

namespace fever::densification::config {
    DEF bool debug = false;
    // color initialization constants
    DEF float color_initialization_min_depth = 0.2f;
    DEF float color_initialization_max_radius = 16.0f; // sigma of the equivalent Gaussian in pixels
    DEF float truncation_sigma_3dgs = 3.3290429691f; // sqrt(-2 ln(1 / 255)), extent / sigma of the equivalent Gaussian
    // block size constants
    DEF int block_size_add_noise = 256;
    DEF int block_size_color_initialization_targets = 256;
}

namespace config = fever::densification::config;

#undef DEF
