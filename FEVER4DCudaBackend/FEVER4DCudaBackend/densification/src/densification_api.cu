#include "densification_api.h"
#include "densification_config.h"
#include "helper_math.h"
#include "torch_utils.h"
#include "utils.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <tuple>

namespace fever4d::densification {

    __global__ void dead_mask_cu(
        const float3* __restrict__ spatial_means,
        const float3* __restrict__ raw_spatial_scales,
        const float4* __restrict__ raw_left_isoclinic_rotations,
        const float4* __restrict__ raw_right_isoclinic_rotations,
        const float* __restrict__ raw_opacities,
        const float3* __restrict__ camera_centers,
        bool* __restrict__ dead_mask,
        const float raw_opacity_threshold,
        const float min_camera_distance,
        const uint n_cameras,
        const uint n_primitives)
    {
        const uint primitive_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (primitive_idx >= n_primitives) return;

        bool dead = raw_opacities[primitive_idx] <= raw_opacity_threshold;
        const float4 left_rotation = raw_left_isoclinic_rotations[primitive_idx];
        dead |= dot(left_rotation, left_rotation) < 1e-8f;
        const float4 right_rotation = raw_right_isoclinic_rotations[primitive_idx];
        dead |= dot(right_rotation, right_rotation) < 1e-8f;
        if (!dead && n_cameras > 0) {
            // largest spatial scale
            const float3 raw_scale = raw_spatial_scales[primitive_idx];
            const float max_raw_scale = fmaxf(raw_scale.x, fmaxf(raw_scale.y, raw_scale.z));
            const float extent = expf(max_raw_scale);
            const float3 spatial_mean = spatial_means[primitive_idx];
            float min_distance_sq = INFINITY;
            for (uint camera_idx = 0; camera_idx < n_cameras; camera_idx++) {
                const float3 offset = spatial_mean - camera_centers[camera_idx];
                min_distance_sq = fminf(min_distance_sq, dot(offset, offset));
            }
            dead = sqrtf(min_distance_sq) - extent < min_camera_distance;
        }
        dead_mask[primitive_idx] = dead;
    }

    __global__ void color_initialization_targets_cu(
        const int64_t* __restrict__ candidates,
        const bool* __restrict__ visible,
        const float3* __restrict__ spatial_means,
        const float* __restrict__ temporal_means,
        const float3* __restrict__ raw_spatial_scales,
        const float* __restrict__ raw_temporal_scales,
        const float4* __restrict__ raw_left_isoclinic_rotations,
        const float4* __restrict__ raw_right_isoclinic_rotations,
        int* __restrict__ color_init_iterations,
        const float4* __restrict__ w2c,
        const float* __restrict__ rgb_gt,
        bool* __restrict__ initialize,
        float3* __restrict__ rgbs,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float timestamp,
        const int iteration,
        const int n_iterations,
        const int width,
        const int height,
        const uint n_candidates)
    {
        const uint candidate_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (candidate_idx >= n_candidates) return;
        const int64_t primitive_idx = candidates[candidate_idx];

        // the center at the view's time is the conditional spatial mean
        const float4 raw_left_rotation = raw_left_isoclinic_rotations[primitive_idx];
        const float4 left_rotation = raw_left_rotation / fmaxf(length(raw_left_rotation), 1e-12f);
        const float a = left_rotation.x, b = left_rotation.y, c = left_rotation.z, d = left_rotation.w;
        const float4 raw_right_rotation = raw_right_isoclinic_rotations[primitive_idx];
        const float4 right_rotation = raw_right_rotation / fmaxf(length(raw_right_rotation), 1e-12f);
        const float p = right_rotation.x, q = right_rotation.y, r = right_rotation.z, s = right_rotation.w;
        const float3 raw_spatial_scale = raw_spatial_scales[primitive_idx];
        const float4 scale = make_float4(expf(raw_spatial_scale), expf(raw_temporal_scales[primitive_idx]));
        const float4 RS1 = make_float4(a*p - b*q - c*r - d*s, -a*q - b*p + c*s - d*r, -a*r - b*s - c*p + d*q, -a*s + b*r - c*q - d*p) * scale;
        const float4 RS2 = make_float4(a*q + b*p + c*s - d*r, a*p - b*q + c*r + d*s, a*s - b*r - c*q - d*p, -a*r - b*s + c*p - d*q) * scale;
        const float4 RS3 = make_float4(a*r - b*s + c*p + d*q, -a*s - b*r - c*q + d*p, a*p + b*q - c*r + d*s, a*q - b*p - c*s - d*r) * scale;
        const float4 RS4 = make_float4(a*s + b*r - c*q + d*p, a*r - b*s - c*p - d*q, -a*q + b*p - c*s - d*r, a*p + b*q + c*r - d*s) * scale;
        const float3 velocity = make_float3(dot(RS1, RS4), dot(RS2, RS4), dot(RS3, RS4)) / fmaxf(dot(RS4, RS4), 1e-12f);
        const float3 mean = spatial_means[primitive_idx] + velocity * (timestamp - temporal_means[primitive_idx]);

        // projected center and sigma of the equivalent Gaussian in pixels
        const float4 M1 = w2c[0], M2 = w2c[1], M3 = w2c[2];
        const float depth = dot(make_float3(M3), mean) + M3.w;
        const float x = (dot(make_float3(M1), mean) + M1.w) / depth * focal_x + center_x;
        const float y = (dot(make_float3(M2), mean) + M2.w) / depth * focal_y + center_y;
        const float radius = focal_x * expf(fmaxf(raw_spatial_scale.x, fmaxf(raw_spatial_scale.y, raw_spatial_scale.z))) / config::truncation_sigma_3dgs / depth;
        const int placement_iteration = color_init_iterations[primitive_idx];
        const bool initialized = placement_iteration >= 0 && visible[candidate_idx] && depth > config::color_initialization_min_depth && x >= 0.0f && x <= width && y >= 0.0f && y <= height && radius < config::color_initialization_max_radius;
        initialize[candidate_idx] = initialized;
        if (initialized || iteration - placement_iteration >= n_iterations) color_init_iterations[primitive_idx] = -1; // stop pending

        // ground truth color at the projected center, bilinear with zeros outside the image (pixel centers at +0.5)
        float3 rgb = make_float3(0.0f);
        if (initialized) {
            const float pixel_x = x - 0.5f, pixel_y = y - 0.5f;
            const int x0 = __float2int_rd(pixel_x), y0 = __float2int_rd(pixel_y);
            const float weight_x = pixel_x - x0, weight_y = pixel_y - y0;
            const int n_pixels = width * height;
            for (int corner = 0; corner < 4; ++corner) {
                const int corner_x = x0 + corner % 2, corner_y = y0 + corner / 2;
                if (corner_x < 0 || corner_x >= width || corner_y < 0 || corner_y >= height) continue;
                const int pixel_idx = corner_y * width + corner_x;
                const float weight = (corner % 2 ? weight_x : 1.0f - weight_x) * (corner / 2 ? weight_y : 1.0f - weight_y);
                rgb += weight * make_float3(rgb_gt[pixel_idx], rgb_gt[n_pixels + pixel_idx], rgb_gt[2 * n_pixels + pixel_idx]);
            }
        }
        rgbs[candidate_idx] = rgb;
    }

    torch::Tensor
    dead_mask_wrapper(
        const torch::Tensor& spatial_means,
        const torch::Tensor& raw_spatial_scales,
        const torch::Tensor& raw_left_isoclinic_rotations,
        const torch::Tensor& raw_right_isoclinic_rotations,
        const torch::Tensor& raw_opacities,
        const torch::Tensor& camera_centers,
        const float raw_opacity_threshold,
        const float min_camera_distance)
    {
        const at::cuda::CUDAGuard device_guard(spatial_means.device());

        const int n_primitives = spatial_means.size(0);
        const int n_cameras = camera_centers.size(0);
        torch::Tensor dead_mask = torch::empty({n_primitives}, torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));

        dead_mask_cu<<<div_round_up(n_primitives, config::block_size_dead_mask), config::block_size_dead_mask, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<float3*>(spatial_means.contiguous().data_ptr<float>()),
            reinterpret_cast<float3*>(raw_spatial_scales.contiguous().data_ptr<float>()),
            reinterpret_cast<float4*>(raw_left_isoclinic_rotations.contiguous().data_ptr<float>()),
            reinterpret_cast<float4*>(raw_right_isoclinic_rotations.contiguous().data_ptr<float>()),
            raw_opacities.contiguous().data_ptr<float>(),
            reinterpret_cast<float3*>(camera_centers.contiguous().data_ptr<float>()),
            dead_mask.data_ptr<bool>(),
            raw_opacity_threshold,
            min_camera_distance,
            n_cameras,
            n_primitives
        );
        CHECK_CUDA(config::debug, "compute_dead_mask")

        return dead_mask;
    }

    std::tuple<torch::Tensor, torch::Tensor>
    color_initialization_targets_wrapper(
        const torch::Tensor& candidates,
        const torch::Tensor& visible,
        const torch::Tensor& spatial_means,
        const torch::Tensor& temporal_means,
        const torch::Tensor& raw_spatial_scales,
        const torch::Tensor& raw_temporal_scales,
        const torch::Tensor& raw_left_isoclinic_rotations,
        const torch::Tensor& raw_right_isoclinic_rotations,
        torch::Tensor& color_init_iterations,
        const torch::Tensor& w2c,
        const torch::Tensor& rgb_gt,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float timestamp,
        const int iteration,
        const int n_iterations)
    {
        const at::cuda::CUDAGuard device_guard(spatial_means.device());

        const int n_candidates = candidates.size(0);
        torch::Tensor initialize = torch::empty({n_candidates}, torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));
        torch::Tensor rgbs = torch::empty({n_candidates, 3}, torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA));

        color_initialization_targets_cu<<<div_round_up(n_candidates, config::block_size_color_initialization_targets), config::block_size_color_initialization_targets, 0, at::cuda::getCurrentCUDAStream()>>>(
            candidates.contiguous().data_ptr<int64_t>(),
            visible.contiguous().data_ptr<bool>(),
            reinterpret_cast<float3*>(spatial_means.contiguous().data_ptr<float>()),
            temporal_means.contiguous().data_ptr<float>(),
            reinterpret_cast<float3*>(raw_spatial_scales.contiguous().data_ptr<float>()),
            raw_temporal_scales.contiguous().data_ptr<float>(),
            reinterpret_cast<float4*>(raw_left_isoclinic_rotations.contiguous().data_ptr<float>()),
            reinterpret_cast<float4*>(raw_right_isoclinic_rotations.contiguous().data_ptr<float>()),
            color_init_iterations.data_ptr<int>(),
            reinterpret_cast<float4*>(w2c.contiguous().data_ptr<float>()),
            rgb_gt.contiguous().data_ptr<float>(),
            initialize.data_ptr<bool>(),
            reinterpret_cast<float3*>(rgbs.data_ptr<float>()),
            focal_x,
            focal_y,
            center_x,
            center_y,
            timestamp,
            iteration,
            n_iterations,
            rgb_gt.size(2),
            rgb_gt.size(1),
            n_candidates
        );
        CHECK_CUDA(config::debug, "compute_color_initialization_targets")

        return {initialize, rgbs};
    }

}
