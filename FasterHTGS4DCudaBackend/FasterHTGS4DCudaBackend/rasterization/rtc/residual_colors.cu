// jit-compiled residual colors kernel of the 4d ray-splat renderer: evaluates the view-dependent color residual of the
// indexed primitives seen from the camera with the calls and inputs of preprocess_forward.cu; the token preamble,
// helper_math.h, appearance_params.h, preprocess_common.cuh, and the selected appearance file are prepended by the
// loader (plus, for the neural model, the tcnn-generated eval_model)
// JIT_KERNEL_NAME expands to residual_colors_{sh|sv|nasg|nasgabor|neural|sb}_m0_cu

__global__ void JIT_KERNEL_NAME(
    const int64_t* __restrict__ indices,
    const float3* __restrict__ spatial_means,
    const faster_htgs4d::AppearanceInputs appearance,
    const float3* __restrict__ cam_position_tensor,
    float3* __restrict__ residual_colors,
    const uint32_t n_indices,
    const uint32_t appearance_degree,
    const float timestamp)
{
    using namespace faster_htgs4d;
    const uint32_t thread_idx = blockIdx.x * blockDim.x + threadIdx.x;

    bool active = true;
    uint32_t idx = thread_idx;
    if (idx >= n_indices) {
        active = false;
        idx = n_indices - 1;
    }

    const uint32_t primitive_idx = static_cast<uint32_t>(indices[idx]);
    const float3 spatial_mean = spatial_means[primitive_idx];
    const float3 cam_position = cam_position_tensor[0];

#if JIT_APPEARANCE_MODEL == 1
    const float3 residual = sh_residual(
        reinterpret_cast<const float3*>(appearance.residual_params),
        spatial_mean, cam_position,
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 2
    const float3 residual = sv_residual(
        appearance.residual_params,
        spatial_mean, cam_position,
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 3
    const float3 residual = nasg_residual(
        appearance.residual_params,
        spatial_mean, cam_position,
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 4
    const float3 residual = nasgabor_residual(
        appearance.residual_params,
        spatial_mean, cam_position,
        primitive_idx, appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 5
    // residual mlp evaluation where all lanes must participate (warp-cooperative mma)
    tvec<__half, 3> mlp_output;
    const float3 residual = neural_residual(
        appearance,
        spatial_mean, cam_position,
        timestamp,
        nullptr,
        mlp_output,
        primitive_idx,
        appearance_degree
    );
#elif JIT_APPEARANCE_MODEL == 6
    const float3 residual = sb_residual(
        appearance.residual_params,
        spatial_mean, cam_position,
        primitive_idx, appearance_degree
    );
#endif

    if (active) residual_colors[idx] = residual;
}
