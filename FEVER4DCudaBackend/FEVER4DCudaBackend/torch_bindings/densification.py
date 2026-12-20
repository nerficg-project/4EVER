import torch

from FEVER4DCudaBackend import _C


def compute_dead_mask(
    spatial_means: torch.Tensor,
    raw_spatial_scales: torch.Tensor,
    raw_left_isoclinic_rotations: torch.Tensor,
    raw_right_isoclinic_rotations: torch.Tensor,
    raw_opacities: torch.Tensor,
    camera_centers: torch.Tensor,
    raw_opacity_threshold: float,
    min_camera_distance: float,
) -> torch.Tensor:
    return _C.compute_dead_mask(
        spatial_means, raw_spatial_scales, raw_left_isoclinic_rotations, raw_right_isoclinic_rotations, raw_opacities, camera_centers,
        raw_opacity_threshold, min_camera_distance,
    )


def compute_color_initialization_targets(
    candidates: torch.Tensor,
    visible: torch.Tensor,
    spatial_means: torch.Tensor,
    temporal_means: torch.Tensor,
    raw_spatial_scales: torch.Tensor,
    raw_temporal_scales: torch.Tensor,
    raw_left_isoclinic_rotations: torch.Tensor,
    raw_right_isoclinic_rotations: torch.Tensor,
    color_init_iterations: torch.Tensor,
    w2c: torch.Tensor,
    rgb_gt: torch.Tensor,
    focal_x: float,
    focal_y: float,
    center_x: float,
    center_y: float,
    timestamp: float,
    iteration: int,
    n_iterations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _C.compute_color_initialization_targets(
        candidates, visible, spatial_means, temporal_means, raw_spatial_scales, raw_temporal_scales, raw_left_isoclinic_rotations, raw_right_isoclinic_rotations,
        color_init_iterations, w2c, rgb_gt, focal_x, focal_y, center_x, center_y, timestamp, iteration, n_iterations,
    )
