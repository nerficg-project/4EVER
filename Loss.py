"""FEVER4D/Loss.py"""

import torch
import torchmetrics

from Framework import ConfigParameterList
from Optim.Losses.Base import BaseLoss
from Methods.FEVER4D.Model import FEVER4DModel
from CudaUtils.GaussianSplattingLoss import gaussian_splatting_loss


def alpha_regularization(input: torch.Tensor | None) -> torch.Tensor | float:
    if input is None:
        return torch.tensor(0.0)
    x = input.clamp(min=1e-6, max=1.0 - 1e-6)
    return (-x * torch.log(x)).mean()


def distortion_loss(input: torch.Tensor | None) -> torch.Tensor | float:
    """Mean of the per-pixel mip-NeRF 360 distortion map rendered by the backend (render mode 3 or 4)."""
    if input is None:
        return torch.tensor(0.0)
    return input.mean()


def color_variance_loss(input: torch.Tensor | None) -> torch.Tensor | float:
    """Mean of the per-pixel color variance map rendered by the backend (CoMe, https://arxiv.org/abs/2603.24725; render modes 0, 3, and 4)."""
    if input is None:
        return torch.tensor(0.0)
    return input.mean()


class FEVER4DLoss(BaseLoss):
    def __init__(self, loss_config: ConfigParameterList, model: FEVER4DModel) -> None:
        super().__init__()
        self.add_loss_metric('L1_Color', lambda l1: l1, loss_config.LAMBDA_L1)
        self.add_loss_metric('DSSIM_Color', lambda dssim: dssim, loss_config.LAMBDA_DSSIM)
        if model.primitives.confidences is not None:
            self.add_loss_metric('CONFIDENCE_REGULARIZATION', torch.mean, 0.075)
        self.add_loss_metric('OPACITY_REGULARIZATION', model.primitives.opacity_regularization_loss, loss_config.LAMBDA_OPACITY_REGULARIZATION)
        self.add_loss_metric('SCALE_REGULARIZATION', model.primitives.scale_regularization_loss, loss_config.LAMBDA_SCALE_REGULARIZATION)
        self.add_loss_metric('DISTORTION', distortion_loss, loss_config.LAMBDA_DISTORTION)
        self.add_loss_metric('COLOR_VARIANCE', color_variance_loss, loss_config.LAMBDA_COLOR_VARIANCE)
        if model.background_model is None:
            self.add_loss_metric('ALPHA_REGULARIZATION', lambda: 0.0, 0.0)
        else:
            self.add_loss_metric('ALPHA_REGULARIZATION', alpha_regularization, 0.001)
        if model.ppisp is None:
            self.add_loss_metric('PPISP_REGULARIZATION', lambda: 0.0, 0.0)
        else:
            self.add_loss_metric('PPISP_REGULARIZATION', model.ppisp.model.get_regularization_loss, 1.0)
        self.add_quality_metric('PSNR', torchmetrics.functional.image.peak_signal_noise_ratio)

    def forward(
        self,
        input: torch.Tensor,
        target: torch.Tensor,
        alpha: torch.Tensor | None = None,
        distortion: torch.Tensor | None = None,
        confidence: torch.Tensor | None = None,
        structural_error_map: torch.Tensor | None = None,
        color_variance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """A given confidence map weights the color loss, a given structural error map is filled with the per-pixel DSSIM."""
        confidence_regularization = torch.zeros(1)
        if confidence is not None:
            confidence = confidence.clamp(1e-3, 5.0)
            confidence_regularization = -confidence.log()
        l1, dssim = gaussian_splatting_loss(input, target, confidence, dssim_map=structural_error_map)
        return super().forward({
            'L1_Color': {'l1': l1},
            'DSSIM_Color': {'dssim': dssim},
            'CONFIDENCE_REGULARIZATION': {'input': confidence_regularization},
            'ALPHA_REGULARIZATION': {'input': alpha},
            'OPACITY_REGULARIZATION': {},
            'SCALE_REGULARIZATION': {},
            'DISTORTION': {'input': distortion},
            'COLOR_VARIANCE': {'input': color_variance},
            'PPISP_REGULARIZATION': {},
            'PSNR': {'preds': input, 'target': target, 'data_range': 1.0}
        })
