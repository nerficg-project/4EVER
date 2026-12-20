"""FasterHTGS4D/Loss.py"""

import torch
import torchmetrics

from Framework import ConfigParameterList
from Optim.Losses.Base import BaseLoss
from Methods.FasterHTGS4D.Model import FasterHTGS4DModel
from CudaUtils.GaussianSplattingLoss import gaussian_splatting_loss


def alpha_regularization(alpha: torch.Tensor | None) -> torch.Tensor:
    """Pushes the rendered alpha towards zero or one (mean of -alpha * log(alpha))."""
    if alpha is None:
        return torch.tensor(0.0)
    x = alpha.clamp(min=1e-6, max=1.0 - 1e-6)
    return (-x * torch.log(x)).mean()


def confidence_regularization(confidence: torch.Tensor | None) -> torch.Tensor:
    """Keeps the rendered confidences from vanishing (mean of -log(confidence))."""
    if confidence is None:
        return torch.tensor(0.0)
    return -confidence.log().mean()


class FasterHTGS4DLoss(BaseLoss):
    def __init__(self, loss_config: ConfigParameterList, model: FasterHTGS4DModel) -> None:
        super().__init__()
        self.add_loss_metric('L1_Color', lambda l1: l1, loss_config.LAMBDA_L1)
        self.add_loss_metric('DSSIM_Color', lambda dssim: dssim, loss_config.LAMBDA_DSSIM)
        self.add_loss_metric('OPACITY_REGULARIZATION', model.gaussians.opacity_regularization_loss, loss_config.LAMBDA_OPACITY_REGULARIZATION)
        self.add_loss_metric('SCALE_REGULARIZATION', model.gaussians.scale_regularization_loss, loss_config.LAMBDA_SCALE_REGULARIZATION)
        if model.gaussians.confidences is None:
            self.add_loss_metric('CONFIDENCE_REGULARIZATION', lambda: 0.0, 0.0)
        else:
            self.add_loss_metric('CONFIDENCE_REGULARIZATION', confidence_regularization, loss_config.LAMBDA_CONFIDENCE_REGULARIZATION)
        if model.background_model is None:
            self.add_loss_metric('ALPHA_REGULARIZATION', lambda: 0.0, 0.0)
        else:
            self.add_loss_metric('ALPHA_REGULARIZATION', alpha_regularization, loss_config.LAMBDA_ALPHA_REGULARIZATION)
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
        confidence: torch.Tensor | None = None,
        structural_error_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """A given confidence map weights the color loss, a given structural error map is filled with the per-pixel DSSIM."""
        if confidence is not None:
            confidence = confidence.clamp(1e-3, 5.0)
        l1, dssim = gaussian_splatting_loss(input, target, confidence, dssim_map=structural_error_map)
        return super().forward({
            'L1_Color': {'l1': l1},
            'DSSIM_Color': {'dssim': dssim},
            'OPACITY_REGULARIZATION': {},
            'SCALE_REGULARIZATION': {},
            'CONFIDENCE_REGULARIZATION': {'confidence': confidence},
            'ALPHA_REGULARIZATION': {'alpha': alpha},
            'PPISP_REGULARIZATION': {},
            'PSNR': {'preds': input, 'target': target, 'data_range': 1.0}
        })
