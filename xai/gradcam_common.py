# xai/gradcam_common.py
# ------------------------------------------------------------
# Grad-CAM helpers copied from your original SkinBench app:
#   - to_rgb01: de-normalize tensor -> RGB image [0,1]
#   - compute_gradcam: HxW heatmap [0,1]
#   - overlay_cam: blend heatmap + RGB image
# ------------------------------------------------------------

from typing import Optional

import numpy as np
import torch
from matplotlib import cm


def to_rgb01(x_tensor: torch.Tensor) -> np.ndarray:
    """
    De-normalize a single image tensor (C,H,W) and return RGB image [0,1].
    """
    x = x_tensor.detach().cpu().clone()
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    x = (x * std) + mean
    x = x.clamp(0, 1)
    return x.permute(1, 2, 0).numpy()   # H x W x 3


def compute_gradcam(
    model: torch.nn.Module,
    x: torch.Tensor,
    target_layer: torch.nn.Module,
    target_index: Optional[int] = None,
) -> np.ndarray:
    """
    Return Grad-CAM heatmap (HxW in [0,1]) for one image (N=1).
    x: (1, C, H, W)
    """
    model.zero_grad(set_to_none=True)
    feats, grads = {}, {}

    def fwd_hook(_m, _i, o):
        feats["x"] = o

    def bwd_hook(_m, gi, go):
        grads["x"] = go[0]

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    x = x.clone().requires_grad_(True)
    out = model(x)  # (1, num_classes)

    if target_index is None:
        target_index = out.argmax(1).item()

    out[:, target_index].sum().backward()

    g = grads["x"].detach()     # [N, C, H, W]
    f = feats["x"].detach()     # [N, C, H, W]
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = (w * f).sum(dim=1)    # [N, H, W]
    cam = cam.relu()
    cam -= cam.amin(dim=(1, 2), keepdim=True)
    cam /= (cam.amax(dim=(1, 2), keepdim=True) + 1e-6)
    cam = cam[0].cpu().numpy()  # (H, W) in [0,1]

    h1.remove()
    h2.remove()
    return cam


def overlay_cam(
    rgb_img_01: np.ndarray,
    cam_01: np.ndarray,
    alpha: float = 0.35,
    cmap=cm.jet,
) -> np.ndarray:
    """
    Blend RGB image [0,1] with heatmap [0,1] using JET colormap.
    Returns RGB image [0,1].
    """
    from PIL import Image as PILImage

    h, w, _ = rgb_img_01.shape
    cam_img = PILImage.fromarray((cam_01 * 255).astype(np.uint8)).resize(
        (w, h), PILImage.BILINEAR
    )
    cam_01_resized = np.asarray(cam_img).astype(np.float32) / 255.0
    cam_rgb = cmap(cam_01_resized)[..., :3]
    out = (1 - alpha) * rgb_img_01 + alpha * cam_rgb
    return np.clip(out, 0, 1)
