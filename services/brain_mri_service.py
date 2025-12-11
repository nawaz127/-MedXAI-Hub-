# services/brain_mri_service.py
# =============================================================================
# Brain MRI Service — backend for MedXAI Hub
# - Loads ResNet / ViT / ResViT from your existing src.models.*
# - Handles trained-order → display-order mapping
# - Supports temperature-aware checkpoints
# - Uses Grad-CAM via src.utils.gradcam_utils (same as old MRI app)
# - Robust target-layer selection (finds last Conv2d if layer4 not present)
# =============================================================================

from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T

from models_checkpoints.brain_mri.models.resnet import ResNetClassifier
from models_checkpoints.brain_mri.models.vit import ViTClassifier
from models_checkpoints.brain_mri.models.resvit import ResViTClassifier
from models_checkpoints.brain_mri.utils.gradcam_utils import get_cam, overlay_cam  # your existing utils

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- Label order handling ----------------

# How the model was trained (logits dimension order) – from your old MRI app
DEFAULT_TRAINED_ORDER = ["brain_glioma", "brain_menin", "brain_tumor"]

# How we display in the hub (you can rename later if you want nicer names)
DISPLAY_LABELS = DEFAULT_TRAINED_ORDER.copy()


def reorder_prob(prob: np.ndarray,
                 trained_order: List[str],
                 display_order: List[str]) -> np.ndarray:
    """Reorder probability vector from trained_order → display_order."""
    idx = [trained_order.index(cls) for cls in display_order]
    return prob[idx]


# ---------------- Helper: find Grad-CAM target layer ----------------

def find_last_conv_layer(model: nn.Module) -> nn.Module:
    """
    Generic helper: walks through all submodules and returns the **last**
    nn.Conv2d it finds. This avoids depending on attributes like .layer4.
    """
    last_conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last_conv = m
    if last_conv is None:
        raise ValueError("No Conv2d layer found in model for Grad-CAM.")
    return last_conv


def vit_last_block(m):
    """
    Try to find a good ViT block for Grad-CAM.
    If the expected attributes are not present, fall back to the last Conv2d.
    """
    # Case 1: torchvision / huggingface style `encoder.layers`
    if hasattr(m, "encoder") and hasattr(m.encoder, "layers"):
        last = m.encoder.layers[-1]
        return getattr(last, "ln_1", last)

    # Case 2: timm-style `transformer.encoder.layers`
    if hasattr(m, "transformer") and hasattr(m.transformer, "encoder"):
        enc = m.transformer.encoder
        if hasattr(enc, "layers"):
            return enc.layers[-1]

    # Fallback: use last Conv2d in the network for Grad-CAM
    # (most ViT implementations have a patch-embedding Conv2d)
    return find_last_conv_layer(m)



def build_model(model_key: str, num_classes: int):
    """
    Build base model + Grad-CAM target layer.
    Uses build_resnet / build_vit / ResViTClassifier from your src.models,
    but does **not** assume model.layer4 exists.
    """
    if model_key == "resnet":
        m = ResNetClassifier(num_classes, pretrained=False)
        # Robust: automatically find last Conv2d
        target_layers = [find_last_conv_layer(m)]
        is_vit = False

    elif model_key == "vit":
        m = ViTClassifier(num_classes, pretrained=False)
        target_layers = [vit_last_block(m)]
        is_vit = True

    else:  # "resvit"
        m = ResViTClassifier(num_classes=num_classes, pretrained=False)
        # default: CNN branch last conv, we will also allow ViT later
        target_layers = [find_last_conv_layer(m)]
        is_vit = False

    return m.to(device), target_layers, is_vit


def pick_resvit_targets(m, mode_text: str):
    """
    Choose ResViT Grad-CAM source:
      mode_text startswith "ViT" → use ViT block
      else                     → use last Conv2d (CNN)
    """
    if (mode_text or "").lower().startswith("vit"):
        # your ResViT usually exposes backbone.vit_last;
        # if not, fallback to automatic conv search
        if hasattr(m, "backbone") and hasattr(m.backbone, "vit_last"):
            return [m.backbone.vit_last], True
        raise AttributeError("ResViT backbone has no vit_last attribute.")
    # CNN path
    return [find_last_conv_layer(m)], False


# ---------------- Model wrapper ----------------

class BrainMRIModelWrapper:
    """
    Wraps a single MRI model (ResNet / ViT / ResViT) with:
      - loading from checkpoint (raw or temperature-aware)
      - prediction
      - Grad-CAM overlay
    """

    def __init__(
        self,
        name: str,
        ckpt_path: Path,
        trained_order: List[str],
        display_labels: List[str],
        cam_mode_resvit: str = "cnn",  # "cnn" or "vit"
    ):
        """
        name: "ResNet50", "ViT-B/16", or "ResViT"
        ckpt_path: checkpoint path
        trained_order: class order used during training
        display_labels: label order we show to user
        cam_mode_resvit: Grad-CAM source for ResViT ("cnn" or "vit")
        """
        self.name = name
        self.ckpt_path = ckpt_path
        self.trained_order = trained_order
        self.display_labels = display_labels
        self.temperature: Optional[float] = None

        key = name.lower()
        if key == "resnet50":
            model_key = "resnet"
        elif key in ("vit-b/16", "vit-b16", "vit"):
            model_key = "vit"
        else:
            model_key = "resvit"

        self.model, target_layers, is_vit = build_model(
            model_key, num_classes=len(self.trained_order)
        )

        # Handle ResViT special CAM routing (CNN vs ViT)
        if model_key == "resvit":
            target_layers, is_vit = pick_resvit_targets(
                self.model,
                "vit" if cam_mode_resvit.lower().startswith("vit") else "cnn",
            )

        self.target_layers = target_layers
        self.is_vit = is_vit

        # Load checkpoint
        self._load_checkpoint(ckpt_path)

        # Preprocess
        self.transform = T.Compose(
            [
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(
                    [0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225],
                ),
            ]
        )

    def _load_checkpoint(self, ckpt_path: Path):
        """
        Load checkpoint from disk:
          - raw state_dict, or
          - {"state_dict": ..., "temperature": ...}
        """
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if isinstance(ckpt, dict) and "state_dict" in ckpt and "temperature" in ckpt:
            state_dict = ckpt["state_dict"]
            self.temperature = float(ckpt["temperature"])
        else:
            state_dict = ckpt
            self.temperature = None

        self.model.load_state_dict(state_dict, strict=False)
        self.model.to(device)
        self.model.eval()

    def _preprocess(self, img: Image.Image):
        """
        Returns (pil_resized_224, tensor[1,C,224,224]).
        """
        pil224 = img.convert("RGB").resize((224, 224))
        x = self.transform(pil224).unsqueeze(0).to(device)
        return pil224, x

    @torch.inference_mode()
    def _forward(self, x: torch.Tensor) -> np.ndarray:
        logits = self.model(x)
        if self.temperature is not None:
            logits = logits / max(float(self.temperature), 1e-6)
        prob = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        # map to display order
        prob = reorder_prob(prob, self.trained_order, self.display_labels)
        return prob

    def _compute_cam(self, x: torch.Tensor, pil224: Image.Image) -> np.ndarray:
        """
        Returns Grad-CAM overlay image as HxWx3 uint8 (already overlayed).
        """
        cam_fn = get_cam(self.model, self.target_layers, is_vit=self.is_vit)
        grayscale_cam = cam_fn(input_tensor=x)[0]  # HxW float
        overlay = overlay_cam(np.array(pil224), grayscale_cam)  # uint8 overlay
        return overlay

    def predict(self, img: Image.Image) -> Dict[str, Any]:
        """
        Prediction only (no Grad-CAM).
        """
        pil224, x = self._preprocess(img)
        prob = self._forward(x)
        idx = int(np.argmax(prob))
        pred_class = self.display_labels[idx]
        conf = float(prob[idx])

        return {
            "model_name": self.name,
            "pred_class": pred_class,
            "pred_index": idx,
            "confidence": conf,
            "probabilities": {
                self.display_labels[i]: float(prob[i])
                for i in range(len(self.display_labels))
            },
            "temperature": self.temperature,
        }

    def predict_with_gradcam(self, img: Image.Image) -> Dict[str, Any]:
        """
        Prediction + Grad-CAM overlay.
        """
        pil224, x = self._preprocess(img)
        prob = self._forward(x)
        idx = int(np.argmax(prob))
        pred_class = self.display_labels[idx]
        conf = float(prob[idx])

        overlay_img = self._compute_cam(x, pil224)

        return {
            "model_name": self.name,
            "pred_class": pred_class,
            "pred_index": idx,
            "confidence": conf,
            "probabilities": {
                self.display_labels[i]: float(prob[i])
                for i in range(len(self.display_labels))
            },
            "temperature": self.temperature,
            # HxWx3 uint8 numpy array
            "gradcam": overlay_img,
        }


# ---------------- Service wrapper ----------------

class BrainMRIService:
    """
    High-level service used by MedXAI Hub for Brain MRI.

    Expects checkpoints in:
        models_checkpoints/brain_mri/
            resnet_50.pt
            vit.pt
            res_vit.pt

    Optionally: evaluation.json with
        { "classes": ["brain_glioma", "brain_menin", "brain_tumor"] }
    to define the trained class order.
    """

    def __init__(self, checkpoints_root: Path):
        brain_root = checkpoints_root / "brain_mri"
        self.root = brain_root

        # Detect trained order from evaluation.json if available
        self.trained_order = self._load_trained_order(brain_root)
        self.display_labels = DISPLAY_LABELS

        self.models: Dict[str, BrainMRIModelWrapper] = {}

        # ResNet50
        rn_ckpt = brain_root / "resnet_50.pt"
        if rn_ckpt.exists():
            self.models["ResNet50"] = BrainMRIModelWrapper(
                name="ResNet50",
                ckpt_path=rn_ckpt,
                trained_order=self.trained_order,
                display_labels=self.display_labels,
            )

        # ViT-B/16
        vit_ckpt = brain_root / "vit.pt"
        if vit_ckpt.exists():
            self.models["ViT-B/16"] = BrainMRIModelWrapper(
                name="ViT-B/16",
                ckpt_path=vit_ckpt,
                trained_order=self.trained_order,
                display_labels=self.display_labels,
            )

        # ResViT
        rvt_ckpt = brain_root / "res_vit.pt"
        if rvt_ckpt.exists():
            self.models["ResViT"] = BrainMRIModelWrapper(
                name="ResViT",
                ckpt_path=rvt_ckpt,
                trained_order=self.trained_order,
                display_labels=self.display_labels,
                cam_mode_resvit="cnn",  # or "vit"
            )

    @staticmethod
    def _load_trained_order(brain_root: Path) -> List[str]:
        """
        Try to read evaluation.json to get trained class order.
        Fallback to DEFAULT_TRAINED_ORDER.
        """
        eval_json = brain_root / "evaluation.json"
        if eval_json.exists():
            import json
            try:
                data = json.loads(eval_json.read_text())
                maybe = data.get("classes", data)
                if (
                    isinstance(maybe, list)
                    and len(maybe) == 3
                    and all(isinstance(x, str) for x in maybe)
                ):
                    return maybe
            except Exception:
                pass
        return DEFAULT_TRAINED_ORDER

    # --------------- Public API used by app/app.py ---------------

    def available_models(self) -> List[str]:
        return list(self.models.keys())

    def predict(self, img: Image.Image, model_key: str) -> Dict[str, Any]:
        return self.models[model_key].predict(img)

    def predict_with_gradcam(self, img: Image.Image, model_key: str) -> Dict[str, Any]:
        return self.models[model_key].predict_with_gradcam(img)
