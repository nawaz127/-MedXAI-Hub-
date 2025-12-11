# services/lung_ct_service.py
# -----------------------------------------------------------------------------
# Lung CT Service — wraps your old 3-model Grad-CAM app logic into a backend
# service that:
#   - loads ResNet50 / ViT-B/16 / ResViT from disk checkpoints
#   - handles trained-order → display-order mapping
#   - supports temperature-aware checkpoints
#   - returns predictions + Grad-CAM overlay as a numpy image
# -----------------------------------------------------------------------------

import json
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
import torchvision.transforms as T

from models_checkpoints.lung_ct.models.resnet import build_resnet
from models_checkpoints.lung_ct.models.vit import build_vit
from models_checkpoints.lung_ct.models.resvit import ResViTClassifier
from models_checkpoints.lung_ct.utils.gradcam_utils import get_cam, overlay_cam  # uses your original Grad-CAM utils


device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- Label order handling (same idea as old script) ----------------

# How the model was trained (logits dimension order)
DEFAULT_TRAINED_ORDER = ["Benign", "Malignant", "Normal"]

# How we want to display to user (fixed here for the hub)
DISPLAY_LABELS = ["Normal", "Benign", "Malignant"]


def reorder_prob(prob: np.ndarray,
                 trained_order: List[str],
                 display_order: List[str]) -> np.ndarray:
    """
    Reorder probability vector from trained_order → display_order.
    """
    idx = [trained_order.index(cls) for cls in display_order]
    return prob[idx]


def vit_last_block(m):
    """Helper from your old app: get ViT last block for Grad-CAM."""
    if hasattr(m, "encoder"):
        last = m.encoder.layers[-1]
        return getattr(last, "ln_1", last)
    # fallback for other ViT impls
    return m.transformer.encoder.layers[-1]


def build_model(model_key: str, num_classes: int):
    """
    Same build logic as your original app.
    Returns (model, target_layers, is_vit).
    """
    if model_key == "resnet":
        m = build_resnet(num_classes, pretrained=False)
        target_layers = [m.layer4[-1]]
        is_vit = False
    elif model_key == "vit":
        m = build_vit(num_classes, pretrained=False)
        target_layers = [vit_last_block(m)]
        is_vit = True
    else:  # "resvit"
        m = ResViTClassifier(num_classes=num_classes, pretrained=False)
        # default Grad-CAM from CNN branch; ViT option handled separately
        target_layers = [m.backbone.res4]
        is_vit = False
    return m.to(device), target_layers, is_vit


def pick_resvit_targets(m, cam_mode: str):
    """
    Choose ResViT Grad-CAM source:
      cam_mode == "vit"  → ViT last block
      else               → CNN last conv
    """
    if cam_mode == "vit":
        return [m.backbone.vit_last], True
    return [m.backbone.res4], False


# ---------------- Model wrapper ----------------

class LungCTModelWrapper:
    """
    Wraps a single CT model (ResNet / ViT / ResViT) with:
      - loading from checkpoint
      - optional temperature scaling
      - prediction + Grad-CAM overlay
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
        ckpt_path: path to .pt checkpoint
        trained_order: class order in training
        display_labels: order to show to user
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

        # Handle ResViT special CAM routing
        if model_key == "resvit":
            target_layers, is_vit = pick_resvit_targets(
                self.model, "vit" if cam_mode_resvit.lower().startswith("vit") else "cnn"
            )

        self.target_layers = target_layers
        self.is_vit = is_vit

        # Load checkpoint (supports temperature-aware dicts)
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
        Returns (pil_resized_224, tensor[1,C,224,224])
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
            # Grad-CAM overlay (HxWx3 uint8 numpy array)
            "gradcam": overlay_img,
        }


# ---------------- Service wrapper ----------------

class LungCTService:
    """
    High-level service used by MedXAI Hub.

    Assumes checkpoints under:
        models_checkpoints/lung_ct/
            resnet_50.pt
            vit.pt
            res_vit.pt
    and (optionally) an evaluation.json with a "classes" list
    describing the trained order.
    """

    def __init__(self, checkpoints_root: Path):
        lung_root = checkpoints_root / "lung_ct"
        self.root = lung_root

        # detect trained order from evaluation.json if available
        self.trained_order = self._load_trained_order(lung_root)
        self.display_labels = DISPLAY_LABELS

        self.models: Dict[str, LungCTModelWrapper] = {}

        # ResNet50
        rn_ckpt = lung_root / "resnet_50.pt"
        if rn_ckpt.exists():
            self.models["ResNet50"] = LungCTModelWrapper(
                name="ResNet50",
                ckpt_path=rn_ckpt,
                trained_order=self.trained_order,
                display_labels=self.display_labels,
            )

        # ViT-B/16
        vit_ckpt = lung_root / "vit.pt"
        if vit_ckpt.exists():
            self.models["ViT-B/16"] = LungCTModelWrapper(
                name="ViT-B/16",
                ckpt_path=vit_ckpt,
                trained_order=self.trained_order,
                display_labels=self.display_labels,
            )

        # ResViT (default CAM from CNN branch; change cam_mode_resvit="vit" if you prefer)
        rvt_ckpt = lung_root / "res_vit.pt"
        if rvt_ckpt.exists():
            self.models["ResViT"] = LungCTModelWrapper(
                name="ResViT",
                ckpt_path=rvt_ckpt,
                trained_order=self.trained_order,
                display_labels=self.display_labels,
                cam_mode_resvit="cnn",  # or "vit"
            )

    @staticmethod
    def _load_trained_order(lung_root: Path) -> List[str]:
        """
        Try to read evaluation.json to get trained class order.
        Fallback to DEFAULT_TRAINED_ORDER.
        """
        eval_json = lung_root / "evaluation.json"
        if eval_json.exists():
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

    # --------------- Public API used by streamlit_app.py ---------------

    def available_models(self) -> List[str]:
        return list(self.models.keys())

    def predict(self, img: Image.Image, model_key: str) -> Dict[str, Any]:
        return self.models[model_key].predict(img)

    def predict_with_gradcam(self, img: Image.Image, model_key: str) -> Dict[str, Any]:
        return self.models[model_key].predict_with_gradcam(img)
