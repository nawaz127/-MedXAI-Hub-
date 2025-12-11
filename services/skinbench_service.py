# services/skinbench_service.py
# -------------------------------------------------------------------
# SkinBench multilayer service (L1→L2→L3) with Grad-CAM style
# matching Brain MRI & Lung CT (uses src.utils.gradcam_utils).
# -------------------------------------------------------------------

from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
import torchvision.transforms as T

from models_checkpoints.skinbench.resnet_model import ResNet50
from models_checkpoints.skinbench.DenseNet121 import DenseNet121Medical
from models_checkpoints.skinbench.gradcam_utils import get_cam, overlay_cam  # SAME as MRI/CT

device = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_TAU = 0.70

# ------------ Labels (same as your old script) ------------

CLASSES_ALL9 = [
    "Acne",
    "Bacterial/Impetigo",
    "Eczema",
    "Fungal",
    "Normal",
    "Pigmentation",
    "Pox",
    "Psoriasis",
    "Scabies",
]

L2_LABELS = [c for c in CLASSES_ALL9 if c != "Normal"]

SUBCLASS_LABELS = [
    "Atopic Dermatitis",
    "Seborrhoeic Dermatitis",  # Eczema (2)
    "Candidiasis",
    "Tinea",                   # Fungal (2)
    "Chickenpox",
    "Monkeypox",               # Pox (2)
]

ROUTE_SUBSETS = {
    "Eczema": {"idx": [0, 1], "title": "Eczema subclasses"},
    "Fungal": {"idx": [2, 3], "title": "Fungal subclasses"},
    "Pox": {"idx": [4, 5], "title": "Pox subclasses"},
}


class SkinBenchService:
    """
    Full L1→L2→L3 routing for SkinBench with CT/MRI-style Grad-CAM.

    service = SkinBenchService(Path("models_checkpoints"))
    out = service.predict_full(pil_img, tau=0.7, with_gradcam=True)

    out = {
      "L1": {...},      # always
      "L2": {...}|None,
      "L3": {...}|None
    }
    """

    def __init__(self, checkpoints_root: Path):
        skin_root = checkpoints_root / "skinbench"

        # ---------- Models ----------
        # L1: ResNet50, 2 classes [Normal, Abnormal]
        self.l1 = ResNet50(num_classes=2).to(device)
        l1_ckpt = torch.load(skin_root / "L1_resnet_50.pt", map_location=device)
        if isinstance(l1_ckpt, dict) and "model_state_dict" in l1_ckpt:
            l1_ckpt = l1_ckpt["model_state_dict"]
        self.l1.load_state_dict(l1_ckpt, strict=False)
        self.l1.eval()
        self.l1_target_layer = self.l1.backbone.layer4  # last conv block

        # L2: DenseNet121Medical, 8 abnormal classes
        self.l2 = DenseNet121Medical(num_classes=len(L2_LABELS)).to(device)
        l2_ckpt = torch.load(skin_root / "L2_densenet.pt", map_location=device)
        if isinstance(l2_ckpt, dict) and "model_state_dict" in l2_ckpt:
            l2_ckpt = l2_ckpt["model_state_dict"]
        self.l2.load_state_dict(l2_ckpt, strict=False)
        self.l2.eval()
        self.l2_target_layer = self.l2.backbone.features.denseblock4

        # L3: DenseNet121Medical, 6 subclasses
        self.l3 = DenseNet121Medical(num_classes=len(SUBCLASS_LABELS)).to(device)
        l3_ckpt = torch.load(skin_root / "L3_densenet.pt", map_location=device)
        if isinstance(l3_ckpt, dict) and "model_state_dict" in l3_ckpt:
            l3_ckpt = l3_ckpt["model_state_dict"]
        self.l3.load_state_dict(l3_ckpt, strict=False)
        self.l3.eval()
        self.l3_target_layer = self.l3.backbone.features.denseblock4

        # ---------- Preprocessing ----------
        self.transform = T.Compose(
            [
                T.Resize((256, 256)),
                T.ToTensor(),
                T.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    # ---------------- Internal helpers ----------------

    def _preprocess(self, img: Image.Image):
        """
        Returns:
          pil_resized: 256x256 RGB image (PIL)
          x:           (1, C, 256, 256) tensor on device
        """
        pil_resized = img.convert("RGB").resize((256, 256))
        x = self.transform(pil_resized).unsqueeze(0).to(device)
        return pil_resized, x

    def _gradcam_overlay(
        self,
        model: torch.nn.Module,
        target_layer,
        pil_resized: Image.Image,
        x: torch.Tensor,
        target_index: int,
    ) -> np.ndarray:
        """
        Use SAME Grad-CAM style as MRI/CT:
          grayscale_cam = get_cam(...)(input_tensor=x)[0]
          overlay = overlay_cam(np.array(pil_resized), grayscale_cam)
        """
        cam_fn = get_cam(model, [target_layer], is_vit=False)
        grayscale_cam = cam_fn(input_tensor=x)[0]  # HxW float [0,1]
        overlay = overlay_cam(np.array(pil_resized), grayscale_cam)  # uint8, HxWx3
        return overlay

    # ---------------- Public API ----------------

    def predict_full(
        self,
        img: Image.Image,
        tau: float = DEFAULT_TAU,
        with_gradcam: bool = True,
    ) -> Dict[str, Optional[Dict[str, Any]]]:
        """
        Run the full L1→L2→L3 pipeline.

        Returns dict with keys "L1", "L2", "L3"; L2/L3 can be None.
        """
        pil_resized, x = self._preprocess(img)

        # ===== L1: Normal vs Abnormal =====
        with torch.inference_mode():
            logits_l1 = self.l1(x)
            probs_l1 = F.softmax(logits_l1, dim=1)[0]

        p_normal = float(probs_l1[0].item())
        l1_pred = "Normal" if p_normal >= tau else "Abnormal"
        l1_idx = 0 if l1_pred == "Normal" else 1

        l1_result: Dict[str, Any] = {
            "level": "L1",
            "pred_class": l1_pred,
            "pred_index": l1_idx,
            "confidence": float(probs_l1[l1_idx].item()),
            "p_normal": p_normal,
            "threshold_tau": float(tau),
            "probabilities": {
                "Normal": float(probs_l1[0].item()),
                "Abnormal": float(probs_l1[1].item()),
            },
        }

        if with_gradcam:
            overlay1 = self._gradcam_overlay(
                self.l1, self.l1_target_layer, pil_resized, x, l1_idx
            )
            l1_result["gradcam"] = overlay1  # uint8 HxWx3

        # If Normal, stop here
        if l1_pred == "Normal":
            return {"L1": l1_result, "L2": None, "L3": None}

        # ===== L2: 8 abnormal diseases =====
        with torch.inference_mode():
            logits_l2 = self.l2(x)
            probs_l2 = F.softmax(logits_l2, dim=1)[0].cpu().numpy()

        idx_l2 = int(np.argmax(probs_l2))
        l2_label = L2_LABELS[idx_l2]
        l2_conf = float(probs_l2[idx_l2])

        l2_result: Dict[str, Any] = {
            "level": "L2",
            "pred_class": l2_label,
            "pred_index": idx_l2,
            "confidence": l2_conf,
            "probabilities": {
                L2_LABELS[i]: float(probs_l2[i]) for i in range(len(L2_LABELS))
            },
        }

        if with_gradcam:
            overlay2 = self._gradcam_overlay(
                self.l2, self.l2_target_layer, pil_resized, x, idx_l2
            )
            l2_result["gradcam"] = overlay2

        # ===== L3: subclasses (Eczema / Fungal / Pox only) =====
        l3_result: Optional[Dict[str, Any]] = None

        if l2_label in ROUTE_SUBSETS:
            subset = ROUTE_SUBSETS[l2_label]
            idx_subset = subset["idx"]

            with torch.inference_mode():
                logits_l3 = self.l3(x)
                probs_l3 = F.softmax(logits_l3, dim=1)[0].cpu().numpy()

            local_probs = probs_l3[idx_subset]
            local_k = int(np.argmax(local_probs))
            idx_l3 = idx_subset[local_k]
            l3_label = SUBCLASS_LABELS[idx_l3]
            l3_conf = float(local_probs[local_k])

            prob_subset = {
                SUBCLASS_LABELS[i]: float(probs_l3[i]) for i in idx_subset
            }

            l3_result = {
                "level": "L3",
                "pred_class": l3_label,
                "pred_index": idx_l3,
                "confidence": l3_conf,
                "parent_l2_class": l2_label,
                "probabilities": prob_subset,
            }

            if with_gradcam:
                overlay3 = self._gradcam_overlay(
                    self.l3, self.l3_target_layer, pil_resized, x, idx_l3
                )
                l3_result["gradcam"] = overlay3

        return {"L1": l1_result, "L2": l2_result, "L3": l3_result}
