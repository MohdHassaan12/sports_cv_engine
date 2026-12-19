"""Unified object detection abstraction supporting Auto fallback, Roboflow Hosted/Self-Hosted API, local RF-DETR, and Mock mode."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .types import Detection


def _normalize_label(raw_label: str, class_aliases: Dict[str, List[str]]) -> str:
    lowered = raw_label.strip().lower()
    for canonical, aliases in class_aliases.items():
        if lowered == canonical.lower() or lowered in [a.lower() for a in aliases]:
            return canonical
    # Built-in COCO fallbacks so pretrained RF-DETR works out of the box on any sport video
    if lowered == "sports ball":
        return "ball"
    if lowered == "person":
        return "player"
    return lowered


class BaseDetector(ABC):
    """Common interface for all object detection backends."""

    def __init__(self, confidence_threshold: float = 0.35, class_aliases: Optional[Dict[str, List[str]]] = None) -> None:
        self.confidence_threshold = confidence_threshold
        self.class_aliases = class_aliases or {}

    @abstractmethod
    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        """Run object detection on a BGR OpenCV frame."""

    def detect_ball_in_roi(
        self,
        frame_bgr: np.ndarray,
        center_xy: Tuple[float, float],
        roi_size: int = 320,
        min_confidence: Optional[float] = None,
    ) -> Optional[Detection]:
        """Zoom into a square ROI around a predicted ball position to recover small/fast balls."""
        h, w = frame_bgr.shape[:2]
        half = roi_size // 2
        cx, cy = int(center_xy[0]), int(center_xy[1])
        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(w, cx + half)
        y2 = min(h, cy + half)
        if (x2 - x1) < 64 or (y2 - y1) < 64:
            return None

        roi = frame_bgr[y1:y2, x1:x2]
        orig_thresh = self.confidence_threshold
        if min_confidence is not None:
            self.confidence_threshold = min_confidence
        try:
            dets = self.detect(roi)
        finally:
            self.confidence_threshold = orig_thresh

        balls = [d for d in dets if d.label == "ball"]
        if not balls:
            return None
        best = max(balls, key=lambda d: d.confidence)
        bx1, by1, bx2, by2 = best.bbox
        return Detection(
            label=best.label,
            confidence=best.confidence,
            bbox=(x1 + bx1, y1 + by1, x1 + bx2, y1 + by2),
            class_id=best.class_id,
        )


class RoboflowHostedDetector(BaseDetector):
    """Connects to a Roboflow workspace fine-tuned RF-DETR model via `inference-sdk`.

    Works with both:
      - Roboflow Serverless Cloud API (`https://serverless.roboflow.com`)
      - Local Roboflow Inference Server (`http://localhost:9001`)
    """

    def __init__(
        self,
        model_id: str,
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
        confidence_threshold: float = 0.35,
        class_aliases: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        super().__init__(confidence_threshold=confidence_threshold, class_aliases=class_aliases)
        self.model_id = model_id
        self.api_key = api_key or os.getenv("ROBOFLOW_API_KEY", "")
        self.api_url = api_url or os.getenv("ROBOFLOW_API_URL", "https://serverless.roboflow.com")

        if not self.model_id:
            raise ValueError(
                "Roboflow model_id is required. Pass --model-id, set it in configs/<sport>.yaml, "
                "or define ROBOFLOW_TENNIS_MODEL_ID / ROBOFLOW_SOCCER_MODEL_ID in .env."
            )
        if not self.api_key and "localhost" not in self.api_url:
            raise ValueError(
                "ROBOFLOW_API_KEY is required for hosted Roboflow inference. "
                "Copy .env.example to .env and add your key from https://app.roboflow.com/settings/api."
            )

        try:
            from inference_sdk import InferenceConfiguration, InferenceHTTPClient
        except ImportError as exc:
            raise ImportError(
                "inference-sdk is not installed. Run: pip install -r requirements.txt"
            ) from exc

        self._client = InferenceHTTPClient(api_url=self.api_url, api_key=self.api_key)
        self._client.configure(InferenceConfiguration(confidence_threshold=self.confidence_threshold))

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        result = self._client.infer(frame_bgr, model_id=self.model_id)
        predictions = result.get("predictions", []) if isinstance(result, dict) else []
        detections: List[Detection] = []
        for pred in predictions:
            conf = float(pred.get("confidence", 0.0))
            if conf < self.confidence_threshold:
                continue
            cx = float(pred["x"])
            cy = float(pred["y"])
            w = float(pred["width"])
            h = float(pred["height"])
            x1, y1, x2, y2 = cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5
            raw_cls = str(pred.get("class", "unknown"))
            detections.append(
                Detection(
                    label=_normalize_label(raw_cls, self.class_aliases),
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    class_id=int(pred.get("class_id", -1)),
                )
            )
        return detections


class LocalRFDETRDetector(BaseDetector):
    """Runs Roboflow's open-source RF-DETR model locally (Apple Silicon MPS / CUDA / CPU).

    Supports both pretrained COCO weights (works out of the box on any video)
    and custom fine-tuned `.pth` checkpoints.
    """

    def __init__(
        self,
        variant: str = "medium",
        weights_path: Optional[str] = None,
        confidence_threshold: float = 0.35,
        class_aliases: Optional[Dict[str, List[str]]] = None,
        custom_class_names: Optional[Dict[int, str]] = None,
    ) -> None:
        super().__init__(confidence_threshold=confidence_threshold, class_aliases=class_aliases)
        try:
            from PIL import Image
            import rfdetr
        except ImportError as exc:
            raise ImportError(
                "rfdetr (and Pillow) must be installed for local RF-DETR inference. "
                "Run: pip install -r requirements.txt"
            ) from exc

        try:
            # Recent rfdetr releases (checked: 1.13.2) ship this as rfdetr.assets.coco_classes;
            # older ones (checked: 1.1.0) as rfdetr.util.coco_classes.
            from rfdetr.assets.coco_classes import COCO_CLASSES
        except ImportError:
            from rfdetr.util.coco_classes import COCO_CLASSES

        self._pil_image = Image
        self._class_names = custom_class_names or COCO_CLASSES

        device = "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
        except ImportError:
            pass

        variant_map = {
            "nano": getattr(rfdetr, "RFDETRNano", None),
            "small": getattr(rfdetr, "RFDETRSmall", None),
            "medium": getattr(rfdetr, "RFDETRMedium", None),
            "large": getattr(rfdetr, "RFDETRLarge", None),
            "base": getattr(rfdetr, "RFDETRBase", None),
        }
        model_cls = variant_map.get(variant.lower()) or getattr(rfdetr, "RFDETRMedium")
        kwargs: Dict[str, Any] = {"device": device}
        if weights_path:
            kwargs["pretrain_weights"] = weights_path

        try:
            self._model = model_cls(**kwargs)
        except TypeError:
            # Fallback if older rfdetr version doesn't accept device kwarg
            self._model = model_cls(pretrain_weights=weights_path) if weights_path else model_cls()

        if hasattr(self._model, "optimize_for_inference"):
            try:
                self._model.optimize_for_inference()
            except Exception:
                pass

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        rgb = frame_bgr[:, :, ::-1]
        pil_img = self._pil_image.fromarray(rgb)
        sv_detections = self._model.predict(pil_img, threshold=self.confidence_threshold)

        detections: List[Detection] = []
        if sv_detections is None or len(sv_detections) == 0:
            return detections

        class_names_data = getattr(sv_detections, "data", {}).get("class_name")
        for idx in range(len(sv_detections)):
            x1, y1, x2, y2 = [float(v) for v in sv_detections.xyxy[idx]]
            conf = float(sv_detections.confidence[idx]) if sv_detections.confidence is not None else 1.0
            cid = int(sv_detections.class_id[idx]) if sv_detections.class_id is not None else -1
            if class_names_data is not None and idx < len(class_names_data):
                raw_label = str(class_names_data[idx])
            else:
                raw_label = str(self._class_names.get(cid, f"class_{cid}"))
            detections.append(
                Detection(
                    label=_normalize_label(raw_label, self.class_aliases),
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    class_id=cid,
                )
            )
        return detections


class MockDetector(BaseDetector):
    """Deterministic synthetic detector for offline unit/smoke testing without GPUs or API keys."""

    def __init__(self, sport: str = "soccer", class_aliases: Optional[Dict[str, List[str]]] = None) -> None:
        super().__init__(confidence_threshold=0.1, class_aliases=class_aliases)
        self.sport = sport.lower()
        self._frame_count = 0

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        h, w = frame_bgr.shape[:2]
        t = self._frame_count
        self._frame_count += 1

        if self.sport == "soccer":
            net_bbox = (w * 0.14, h * 0.45, w * 0.72, h * 0.62)
            # Ball at rest for 15 frames, then a kick that reaches the goal in ~0.4 s
            progress = min(1.0, max(0.0, (t - 15) / 12.0))
            bx = w * (0.76 - 0.50 * progress)
            by = h * (0.60 - 0.08 * np.sin(progress * np.pi) - 0.04 * progress)
            r = max(10.0, 28.0 - 14.0 * progress)
            return [
                Detection(label="net", confidence=0.96, bbox=net_bbox, class_id=0),
                Detection(label="ball", confidence=0.92, bbox=(bx - r, by - r, bx + r, by + r), class_id=1),
                Detection(label="player", confidence=0.95, bbox=(w * 0.35, h * 0.32, w * 0.55, h * 0.64), class_id=2),
            ]

        if self.sport == "basketball":
            hoop_bbox = (w * 0.35, h * 0.12, w * 0.55, h * 0.18)
            cycle = t % 50
            progress = cycle / 50.0
            if progress < 0.4:
                p = progress / 0.4
                bx = w * (0.75 - 0.30 * p)
                by = h * (0.55 - 0.40 * p)
            elif progress < 0.6:
                p = (progress - 0.4) / 0.2
                bx = w * (0.45 - 0.02 * p)
                by = h * (0.15 - 0.02 * np.sin(p * np.pi))
            else:
                p = (progress - 0.6) / 0.4
                bx = w * (0.43 + 0.02 * p)
                by = h * (0.15 + 0.45 * p)
            r = max(8.0, 22.0 - 6.0 * abs(progress - 0.5))
            return [
                Detection(label="hoop", confidence=0.95, bbox=hoop_bbox, class_id=0),
                Detection(label="ball", confidence=0.92, bbox=(bx - r, by - r, bx + r, by + r), class_id=1),
                Detection(label="player", confidence=0.96, bbox=(w * 0.65, h * 0.30, w * 0.85, h * 0.65), class_id=2),
            ]

        if self.sport == "cricket":
            stumps_bbox = (w * 0.42, h * 0.78, w * 0.58, h * 0.90)
            cycle = t % 40
            progress = cycle / 40.0
            if progress < 0.65:
                p = progress / 0.65
                bx = w * (0.50 + 0.03 * np.sin(p * np.pi))
                by = h * (0.10 + 0.55 * p)
            elif progress < 0.72:
                p = (progress - 0.65) / 0.07
                bx = w * 0.52
                by = h * (0.65 - 0.04 * np.sin(p * np.pi))
            else:
                p = (progress - 0.72) / 0.28
                bx = w * (0.52 - 0.04 * p)
                by = h * (0.65 + 0.20 * p)
            r = max(6.0, 14.0 - 5.0 * progress)
            dets = [
                Detection(label="stumps", confidence=0.95, bbox=stumps_bbox, class_id=0),
                Detection(label="ball", confidence=0.91, bbox=(bx - r, by - r, bx + r, by + r), class_id=1),
            ]
            if progress < 0.3:
                dets.append(Detection(label="player", confidence=0.93, bbox=(w * 0.40, h * 0.05, w * 0.60, h * 0.35), class_id=2))
            return dets

        if self.sport == "badminton":
            cycle = t % 24
            progress = cycle / 24.0
            going_right = progress < 0.5
            p = (progress * 2.0) if going_right else ((1.0 - progress) * 2.0)
            bx = w * (0.15 + 0.70 * p)
            by = h * (0.40 - 0.18 * np.sin(p * np.pi))
            r = 8.0
            return [
                Detection(label="ball", confidence=0.90, bbox=(bx - r, by - r, bx + r, by + r), class_id=0),
                Detection(label="player", confidence=0.95, bbox=(w * 0.60, h * 0.25, w * 0.80, h * 0.60), class_id=1),
            ]

        phase = (t % 30) / 30.0
        going_to_wall = phase < 0.5
        p = (phase * 2.0) if going_to_wall else ((1.0 - phase) * 2.0)
        bx = w * (0.78 - 0.42 * p)
        by = h * (0.48 - 0.22 * p - 0.06 * np.sin(p * np.pi))
        r = 12.0
        return [
            Detection(label="ball", confidence=0.91, bbox=(bx - r, by - r, bx + r, by + r), class_id=0),
            Detection(label="player", confidence=0.96, bbox=(w * 0.68, h * 0.20, w * 0.90, h * 0.56), class_id=1),
        ]


def create_detector(
    config: Dict[str, Any],
    sport: str,
    backend_override: Optional[str] = None,
    model_id_override: Optional[str] = None,
) -> BaseDetector:
    """Factory that builds the configured detector backend.

    Supports `backend: auto` (default when roboflow key/model_id is unset):
    uses Roboflow Hosted if credentials + model_id exist, otherwise local RF-DETR.
    """
    det_cfg = config.get("detector", {})
    backend = (backend_override or det_cfg.get("backend", "auto")).lower()
    conf = float(det_cfg.get("confidence_threshold", 0.35))
    aliases = det_cfg.get("class_aliases", {})

    if backend == "mock":
        return MockDetector(sport=sport, class_aliases=aliases)

    env_var = f"ROBOFLOW_{sport.upper()}_MODEL_ID"
    model_id = model_id_override or det_cfg.get("roboflow_model_id") or os.getenv(env_var, "")
    api_key = os.getenv("ROBOFLOW_API_KEY", "")

    if backend == "auto":
        if model_id and api_key:
            backend = "roboflow"
        else:
            backend = "rfdetr"

    if backend == "roboflow":
        return RoboflowHostedDetector(
            model_id=model_id,
            confidence_threshold=conf,
            class_aliases=aliases,
        )

    if backend == "rfdetr":
        env_weights = os.getenv(f"LOCAL_{sport.upper()}_WEIGHTS", "")
        weights_path = det_cfg.get("weights_path") or env_weights or None
        return LocalRFDETRDetector(
            variant=det_cfg.get("rfdetr_variant", "medium"),
            weights_path=weights_path,
            confidence_threshold=conf,
            class_aliases=aliases,
        )

    raise ValueError(f"Unsupported detector backend '{backend}'. Choose: auto, roboflow, rfdetr, or mock.")
