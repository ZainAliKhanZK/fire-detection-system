"""Fire and smoke detection using pretrained YOLO weights (no training here)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FIRE = "fire"
SMOKE = "smoke"


def limit_torch_threads(num_threads: int | None = None) -> None:
    """Keep CPU inference and OpenCV from fighting over the same cores.

    By default torch uses every logical core for its intra-op pool. While a
    Streamlit app simultaneously JPEG-encodes frames with OpenCV, both
    libraries oversubscribe the CPU and *everything* slows down several-fold
    (a 150 ms inference can take seconds). Pinning torch to a small thread
    pool leaves cores for capture/display and makes the whole pipeline far
    more responsive on CPU-only machines.
    """
    try:
        import torch

        if num_threads and num_threads > 0:
            torch.set_num_threads(int(num_threads))
            try:
                torch.set_num_interop_threads(1)
            except Exception:
                pass
        else:
            cores = os.cpu_count() or 4
            torch.set_num_threads(max(1, min(cores, 4)))
            try:
                torch.set_num_interop_threads(1)
            except Exception:
                pass
    except Exception:
        pass


class ModelError(RuntimeError):
    """Raised when model weights are missing, unreadable, or have wrong classes."""


@dataclass(frozen=True)
class Detection:
    """One detected object on a frame."""

    class_name: str  # "fire" or "smoke"
    confidence: float  # 0.0 .. 1.0
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels


def build_class_map(names: Any) -> dict[int, str]:
    """Map YOLO class ids to the app's two classes ('fire', 'smoke').

    Accepts either a dict like {0: 'smoke', 1: 'fire'} or a list of names.
    Class names are matched loosely (e.g. 'Fire', 'flame', 'smoke') so the app
    still works with other fire/smoke checkpoints that use similar labels.
    """
    if isinstance(names, dict):
        items = list(names.items())
    else:
        items = list(enumerate(names or []))

    mapping: dict[int, str] = {}
    for key, raw_name in items:
        try:
            class_id = int(key)
        except (TypeError, ValueError):
            continue
        name = str(raw_name).strip().lower()
        if "fire" in name or "flame" in name:
            mapping[class_id] = FIRE
        elif "smoke" in name:
            mapping[class_id] = SMOKE
    return mapping


class FireSmokeDetector:
    """Thin wrapper around an Ultralytics YOLO model pretrained on fire/smoke."""

    def __init__(
        self,
        model_path: Path | str,
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        image_size: int = 640,
        device: str | int | None = None,
    ) -> None:
        limit_torch_threads()
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise ModelError(
                f"Pretrained model weights not found: {self.model_path}\n"
                "Download them with:\n"
                "  python scripts/download_model.py"
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ModelError(
                "The 'ultralytics' package is not installed. "
                "Run: pip install -r requirements.txt"
            ) from exc

        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.image_size = int(image_size)
        self.device = device

        try:
            self.model = YOLO(str(self.model_path))
        except Exception as exc:
            raise ModelError(
                f"Could not load model weights from {self.model_path}: {exc}"
            ) from exc

        raw_names = getattr(self.model, "names", None)
        if raw_names is None:
            inner_model = getattr(self.model, "model", None)
            raw_names = getattr(inner_model, "names", {})
        self.raw_class_names = raw_names or {}
        self.class_map = build_class_map(self.raw_class_names)
        if not self.class_map:
            raise ModelError(
                "The loaded model has no fire or smoke classes. "
                f"Found classes: {self.raw_class_names}"
            )

    @property
    def class_names(self) -> list[str]:
        return sorted(set(self.class_map.values()))

    def predict(self, frame, conf: float | None = None) -> list[Detection]:
        """Run detection on one BGR frame and return fire/smoke detections."""
        threshold = self.confidence_threshold if conf is None else float(conf)
        kwargs: dict[str, Any] = {
            "source": frame,
            "conf": threshold,
            "iou": self.iou_threshold,
            "imgsz": self.image_size,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device

        results = self.model.predict(**kwargs)
        height, width = frame.shape[:2]
        detections: list[Detection] = []

        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                cls_tensor = box.cls[0]
                class_id = int(cls_tensor.item()) if hasattr(cls_tensor, "item") else int(cls_tensor)
                class_name = self.class_map.get(class_id)
                if class_name is None:
                    continue

                conf_tensor = box.conf[0]
                confidence = (
                    float(conf_tensor.item()) if hasattr(conf_tensor, "item") else float(conf_tensor)
                )

                coords_tensor = box.xyxy[0]
                coords = (
                    coords_tensor.tolist() if hasattr(coords_tensor, "tolist") else list(coords_tensor)
                )
                x1, y1, x2, y2 = coords[:4]
                x1 = max(0, min(int(round(x1)), width - 1))
                y1 = max(0, min(int(round(y1)), height - 1))
                x2 = max(0, min(int(round(x2)), width - 1))
                y2 = max(0, min(int(round(y2)), height - 1))

                detections.append(
                    Detection(
                        class_name=class_name,
                        confidence=confidence,
                        box=(x1, y1, x2, y2),
                    )
                )

        detections.sort(key=lambda det: det.confidence, reverse=True)
        return detections


class PersonDetector:
    """COCO YOLOv8n person detector used only for the stove-zone context rules.

    The report uses a COCO-pretrained ``yolov8n.pt`` restricted to class 0
    (``person``). People are detected only to decide whether someone is near
    the stove zone; they are never identified or stored.
    """

    def __init__(
        self,
        model_path: Path | str,
        confidence_threshold: float = 0.40,
        iou_threshold: float = 0.45,
        image_size: int = 640,
        device: str | int | None = None,
    ) -> None:
        limit_torch_threads()
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise ModelError(
                f"Person model weights not found: {self.model_path}\n"
                "Download them with:\n"
                "  python scripts/download_model.py"
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ModelError(
                "The 'ultralytics' package is not installed. "
                "Run: pip install -r requirements.txt"
            ) from exc

        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.image_size = int(image_size)
        self.device = device

        try:
            self.model = YOLO(str(self.model_path))
        except Exception as exc:
            raise ModelError(
                f"Could not load person model weights from {self.model_path}: {exc}"
            ) from exc

        raw_names = getattr(self.model, "names", None)
        if raw_names is None:
            inner_model = getattr(self.model, "model", None)
            raw_names = getattr(inner_model, "names", {})
        if isinstance(raw_names, dict):
            items = list(raw_names.items())
        else:
            items = list(enumerate(raw_names or []))
        self.person_class_ids = sorted(
            {
                int(key)
                for key, value in items
                if str(value).strip().lower() == "person"
                and str(key).lstrip("-").isdigit()
            }
        )
        if not self.person_class_ids:
            raise ModelError(
                "The loaded person model has no 'person' class. "
                f"Found classes: {raw_names}"
            )

    def predict(self, frame, conf: float | None = None) -> list[Detection]:
        """Run person detection on one BGR frame and return person boxes."""
        threshold = self.confidence_threshold if conf is None else float(conf)
        kwargs: dict[str, Any] = {
            "source": frame,
            "classes": list(self.person_class_ids),
            "conf": threshold,
            "iou": self.iou_threshold,
            "imgsz": self.image_size,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device

        results = self.model.predict(**kwargs)
        height, width = frame.shape[:2]
        detections: list[Detection] = []

        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                cls_tensor = box.cls[0]
                class_id = int(cls_tensor.item()) if hasattr(cls_tensor, "item") else int(cls_tensor)
                if class_id not in self.person_class_ids:
                    continue

                conf_tensor = box.conf[0]
                confidence = (
                    float(conf_tensor.item()) if hasattr(conf_tensor, "item") else float(conf_tensor)
                )
                coords_tensor = box.xyxy[0]
                coords = (
                    coords_tensor.tolist() if hasattr(coords_tensor, "tolist") else list(coords_tensor)
                )
                x1, y1, x2, y2 = coords[:4]
                x1 = max(0, min(int(round(x1)), width - 1))
                y1 = max(0, min(int(round(y1)), height - 1))
                x2 = max(0, min(int(round(x2)), width - 1))
                y2 = max(0, min(int(round(y2)), height - 1))
                detections.append(
                    Detection(
                        class_name="person",
                        confidence=confidence,
                        box=(x1, y1, x2, y2),
                    )
                )

        detections.sort(key=lambda det: det.confidence, reverse=True)
        return detections
