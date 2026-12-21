"""Tests for class-name mapping and the pretrained YOLO fire/smoke detector."""

import numpy as np
import pytest

from src.config import PROJECT_ROOT
from src.detection import FIRE, SMOKE, FireSmokeDetector, ModelError, build_class_map

MODEL_PATH = PROJECT_ROOT / "models" / "fire_smoke_yolov8n.pt"


def test_build_class_map_handles_dict_and_list():
    assert build_class_map({0: "smoke", 1: "fire"}) == {0: SMOKE, 1: FIRE}
    assert build_class_map(["Fire", "Smoke"]) == {0: FIRE, 1: SMOKE}


def test_build_class_map_ignores_unrelated_or_unknown_classes():
    names = {0: "person", 1: "flame", 2: "Smoke", 3: "car"}
    assert build_class_map(names) == {1: FIRE, 2: SMOKE}
    assert build_class_map({}) == {}
    assert build_class_map(None) == {}


def test_missing_weights_raise_clear_error(tmp_path):
    with pytest.raises(ModelError) as exc_info:
        FireSmokeDetector(tmp_path / "does_not_exist.pt")
    assert "download_model.py" in str(exc_info.value)


@pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="Pretrained weights not downloaded yet"
)
def test_pretrained_model_loads_and_predicts():
    detector = FireSmokeDetector(MODEL_PATH, confidence_threshold=0.35)

    # The chosen checkpoint (rabahdev/fire-smoke-yolov8n) has fire and smoke classes.
    assert detector.class_names == ["fire", "smoke"]

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.predict(blank)

    # Smoke test only: inference must run and return valid Detection objects.
    # Accuracy is not claimed from a synthetic blank frame.
    assert isinstance(detections, list)
    for detection in detections:
        assert detection.class_name in {"fire", "smoke"}
        assert 0.0 <= detection.confidence <= 1.0
        x1, y1, x2, y2 = detection.box
        assert 0 <= x1 <= 639 and 0 <= y1 <= 479
        assert 0 <= x2 <= 639 and 0 <= y2 <= 479


# ------------------------------------------------------------ person detector
PERSON_MODEL_PATH = PROJECT_ROOT / "models" / "yolov8n.pt"


class _FakeTensor:
    def __init__(self, values):
        self._values = list(values) if isinstance(values, (list, tuple)) else [values]

    def __getitem__(self, index):
        return _FakeTensor(self._values[index])

    def __iter__(self):
        return iter(self._values)

    def __int__(self):
        return int(self._values[0])

    def __float__(self):
        return float(self._values[0])

    def tolist(self):
        return list(self._values)


class _FakeBox:
    def __init__(self, cls, conf, coords):
        self.cls = _FakeTensor([cls])
        self.conf = _FakeTensor([conf])
        self.xyxy = [_FakeTensor(coords)]


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class _FakeYoloModel:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return self.results


def _person_detector_with_fake_model(monkeypatch, results):
    from src.detection import PersonDetector

    def make_detector():
        detector = object.__new__(PersonDetector)
        detector.model_path = PERSON_MODEL_PATH
        detector.confidence_threshold = 0.4
        detector.iou_threshold = 0.45
        detector.image_size = 640
        detector.device = None
        detector.person_class_ids = [0]
        fake = _FakeYoloModel(results)
        detector.model = fake
        return detector, fake

    return make_detector()


def test_person_detector_missing_weights_raise_clear_error(tmp_path):
    from src.detection import PersonDetector

    with pytest.raises(ModelError) as exc_info:
        PersonDetector(tmp_path / "missing_person.pt")
    assert "download_model.py" in str(exc_info.value)


def test_person_detector_filters_only_person_class_and_clamps_boxes(monkeypatch):
    import numpy as np

    results = [
        _FakeResult(
            [
                _FakeBox(0, 0.91, [10.4, 20.6, 700, 500]),  # person, out of bounds
                _FakeBox(2, 0.95, [5, 5, 50, 50]),  # car: must be ignored
                _FakeBox(0, 0.55, [-10, -5, 80, 90]),  # person, negative coords
            ]
        )
    ]
    detector, fake = _person_detector_with_fake_model(monkeypatch, results)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    detections = detector.predict(frame)

    assert fake.calls[0]["classes"] == [0]
    assert fake.calls[0]["conf"] == 0.4
    assert [d.confidence for d in detections] == pytest.approx([0.91, 0.55])
    assert all(d.class_name == "person" for d in detections)
    assert detections[0].box == (10, 21, 319, 239)
    assert detections[1].box == (0, 0, 80, 90)


@pytest.mark.skipif(
    not PERSON_MODEL_PATH.exists(), reason="Person weights not downloaded yet"
)
def test_person_model_loads_has_person_class_and_predicts():
    from src.detection import PersonDetector

    detector = PersonDetector(PERSON_MODEL_PATH, confidence_threshold=0.40)
    assert 0 in detector.person_class_ids

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.predict(blank)

    assert isinstance(detections, list)
    for detection in detections:
        assert detection.class_name == "person"
        assert 0.0 <= detection.confidence <= 1.0
        x1, y1, x2, y2 = detection.box
        assert 0 <= x1 <= 639 and 0 <= y1 <= 479
        assert 0 <= x2 <= 639 and 0 <= y2 <= 479

