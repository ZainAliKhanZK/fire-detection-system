"""Download the pretrained YOLO weights used by the project (no training here).

Two checkpoints are fetched into ``models/``:

* ``fire_smoke_yolov8n.pt`` - community fire/smoke checkpoint
  (``rabahdev/fire-smoke-yolov8n`` on Hugging Face, YOLOv8n fine-tuned on D-Fire).
  Classes: ``fire`` and ``smoke``.
* ``yolov8n.pt`` - official Ultralytics COCO checkpoint, used only for the
  ``person`` class (attendance rules around the stove zone).

Run this once before starting the dashboard:

    python scripts/download_model.py
    python scripts/download_model.py --model fire-smoke
    python scripts/download_model.py --model person
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNK_SIZE = 1024 * 1024  # 1 MB


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    url: str
    dest: Path


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="fire-smoke",
        name="Fire/smoke detector (YOLOv8n, D-Fire checkpoint)",
        url="https://huggingface.co/rabahdev/fire-smoke-yolov8n/resolve/main/best.pt",
        dest=PROJECT_ROOT / "models" / "fire_smoke_yolov8n.pt",
    ),
    ModelSpec(
        key="person",
        name="Person detector (YOLOv8n, COCO)",
        url="https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
        dest=PROJECT_ROOT / "models" / "yolov8n.pt",
    ),
)


def download(url: str, dest: Path, force: bool = False) -> int:
    """Download *url* to *dest*. Returns a process exit code."""
    if dest.exists() and not force:
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[ok] Model already exists: {dest} ({size_mb:.1f} MB)")
        print("     Use --force to download it again.")
        return 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    print(f"Downloading model weights...\n  from: {url}\n  to:   {dest}")
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "fire-smoke-detection-setup/1.0"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            total = int(response.headers.get("Content-Length") or 0)
            downloaded = 0
            with open(tmp_path, "wb") as handle:
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        percent = downloaded / total * 100
                        print(f"\r  progress: {percent:5.1f}% ({downloaded / 1e6:.1f} MB)", end="")
            print()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        tmp_path.unlink(missing_ok=True)
        print(f"\n[error] Download failed: {exc}", file=sys.stderr)
        print(
            "Check your internet connection, or download the file manually from:\n"
            f"  {url}\n"
            f"and save it as:\n  {dest}",
            file=sys.stderr,
        )
        return 1

    if downloaded < 1_000_000:
        tmp_path.unlink(missing_ok=True)
        print(
            f"\n[error] Downloaded file is unexpectedly small ({downloaded} bytes). "
            "It may be an HTML error page instead of the model weights.",
            file=sys.stderr,
        )
        return 1

    os.replace(tmp_path, dest)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"[ok] Saved model to {dest} ({size_mb:.1f} MB)")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("all", "fire-smoke", "person"),
        default="all",
        help="Which checkpoint to download (default: all).",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = parser.parse_args()

    selected = [m for m in MODELS if args.model == "all" or m.key == args.model]
    exit_code = 0
    for spec in selected:
        print(f"\n== {spec.name} ==")
        exit_code = max(exit_code, download(spec.url, spec.dest, args.force))
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
