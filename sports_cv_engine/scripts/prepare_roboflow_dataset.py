#!/usr/bin/env python3
"""Prepare iPhone sports clips for Roboflow labeling and export labeled datasets for RF-DETR fine-tuning.

Subcommands:
  1. extract-frames : Sample frames from raw iPhone videos (.mp4 / .mov) into a clean image folder.
  2. upload         : Upload extracted frames directly to your Roboflow project for labeling.
  3. export         : Download a versioned Roboflow dataset in COCO (default) or YOLO format and validate it for RF-DETR.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional


def _load_dotenv_if_present() -> None:
    try:
        from dotenv import load_dotenv

        env_path = Path(__file__).resolve().parent.parent / ".env"
        if env_path.exists():
            load_dotenv(env_path)
    except ImportError:
        pass


def validate_rfdetr_dataset(dataset_dir: Path) -> str:
    """Validate that dataset_dir matches RF-DETR's expected COCO or YOLO directory structure.

    Returns:
        "coco" or "yolo" when valid.
    Raises:
        FileNotFoundError if neither format is present.
    """
    coco_train = dataset_dir / "train" / "_annotations.coco.json"
    if coco_train.exists():
        return "coco"

    for yaml_name in ("data.yaml", "data.yml"):
        if (dataset_dir / yaml_name).exists():
            return "yolo"

    raise FileNotFoundError(
        f"Dataset at '{dataset_dir}' is missing RF-DETR annotations. "
        "Expected either 'train/_annotations.coco.json' (Roboflow COCO export) or 'data.yaml' (YOLO export)."
    )


def cmd_extract_frames(args: argparse.Namespace) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("opencv-python is required for extract-frames. Run: pip install -r requirements.txt") from exc

    video_path = Path(args.video)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = args.stride if args.stride else max(1, int(round(fps / max(0.1, args.target_fps))))

    saved = 0
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % stride == 0:
                if args.max_width and frame.shape[1] > args.max_width:
                    scale = args.max_width / frame.shape[1]
                    frame = cv2.resize(frame, (args.max_width, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
                out_file = out_dir / f"{video_path.stem}_f{frame_idx:06d}.jpg"
                cv2.imwrite(str(out_file), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                saved += 1
                if args.max_frames and saved >= args.max_frames:
                    break
            frame_idx += 1
    finally:
        cap.release()

    print(f"Extracted {saved} frames (stride={stride}, source fps={fps:.1f}) into {out_dir}")


def _get_roboflow_project(workspace: Optional[str], project_slug: str, api_key: Optional[str]):
    key = api_key or os.getenv("ROBOFLOW_API_KEY", "")
    if not key:
        raise ValueError(
            "ROBOFLOW_API_KEY is required. Set it in .env or pass --api-key."
        )
    try:
        from roboflow import Roboflow
    except ImportError as exc:
        raise ImportError("roboflow package is required. Run: pip install roboflow") from exc

    rf = Roboflow(api_key=key)
    ws_slug = workspace or os.getenv("ROBOFLOW_WORKSPACE")
    ws = rf.workspace(ws_slug) if ws_slug else rf.workspace()
    return ws.project(project_slug)


def cmd_upload(args: argparse.Namespace) -> None:
    images_dir = Path(args.images_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    project = _get_roboflow_project(args.workspace, args.project, args.api_key)
    image_files = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not image_files:
        raise FileNotFoundError(f"No image files found in {images_dir}")

    print(f"Uploading {len(image_files)} frames to Roboflow project '{args.project}' (split={args.split})...")
    for img_path in image_files:
        project.upload(
            image_path=str(img_path),
            split=args.split,
            batch_name=args.batch_name,
            tag_names=args.tags or [],
        )
    print(f"Done! Uploaded {len(image_files)} images. Open Roboflow Annotate to label and generate a dataset version.")


def cmd_export(args: argparse.Namespace) -> None:
    project = _get_roboflow_project(args.workspace, args.project, args.api_key)
    version = project.version(args.version)

    dest = Path(args.output_dir) if args.output_dir else Path("datasets") / f"{args.project}_v{args.version}"
    dest.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {args.project} v{args.version} in '{args.format}' format to {dest}...")
    dataset = version.download(args.format, location=str(dest), overwrite=args.overwrite)
    dataset_location = Path(getattr(dataset, "location", dest))

    detected_fmt = validate_rfdetr_dataset(dataset_location)
    print(f"Export complete and validated ({detected_fmt.upper()} format): {dataset_location}")
    print(f"Next step: python scripts/train_rfdetr.py --dataset-dir {dataset_location} --variant medium --epochs 50")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Roboflow frame extraction, upload, and COCO/YOLO dataset export utility for RF-DETR."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. extract-frames
    p_ext = sub.add_parser("extract-frames", help="Sample JPEG frames from an iPhone video for labeling")
    p_ext.add_argument("--video", required=True, help="Path to raw iPhone video (.mp4 / .mov)")
    p_ext.add_argument("--output-dir", required=True, help="Directory to write extracted JPEG frames")
    p_ext.add_argument("--target-fps", type=float, default=2.0, help="Frames per second to sample (default: 2.0)")
    p_ext.add_argument("--stride", type=int, default=None, help="Explicit frame stride (overrides --target-fps)")
    p_ext.add_argument("--max-width", type=int, default=1280, help="Optional max frame width in pixels (default: 1280)")
    p_ext.add_argument("--max-frames", type=int, default=None, help="Optional cap on total extracted frames")
    p_ext.set_defaults(func=cmd_extract_frames)

    # 2. upload
    p_up = sub.add_parser("upload", help="Upload extracted frames to a Roboflow project")
    p_up.add_argument("--images-dir", required=True, help="Directory of JPEG/PNG frames to upload")
    p_up.add_argument("--project", required=True, help="Roboflow project slug (e.g., soccer-ball-net)")
    p_up.add_argument("--workspace", default=None, help="Roboflow workspace slug (defaults to ROBOFLOW_WORKSPACE)")
    p_up.add_argument("--api-key", default=None, help="Roboflow API key (defaults to ROBOFLOW_API_KEY)")
    p_up.add_argument("--split", default="train", choices=["train", "valid", "test"], help="Target dataset split")
    p_up.add_argument("--batch-name", default="iphone_upload", help="Batch name shown in Roboflow Annotate")
    p_up.add_argument("--tags", nargs="*", default=None, help="Optional tags (e.g., tennis wall outdoor)")
    p_up.set_defaults(func=cmd_upload)

    # 3. export
    p_exp = sub.add_parser("export", help="Download a versioned Roboflow dataset in COCO or YOLO format")
    p_exp.add_argument("--project", required=True, help="Roboflow project slug")
    p_exp.add_argument("--version", type=int, required=True, help="Roboflow dataset version number (e.g., 1)")
    p_exp.add_argument("--workspace", default=None, help="Roboflow workspace slug (defaults to ROBOFLOW_WORKSPACE)")
    p_exp.add_argument("--api-key", default=None, help="Roboflow API key (defaults to ROBOFLOW_API_KEY)")
    p_exp.add_argument("--format", default="coco", choices=["coco", "yolov8"], help="Export format (default: coco)")
    p_exp.add_argument("--output-dir", default=None, help="Local directory for downloaded dataset")
    p_exp.add_argument("--overwrite", action="store_true", help="Overwrite existing local dataset directory")
    p_exp.set_defaults(func=cmd_export)

    return parser


def main() -> None:
    _load_dotenv_if_present()
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
