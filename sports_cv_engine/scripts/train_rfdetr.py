#!/usr/bin/env python3
"""Fine-tune Roboflow RF-DETR on a custom sports dataset (COCO or YOLO format).

Handles Apple Silicon (MPS), NVIDIA CUDA, and CPU safely—automatically enforcing
integer batch_size on MPS/CPU where RF-DETR's CUDA batch_size='auto' is unsupported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from prepare_roboflow_dataset import validate_rfdetr_dataset


def detect_compute_device() -> str:
    """Return best available PyTorch accelerator: 'cuda', 'mps', or 'cpu'."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def build_train_kwargs(args: argparse.Namespace, device: str) -> Dict[str, Any]:
    """Build validated kwargs for RF-DETR model.train(...)."""
    # Per RF-DETR docs, batch_size='auto' is CUDA-only; MPS/CPU require an integer batch size.
    if args.batch_size == "auto":
        batch_size: Any = "auto" if device == "cuda" else 4
    else:
        batch_size = int(args.batch_size)

    kwargs: Dict[str, Any] = {
        "dataset_dir": str(Path(args.dataset_dir).resolve()),
        "epochs": int(args.epochs),
        "batch_size": batch_size,
        "grad_accum_steps": int(args.grad_accum_steps),
        "lr": float(args.lr),
        "output_dir": str(Path(args.output_dir).resolve()),
    }
    if args.resolution is not None:
        kwargs["resolution"] = int(args.resolution)
    if args.device:
        kwargs["device"] = args.device
    return kwargs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune RF-DETR on your Roboflow-exported tennis, soccer, or custom sports dataset."
    )
    parser.add_argument("--dataset-dir", required=True, help="Path to exported COCO or YOLO dataset folder")
    parser.add_argument(
        "--variant",
        default="medium",
        choices=["nano", "small", "medium", "large", "base"],
        help="RF-DETR model size (default: medium; use nano/small for faster Apple Silicon runs)",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs (default: 50)")
    parser.add_argument(
        "--batch-size",
        default="4",
        help="Integer batch size (default: 4) or 'auto' (CUDA only; automatically falls back to 4 on MPS/CPU)",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps to maintain effective batch size (default: 4)",
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4)")
    parser.add_argument("--resolution", type=int, default=None, help="Optional input resolution (e.g., 560 or 640)")
    parser.add_argument("--pretrain-weights", default=None, help="Optional local .pth checkpoint to resume from")
    parser.add_argument("--output-dir", default="runs/rfdetr_custom", help="Directory for checkpoints and logs")
    parser.add_argument("--device", default=None, help="Explicit device override (cuda, mps, cpu)")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset & print resolved training config without training")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset_dir)
    dataset_format = validate_rfdetr_dataset(dataset_path)
    device = args.device or detect_compute_device()
    train_kwargs = build_train_kwargs(args, device=device)

    plan = {
        "variant": args.variant,
        "dataset_format": dataset_format,
        "resolved_device": device,
        "pretrain_weights": args.pretrain_weights,
        "train_kwargs": train_kwargs,
    }
    print(json.dumps(plan, indent=2))

    if args.dry_run:
        print("Dry run succeeded — dataset and training configuration are valid.")
        return

    try:
        import rfdetr
    except ImportError as exc:
        raise ImportError(
            "RF-DETR training dependencies are not installed. Run:\n"
            "  pip install \"rfdetr[train]\""
        ) from exc

    variant_map = {
        "nano": getattr(rfdetr, "RFDETRNano", None),
        "small": getattr(rfdetr, "RFDETRSmall", None),
        "medium": getattr(rfdetr, "RFDETRMedium", None),
        "large": getattr(rfdetr, "RFDETRLarge", None),
        "base": getattr(rfdetr, "RFDETRBase", None),
    }
    model_cls = variant_map.get(args.variant.lower()) or getattr(rfdetr, "RFDETRMedium")
    model = model_cls(pretrain_weights=args.pretrain_weights) if args.pretrain_weights else model_cls()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    model.train(**train_kwargs)

    best_ckpt = Path(args.output_dir) / "checkpoint_best_ema.pth"
    print("\nTraining complete!")
    print(f"Checkpoints saved to: {Path(args.output_dir).resolve()}")
    print(
        f"Run inference with your fine-tuned model:\n"
        f"  1) Set weights_path: {best_ckpt} in configs/<sport>.yaml\n"
        f"  2) python run.py --sport <sport> --input /path/to/video.mp4 --backend rfdetr"
    )


if __name__ == "__main__":
    main()
