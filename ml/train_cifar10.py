"""Train a compact CIFAR-10 residual CNN (<3M params) and export ONNX + metrics.

Artifacts written to --output-dir (default: ml/artifacts):
  - model.onnx             Single self-contained ONNX graph with outputs (logits, feature_maps)
  - classifier_weights.npz Final linear layer weights and bias for GAP Grad-CAM
  - metrics.json           Epoch curves, test metrics, 10x10 confusion matrix, metadata
  - samples/<class>.png    One official test image per CIFAR-10 class
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix
from torchvision import datasets

CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
MAX_PARAMS = 3_000_000


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class CompactCIFARResNet(nn.Module):
    """Compact CIFAR-10 ResNet ending in GAP + single Linear layer (<3M params).

    Preserves 8x8 spatial resolution in the final stage so GAP Grad-CAM overlays
    show crisp, localized activations on 32x32 images.
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = self._make_stage(32, 32, blocks=2, stride=1)    # 32x32
        self.stage2 = self._make_stage(32, 64, blocks=2, stride=2)    # 16x16
        self.stage3 = self._make_stage(64, 128, blocks=2, stride=2)   # 8x8
        self.stage4 = self._make_stage(128, 256, blocks=2, stride=1)  # 8x8 (better Grad-CAM)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

        self._init_weights()

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.01)
                nn.init.constant_(m.bias, 0.0)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return x

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.forward_features(x)
        pooled = self.gap(feat).flatten(1)
        logits = self.fc(pooled)
        return logits, feat


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_stratified_split(targets: list[int], val_size: int, seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    targets_arr = np.asarray(targets)
    num_classes = len(np.unique(targets_arr))
    per_class_val = val_size // num_classes

    train_idx: list[int] = []
    val_idx: list[int] = []
    for cls in range(num_classes):
        cls_indices = np.where(targets_arr == cls)[0]
        rng.shuffle(cls_indices)
        val_idx.extend(cls_indices[:per_class_val].tolist())
        train_idx.extend(cls_indices[per_class_val:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def gpu_augment_batch(
    images_u8: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, training: bool
) -> torch.Tensor:
    """Fast GPU preprocessing matching torchvision RandomCrop(32, padding=4) + HFlip + Normalize."""
    x = images_u8.float().div_(255.0)
    if training:
        bs, ch, h, w = x.shape
        padded = F.pad(x, (4, 4, 4, 4), mode="constant", value=0.0)
        # Random horizontal flip per image
        flip_mask = torch.rand(bs, device=x.device) < 0.5
        if flip_mask.any():
            padded[flip_mask] = torch.flip(padded[flip_mask], dims=[3])
        # Vectorized random 32x32 crop per image inside the 40x40 padded tensor
        tops = torch.randint(0, 9, (bs,), device=x.device)
        lefts = torch.randint(0, 9, (bs,), device=x.device)
        rows = tops[:, None, None, None] + torch.arange(h, device=x.device)[None, None, :, None]
        cols = lefts[:, None, None, None] + torch.arange(w, device=x.device)[None, None, None, :]
        batch_idx = torch.arange(bs, device=x.device)[:, None, None, None]
        ch_idx = torch.arange(ch, device=x.device)[None, :, None, None]
        x = padded[batch_idx, ch_idx, rows, cols]
    return (x - mean) / std


def dataset_to_chw_uint8(ds: datasets.CIFAR10) -> torch.Tensor:
    # ds.data is (N, 32, 32, 3) uint8 numpy array -> (N, 3, 32, 32) uint8 tensor
    return torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    images_u8: torch.Tensor,
    labels_all: torch.Tensor,
    criterion: nn.Module,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
    batch_size: int = 256,
    collect_preds: bool = False,
) -> tuple[float, float, np.ndarray | None, np.ndarray | None]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = int(labels_all.size(0))
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        x = gpu_augment_batch(images_u8[start:end], mean, std, training=False)
        labels = labels_all[start:end]
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits, _ = model(x)
            loss = criterion(logits, labels)

        bs = end - start
        total_loss += loss.item() * bs
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()

        if collect_preds:
            all_targets.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    if collect_preds:
        return avg_loss, acc, np.concatenate(all_targets), np.concatenate(all_preds)
    return avg_loss, acc, None, None


def save_sample_images(raw_test_dataset: datasets.CIFAR10, samples_dir: Path) -> list[dict]:
    samples_dir.mkdir(parents=True, exist_ok=True)
    saved: list[dict] = []
    seen: set[int] = set()

    for idx in range(len(raw_test_dataset)):
        img, label = raw_test_dataset[idx]
        if label in seen:
            continue
        seen.add(label)
        cls_name = CIFAR10_CLASSES[label]
        out_path = samples_dir / f"{cls_name}.png"
        if isinstance(img, Image.Image):
            img.save(out_path, format="PNG")
        else:
            Image.fromarray(img).save(out_path, format="PNG")
        saved.append({"class_name": cls_name, "label": int(label), "test_index": int(idx), "file": out_path.name})
        if len(seen) == len(CIFAR10_CLASSES):
            break

    saved.sort(key=lambda item: item["label"])
    return saved


def export_self_contained_onnx(model: nn.Module, onnx_path: Path) -> tuple[list[int], float]:
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, 32, 32, dtype=torch.float32)

    export_kwargs = dict(
        input_names=["image"],
        output_names=["logits", "feature_maps"],
        dynamic_axes={
            "image": {0: "batch_size"},
            "logits": {0: "batch_size"},
            "feature_maps": {0: "batch_size"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model_cpu, dummy, str(onnx_path), **export_kwargs)

    # Guarantee single self-contained ONNX file (no .data external sidecar).
    proto = onnx.load(str(onnx_path), load_external_data=True)
    onnx.save_model(proto, str(onnx_path), save_as_external_data=False)
    sidecar = Path(f"{onnx_path}.data")
    if sidecar.exists():
        sidecar.unlink()
    onnx.checker.check_model(str(onnx_path))

    # Numerical parity check against PyTorch.
    with torch.no_grad():
        pt_logits, pt_feat = model_cpu(dummy)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_logits, ort_feat = session.run(None, {"image": dummy.numpy()})

    max_logits_diff = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
    max_feat_diff = float(np.max(np.abs(pt_feat.numpy() - ort_feat)))
    max_diff = max(max_logits_diff, max_feat_diff)
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX parity check failed: max abs diff = {max_diff:.6f}")

    feat_shape = [int(d) for d in pt_feat.shape[1:]]
    return feat_shape, max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Train compact CIFAR-10 ResNet and export ONNX artifacts.")
    parser.add_argument("--data-dir", type=Path, default=Path("ml/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("ml/artifacts"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("ml/checkpoints"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.12)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2 if os.name != "nt" else 0)
    parser.add_argument("--resume", action="store_true", help="Resume from ml/checkpoints/resume.pt if present")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} (seed={args.seed})")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    raw_train_dataset = datasets.CIFAR10(root=str(args.data_dir), train=True, download=True, transform=None)
    raw_test_dataset = datasets.CIFAR10(root=str(args.data_dir), train=False, download=True, transform=None)

    train_idx, val_idx = make_stratified_split(raw_train_dataset.targets, val_size=5000, seed=args.seed)
    assert len(train_idx) == 45000 and len(val_idx) == 5000 and len(raw_test_dataset) == 10000
    print(f"Dataset split: train={len(train_idx)}, val={len(val_idx)}, test={len(raw_test_dataset)} (test held out)")

    # Keep CIFAR-10 tensors in uint8 on GPU (~180 MB total) to eliminate CPU DataLoader overhead.
    all_train_u8 = dataset_to_chw_uint8(raw_train_dataset)
    all_train_labels = torch.tensor(raw_train_dataset.targets, dtype=torch.long)
    train_images_u8 = all_train_u8[train_idx].to(device)
    train_labels = all_train_labels[train_idx].to(device)
    val_images_u8 = all_train_u8[val_idx].to(device)
    val_labels = all_train_labels[val_idx].to(device)
    test_images_u8 = dataset_to_chw_uint8(raw_test_dataset).to(device)
    test_labels = torch.tensor(raw_test_dataset.targets, dtype=torch.long, device=device)

    mean_t = torch.tensor(CIFAR10_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(CIFAR10_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    model = CompactCIFARResNet(num_classes=len(CIFAR10_CLASSES)).to(device)
    param_count = count_parameters(model)
    print(f"Model: CompactCIFARResNet | Trainable parameters: {param_count:,}")
    if param_count >= MAX_PARAMS:
        raise ValueError(f"Model exceeds {MAX_PARAMS:,} parameter limit ({param_count:,})")

    steps_per_epoch = len(train_idx) // args.batch_size
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr / 10.0,
        momentum=0.9,
        weight_decay=args.weight_decay,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.25,
        anneal_strategy="cos",
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}
    best_val_acc = -1.0
    best_val_epoch = 0
    start_epoch = 1
    total_time = 0.0
    best_ckpt_path = args.checkpoint_dir / "best_model.pt"
    resume_ckpt_path = args.checkpoint_dir / "resume.pt"

    if args.resume and resume_ckpt_path.exists():
        ckpt = torch.load(resume_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        history = ckpt["history"]
        best_val_acc = ckpt["best_val_acc"]
        best_val_epoch = ckpt["best_val_epoch"]
        total_time = ckpt["total_time"]
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {ckpt['epoch']} (best val acc={best_val_acc*100:.2f}% at ep {best_val_epoch})")

    for epoch in range(start_epoch, args.epochs + 1):
        ep_start = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        perm = torch.randperm(len(train_idx), device=device)
        num_usable = steps_per_epoch * args.batch_size
        for start in range(0, num_usable, args.batch_size):
            batch_indices = perm[start : start + args.batch_size]
            images = gpu_augment_batch(train_images_u8[batch_indices], mean_t, std_t, training=True)
            labels = train_labels[batch_indices]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, _ = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs = labels.size(0)
            running_loss += loss.item() * bs
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += bs

        current_lr = optimizer.param_groups[0]["lr"]

        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc, _, _ = evaluate(
            model, val_images_u8, val_labels, criterion, device, mean_t, std_t
        )

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["lr"].append(round(current_lr, 6))

        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_epoch = epoch
            torch.save(model.state_dict(), best_ckpt_path)
            marker = " *best*"

        ep_time = time.time() - ep_start
        total_time += ep_time
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "best_val_acc": best_val_acc,
                "best_val_epoch": best_val_epoch,
                "total_time": total_time,
            },
            resume_ckpt_path,
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"lr={current_lr:.4f} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}% | "
            f"{ep_time:.1f}s{marker}",
            flush=True,
        )

    print(f"\nTraining finished in {total_time:.1f}s. Best val acc: {best_val_acc*100:.2f}% (epoch {best_val_epoch})")

    # Load best validation checkpoint and run final evaluation on held-out test set ONCE.
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
    test_loss, test_acc, y_true, y_pred = evaluate(
        model, test_images_u8, test_labels, criterion, device, mean_t, std_t, collect_preds=True
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CIFAR10_CLASSES))))
    print(f"Final Test Loss: {test_loss:.4f} | Final Test Accuracy: {test_acc*100:.2f}%")

    # Export classifier linear layer weights for GAP Grad-CAM.
    weights_path = args.output_dir / "classifier_weights.npz"
    np.savez(
        weights_path,
        weight=model.fc.weight.detach().cpu().numpy().astype(np.float32),
        bias=model.fc.bias.detach().cpu().numpy().astype(np.float32),
        class_names=np.array(CIFAR10_CLASSES),
    )

    # Export single self-contained ONNX model.
    onnx_path = args.output_dir / "model.onnx"
    feat_shape, max_diff = export_self_contained_onnx(model, onnx_path)
    onnx_size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"Exported {onnx_path} ({onnx_size_mb:.2f} MB), feature_maps shape={feat_shape}, parity max_diff={max_diff:.2e}")

    # Save one official test image per class as sample images.
    samples_meta = save_sample_images(raw_test_dataset, args.output_dir / "samples")
    print(f"Saved {len(samples_meta)} sample images to {args.output_dir / 'samples'}")

    metrics = {
        "model_name": "CompactCIFARResNet",
        "parameter_count": param_count,
        "feature_map_shape": feat_shape,
        "input_size": 32,
        "mean": list(CIFAR10_MEAN),
        "std": list(CIFAR10_STD),
        "class_names": CIFAR10_CLASSES,
        "dataset": {
            "name": "CIFAR-10",
            "train_size": len(train_idx),
            "val_size": len(val_idx),
            "test_size": len(raw_test_dataset),
        },
        "training": {
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "optimizer": "SGD (momentum=0.9, nesterov=True)",
            "weight_decay": args.weight_decay,
            "scheduler": "OneCycleLR",
            "learning_rate": args.lr,
            "augmentation": ["RandomCrop(32, padding=4)", "RandomHorizontalFlip()"],
            "device": str(device),
            "training_seconds": round(total_time, 1),
        },
        "best_val_epoch": best_val_epoch,
        "best_val_accuracy": round(best_val_acc, 5),
        "test_accuracy": round(test_acc, 5),
        "test_loss": round(test_loss, 5),
        "onnx_size_mb": round(onnx_size_mb, 3),
        "onnx_parity_max_diff": round(max_diff, 8),
        "history": history,
        "confusion_matrix": cm.tolist(),
        "samples": samples_meta,
    }
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
