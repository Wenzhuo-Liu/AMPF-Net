"""AMPF-Net ten-fold cross-validation"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Subset

from ampf_net import AMPFNet, CLDriveDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_folds(
    dataset: CLDriveDataset, n_folds: int, seed: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Stratify individual windows by their workload label."""
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return splitter.split(np.arange(len(dataset)), dataset.labels)


def build_model(dataset: CLDriveDataset, args: argparse.Namespace) -> AMPFNet:
    return AMPFNet(
        input_shapes=dataset.input_shapes,
        num_classes=args.num_classes,
        r2f_layers=args.r2f_layers,
    )


def _run_epoch(
    loader: DataLoader,
    model: nn.Module,
    loss_fn: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float | None = None,
) -> tuple[float, float, float]:
    model.train(optimizer is not None)
    total_loss = 0.0
    predictions, targets = [], []

    for signals, labels in loader:
        inputs = [x.to(device) for x in signals]
        labels = labels.to(device).long().reshape(-1)
        if optimizer is not None:
            optimizer.zero_grad()

        logits = model(*inputs)
        loss = loss_fn(logits, labels)
        if optimizer is not None:
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item() * labels.size(0)
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(labels.cpu().numpy())

    y_pred = np.concatenate(predictions)
    y_true = np.concatenate(targets)
    accuracy = float(np.mean(y_pred == y_true))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return total_loss / len(y_true), accuracy, macro_f1


def train_epoch(
    loader: DataLoader,
    model: nn.Module,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    grad_clip: float,
) -> tuple[float, float, float]:
    metrics = _run_epoch(loader, model, loss_fn, device, optimizer, grad_clip)
    scheduler.step()
    return metrics


@torch.no_grad()
def evaluate(
    loader: DataLoader, model: nn.Module, loss_fn: nn.Module, device: torch.device
) -> tuple[float, float, float]:
    return _run_epoch(loader, model, loss_fn, device)


def train_fold(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs - 1)
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    history = []
    best = None

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, train_f1 = train_epoch(
            train_loader, model, loss_fn, optimizer, scheduler, device, args.grad_clip
        )
        valid_loss, valid_acc, valid_f1 = evaluate(valid_loader, model, loss_fn, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_f1": train_f1,
            "valid_loss": valid_loss,
            "valid_acc": valid_acc,
            "valid_f1": valid_f1,
        }
        history.append(row)
        if best is None or valid_f1 > best["valid_f1"]:
            best = row

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | Valid Loss: {valid_loss:.4f}",
                flush=True,
            )
        if epoch - best["epoch"] >= args.patience:
            break

    return {
        "epochs_run": len(history),
        "best_epoch": best["epoch"],
        "valid_accuracy": best["valid_acc"],
        "valid_f1": best["valid_f1"],
        "valid_loss": best["valid_loss"],
        "history": history,
    }


def run_kfold(
    dataset: CLDriveDataset, device: torch.device, args: argparse.Namespace
) -> tuple[list[dict], dict]:
    folds = []
    splits = make_folds(dataset, args.n_folds, args.seed)
    for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
        if args.folds and fold not in args.folds:
            continue
        print(f"\n[Fold {fold}/{args.n_folds}]")
        set_seed(args.seed + fold - 1)
        train_loader = DataLoader(
            Subset(dataset, train_idx.tolist()), batch_size=args.batch_size, shuffle=True
        )
        valid_loader = DataLoader(
            Subset(dataset, valid_idx.tolist()), batch_size=args.batch_size, shuffle=False
        )
        model = build_model(dataset, args).to(device)
        result = train_fold(model, train_loader, valid_loader, device, args)
        result["fold"] = fold
        folds.append(result)
        if result["epochs_run"] < args.epochs:
            print(f"\nTraining completed | Early stopping: {result['epochs_run']}")
        else:
            print("\nTraining completed")
        print(
            f"Accuracy: {result['valid_accuracy']:.4f} | Macro-F1: {result['valid_f1']:.4f}"
        )

    metrics = {}
    for name, key in (("accuracy", "valid_accuracy"), ("macro_f1", "valid_f1")):
        values = [fold[key] for fold in folds]
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        metrics[name] = {"mean": mean, "std": std}

    print("\n========== Cross-Validation Results ==========")
    print(f"Accuracy : {metrics['accuracy']['mean']:.2%} ± {metrics['accuracy']['std']:.2%}")
    print(f"Macro-F1 : {metrics['macro_f1']['mean']:.2%} ± {metrics['macro_f1']['std']:.2%}")
    print("==============================================")
    return folds, metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--data", type=Path, default=Path("data/four_modal_processed.npz"),
        help="Preprocessed CL-Drive NPZ file",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results"),
        help="Directory for training history and cross-validation results",
    )
    parser.add_argument("--epochs", type=int, default=150, help="Maximum epochs per fold")
    parser.add_argument(
        "--patience", type=int, default=30, help="Epochs without Macro-F1 improvement"
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Samples per batch")
    parser.add_argument("--n-folds", type=int, default=10, help="Number of stratified folds")
    parser.add_argument("--folds", type=int, nargs="+", help="Run selected folds, numbered from 1")
    parser.add_argument("--seed", type=int, default=3409, help="Base random seed")
    parser.add_argument("--lr", type=float, default=5e-4, help="Initial AdamW learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-3, help="AdamW weight decay")
    parser.add_argument("--r2f-layers", type=int, default=2, help="Number of round-robin layers")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Maximum gradient norm")
    parser.add_argument("--num-classes", type=int, default=2, help="Number of output classes")
    args = parser.parse_args(argv)
    if args.n_folds < 2:
        parser.error("--n-folds must be at least 2")
    if args.folds and not all(1 <= fold <= args.n_folds for fold in args.folds):
        parser.error(f"--folds must be within 1..{args.n_folds}")
    if min(args.epochs, args.batch_size, args.patience, args.r2f_layers) < 1:
        parser.error("--epochs, --batch-size, --patience and --r2f-layers must be positive")
    if args.num_classes < 2:
        parser.error("--num-classes must be at least 2")
    if not all(np.isfinite(x) and x >= 0 for x in (args.lr, args.weight_decay, args.grad_clip)):
        parser.error("--lr, --weight-decay and --grad-clip must be finite and nonnegative")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        dataset = CLDriveDataset(args.data)
    except FileNotFoundError as error:
        raise SystemExit(f"{error}. Use --data to select a preprocessed NPZ file.") from None
    if dataset.labels.max() >= args.num_classes:
        raise ValueError("Each label must be smaller than --num-classes.")

    print(f"AMPF-Net | device={device} | samples={len(dataset)} | folds={args.n_folds}")
    print(
        f"epochs={args.epochs} | batch_size={args.batch_size} | seed={args.seed} | "
        f"lr={args.lr} | weight_decay={args.weight_decay}"
    )
    output = args.output.expanduser()
    output.mkdir(parents=True, exist_ok=True)

    folds, metrics = run_kfold(dataset, device, args)
    history = [{"fold": fold["fold"], **row} for fold in folds for row in fold["history"]]
    results = {
        "architecture": "AMPFNet",
        "timestamp": datetime.now().isoformat(),
        "config": {
            "input_shapes": dataset.input_shapes,
            "num_classes": args.num_classes,
            "r2f_layers": args.r2f_layers,
        },
        "dataset_size": len(dataset),
        "n_folds": args.n_folds,
        "folds_run": [fold["fold"] for fold in folds],
        "seed": args.seed,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "patience": args.patience,
        "fold_results": [
            {key: value for key, value in fold.items() if key != "history"} for fold in folds
        ],
        "cv_results": metrics,
    }
    for filename, data in (("history.json", history), ("results.json", results)):
        (output / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
