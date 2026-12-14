"""Compare six linear classifiers on fixed ImageNet ResNet-18 features."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import dataset_root, make_splits, scan_images
from main import (StylePhotos, classification_report, confusion_matrix,
                  make_model, metrics, preprocessing, run_epoch, save_figures, write_csv, write_json)


def extract(model, root, samples, classes, transform, device, args):
    loader = DataLoader(StylePhotos(root, samples, classes, transform),
                        batch_size=args.batch_size, num_workers=args.workers)
    features, targets = [], []
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, memory_format=torch.channels_last)
            features.append(model(images).cpu())
            targets.append(labels)
    return torch.cat(features), torch.cat(targets)


def train_head(head, optimizer, loss_fn, features, labels, batch_size, generator):
    head.train()
    loss_total = 0.0
    for indices in torch.randperm(len(labels), generator=generator).split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(head(features[indices]), labels[indices])
        loss.backward()
        optimizer.step()
        loss_total += loss.item() * len(indices)
    return loss_total / len(labels)


def experiment(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = dataset_root(args.data)
    samples, rejected, raw_counts = scan_images(root)
    classes = sorted({label for _, label in samples})
    if set(classes) != set(raw_counts):
        raise ValueError(f"No usable images for: {sorted(set(raw_counts) - set(classes))}")
    splits = make_splits(samples, args.seed)
    counts = Counter(label for _, label in samples)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "dataset_summary.json", {
        "dataset": "wwymak/architecture-dataset", "classes": classes,
        "counts_before_cleaning": dict(raw_counts), "counts_after_cleaning": dict(counts),
        "rejected": len(rejected),
        "split_counts": {k: dict(Counter(label for _, label in rows)) for k, rows in splits.items()},
    })
    write_csv(output / "split_manifest.csv", ["split", "file", "style"],
              ((subset, path, label) for subset, rows in splits.items() for path, label in rows))
    write_csv(output / "rejected_images.csv", ["file", "reason"],
              ((row["file"], row["reason"]) for row in rejected))

    model = make_model(classes, pretrained=True).to(device, memory_format=torch.channels_last).eval()
    classifier_size = model.fc.in_features
    model.fc = nn.Identity()
    print(f"{device}: {len(samples)} photos across {len(classes)} styles; extracting original train features.", flush=True)
    train_features, train_labels = extract(model, root, splits["train"], classes, preprocessing(0), device, args)
    print("Extracting one randomly rotated view per training photo (up to ±15°).", flush=True)
    rotated, rotated_labels = extract(model, root, splits["train"], classes, preprocessing(15), device, args)
    assert torch.equal(train_labels, rotated_labels)
    print("Extracting validation features.", flush=True)
    valid_features, valid_labels = extract(model, root, splits["validation"], classes, preprocessing(0), device, args)
    actual = valid_labels.tolist()

    # Each learning rate receives the same initial head, batch order and choice of rotated views.
    torch.manual_seed(args.seed)
    initial = nn.Linear(classifier_size, len(classes)).state_dict()
    loss_fn = nn.CrossEntropyLoss()
    history, comparison = {}, []
    best, best_head = None, None
    for rotation in (0, 15):
        for rate in args.rates:
            name = f"lr={rate:g}, rotation={rotation}"
            head = nn.Linear(classifier_size, len(classes))
            head.load_state_dict(initial)
            optimizer = torch.optim.AdamW(head.parameters(), lr=rate)
            order = torch.Generator().manual_seed(args.seed)
            views = torch.Generator().manual_seed(args.seed + 1)
            history[name] = []
            for epoch in range(1, args.epochs + 1):
                started = time.monotonic()
                features = train_features
                if rotation:
                    augment = torch.rand(len(train_features), generator=views) < 0.5
                    features = torch.where(augment[:, None], rotated, train_features)
                train_loss = train_head(head, optimizer, loss_fn, features, train_labels, args.batch_size, order)
                head.eval()
                with torch.inference_mode():
                    logits = head(valid_features)
                    result = metrics(loss_fn(logits, valid_labels).item(), actual,
                                     logits.argmax(dim=1).tolist(), classes)
                row = {"epoch": epoch, "train_loss": train_loss, "validation_loss": result["loss"],
                       "validation_accuracy": result["accuracy"], "validation_macro_f1": result["macro_f1"],
                       "seconds": time.monotonic() - started}
                history[name].append(row)
                current = {"variant": name, "learning_rate": rate, "rotation_degrees": rotation, **row}
                if best is None or row["validation_macro_f1"] > best["validation_macro_f1"]:
                    best = current
                    best_head = {key: value.detach().clone() for key, value in head.state_dict().items()}
            local_best = max(history[name], key=lambda row: row["validation_macro_f1"])
            comparison.append({"learning_rate": rate, "rotation_degrees": rotation, **local_best})
            print(f"{name}: best validation macro-F1 {local_best['validation_macro_f1']:.4f}", flush=True)

    write_json(output / "history.json", history)
    write_csv(output / "comparison.csv",
              ["learning_rate", "rotation_degrees", "best_epoch", "validation_accuracy", "validation_macro_f1"],
              ((r["learning_rate"], r["rotation_degrees"], r["epoch"], r["validation_accuracy"],
                r["validation_macro_f1"]) for r in comparison))
    model.fc = nn.Linear(classifier_size, len(classes)).to(device)
    model.fc.load_state_dict(best_head)
    model.cpu()
    torch.save({"state_dict": model.state_dict(), "classes": classes}, output / "best_model.pt")
    model.to(device).eval()
    test_loader = DataLoader(StylePhotos(root, splits["test"], classes, preprocessing(0)),
                             batch_size=args.batch_size, num_workers=args.workers)
    loss, truth, predicted, confidence = run_epoch(model, test_loader, device)
    test = metrics(loss, truth, predicted, classes)
    indices = list(range(len(classes)))
    matrix = confusion_matrix(truth, predicted, labels=indices)
    write_json(output / "metrics.json", {
        "architecture": "ResNet-18", "pretraining": "ImageNet-1K V1", "frozen_backbone": True,
        "seed": args.seed, "epochs_per_variant": args.epochs, "batch_size": args.batch_size,
        "optimizer": "AdamW", "input_size": [224, 224], "device": str(device),
        "rotation": "One cached random rotated view per photo; independent 50% chance of its use per epoch",
        "best_validation": best, "test": test, "number_of_test_images": len(truth),
        "by_style": classification_report(truth, predicted, labels=indices, target_names=classes,
                                          output_dict=True, zero_division=0),
    })
    write_csv(output / "confusion_matrix.csv", ["actual / predicted", *classes],
              ((label, *row) for label, row in zip(classes, matrix)))
    write_csv(output / "test_predictions.csv", ["file", "actual", "predicted", "score"],
              ((path, label, classes[index], score)
               for (path, label), index, score in zip(splits["test"], predicted, confidence)))
    save_figures(output, history, matrix, counts, root, splits, classes, predicted)
    print(json.dumps({"best_validation": best, "test": test}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rates", nargs="+", type=float, default=[0.0001, 0.0003, 0.001])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0 or min(args.rates) <= 0:
        parser.error("Provide positive epochs, batch size and learning rates, and nonnegative workers.")
    experiment(args)
