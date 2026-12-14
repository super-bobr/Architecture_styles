"""Train and evaluate an architectural style classifier, or classify a photo."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import time

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from data import dataset_root, make_splits, open_image, scan_images

WEIGHTS = models.ResNet18_Weights.IMAGENET1K_V1


class StylePhotos(Dataset):
    def __init__(self, root, samples, classes, transform):
        self.root = root
        self.samples = samples
        self.indices = {label: index for index, label in enumerate(classes)}
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return self.transform(open_image(self.root / path)), self.indices[label]


def preprocessing(rotation):
    if not rotation:
        return WEIGHTS.transforms()
    return transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.RandomRotation(rotation, interpolation=transforms.InterpolationMode.BILINEAR,
                                  fill=(124, 116, 104)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=WEIGHTS.transforms().mean, std=WEIGHTS.transforms().std),
    ])


def make_model(classes, pretrained):
    model = models.resnet18(weights=WEIGHTS if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    return model


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss()
    total_loss, actual, predicted, confidence = 0.0, [], [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels_device = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels_device)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            scores, ids = logits.detach().softmax(dim=1).max(dim=1)
            actual.extend(labels.tolist())
            predicted.extend(ids.cpu().tolist())
            confidence.extend(scores.cpu().tolist())
    return total_loss / len(actual), actual, predicted, confidence


def metrics(loss, actual, predicted, classes):
    return {
        "loss": loss,
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=range(len(classes)),
                                   average="macro", zero_division=0)),
    }


def save_figures(output, history, matrix, class_counts, root, splits, classes, predicted):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(11, max(5, len(classes) * 0.30)))
    axis.barh(classes, [class_counts[label] for label in classes])
    axis.invert_yaxis()
    axis.set_xlabel("Unique images")
    fig.tight_layout()
    fig.savefig(output / "class_distribution.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for variant, rows in history.items():
        epochs = [row["epoch"] for row in rows]
        label = variant.replace("rotation=", "rotation ")
        axes[0].plot(epochs, [row["validation_loss"] for row in rows], marker=".", label=label)
        axes[1].plot(epochs, [row["validation_macro_f1"] for row in rows], marker=".")
    for axis, title in zip(axes, ("Validation cross-entropy loss", "Validation macro F1")):
        axis.set(xlabel="Epoch", title=title)
        axis.set_xticks(sorted({row["epoch"] for rows in history.values() for row in rows}))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=min(3, len(history)))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(output / "training_curves.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(13, 11))
    figure = axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=range(len(classes)), yticks=range(len(classes)), xlabel="Predicted", ylabel="Actual")
    axis.set_xticklabels(classes, rotation=60, ha="right", fontsize=8)
    axis.set_yticklabels(classes, fontsize=8)
    fig.colorbar(figure, ax=axis, label="Images")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=170)
    plt.close(fig)

    rows = list(zip(splits["test"], predicted))
    errors = [row for row in rows if row[0][1] != classes[row[1]]]
    correct = [row for row in rows if row[0][1] == classes[row[1]]]
    examples = correct[:3] + errors[:3]
    if len(examples) < 6:
        examples += correct[3:3 + (6 - len(examples))]
    if len(examples) < 6:
        examples += errors[3:3 + (6 - len(examples))]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for axis in axes.flat:
        axis.axis("off")
    for axis, ((path, actual), index) in zip(axes.flat, examples):
        image = open_image(root / path)
        image.thumbnail((440, 300))
        axis.imshow(image)
        axis.set_title(f"Actual: {actual}\nPredicted: {classes[index]}", fontsize=9)
    fig.tight_layout()
    fig.savefig(output / "test_examples.png", dpi=150)
    plt.close(fig)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = dataset_root(args.data)
    print(f"Dataset: {root} | device: {device}", flush=True)
    samples, rejected, raw_counts = scan_images(root)
    classes = sorted({label for _, label in samples})
    missing = sorted(set(raw_counts) - set(classes))
    if missing:
        raise ValueError(f"No usable images for: {', '.join(missing)}")
    splits = make_splits(samples, args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter(label for _, label in samples)
    split_counts = {subset: dict(Counter(label for _, label in rows)) for subset, rows in splits.items()}
    write_json(output / "dataset_summary.json", {
        "dataset": "wwymak/architecture-dataset",
        "classes": classes,
        "counts_before_cleaning": dict(raw_counts),
        "counts_after_cleaning": dict(counts),
        "split_counts": split_counts,
        "rejected": len(rejected),
    })
    write_csv(output / "split_manifest.csv", ["split", "file", "style"],
              ((subset, path, label) for subset, rows in splits.items() for path, label in rows))
    write_csv(output / "rejected_images.csv", ["file", "reason"],
              ((item["file"], item["reason"]) for item in rejected))
    print({name: len(rows) for name, rows in splits.items()}, flush=True)

    def loader(subset, rotation=0):
        dataset = StylePhotos(root, splits[subset], classes, preprocessing(rotation))
        return DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                          pin_memory=device.type == "cuda", shuffle=subset == "train",
                          generator=torch.Generator().manual_seed(args.seed))

    variants = {"no_rotation": 0, "rotation_15": 15} if args.compare else {"rotation_15": 15}
    history, best = {}, None
    for name, rotation in variants.items():
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        train_loader, valid_loader = loader("train", rotation), loader("validation")
        model = make_model(classes, pretrained=not args.scratch).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        history[name] = []
        for epoch in range(1, args.epochs + 1):
            started = time.monotonic()
            train_loss, _, _, _ = run_epoch(model, train_loader, device, optimizer)
            val_loss, actual, predicted, _ = run_epoch(model, valid_loader, device)
            result = metrics(val_loss, actual, predicted, classes)
            row = {"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
                   "validation_macro_f1": result["macro_f1"], "validation_accuracy": result["accuracy"],
                   "seconds": time.monotonic() - started}
            history[name].append(row)
            write_json(output / "history.json", history)
            print(f"{name} epoch {epoch}: {row}", flush=True)
            if best is None or result["macro_f1"] > best["validation_macro_f1"]:
                best = {"variant": name, "rotation_degrees": rotation, **row}
                torch.save({"state_dict": model.state_dict(), "classes": classes},
                           output / "best_model.pt")
        del optimizer, model

    checkpoint = torch.load(output / "best_model.pt", map_location="cpu", weights_only=True)
    model = make_model(classes, pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    test_loss, actual, predicted, confidence = run_epoch(model, loader("test"), device)
    test = metrics(test_loss, actual, predicted, classes)
    indices = list(range(len(classes)))
    report = classification_report(actual, predicted, labels=indices, target_names=classes,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(actual, predicted, labels=indices)
    write_json(output / "metrics.json", {
        "architecture": "ResNet-18", "pretraining": None if args.scratch else "ImageNet-1K V1",
        "seed": args.seed, "epochs_per_variant": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.lr, "optimizer": "AdamW", "input_size": [224, 224],
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": str(torch.__version__), "best_validation": best,
        "test": test, "number_of_test_images": len(actual), "by_style": report,
    })
    write_csv(output / "confusion_matrix.csv", ["actual / predicted", *classes],
              ((label, *row) for label, row in zip(classes, matrix)))
    write_csv(output / "test_predictions.csv", ["file", "actual", "predicted", "score"],
              ((path, label, classes[index], score)
               for (path, label), index, score in zip(splits["test"], predicted, confidence)))
    save_figures(output, history, matrix, counts, root, splits, classes, predicted)
    print(json.dumps({"best_validation": best, "test": test}, indent=2), flush=True)


def predict(args):
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    model = make_model(classes, pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.inference_mode():
        image = preprocessing(0)(open_image(args.image)).unsqueeze(0)
        scores, indices = model(image).softmax(dim=1)[0].topk(min(3, len(classes)))
    print(json.dumps([{"style": classes[index], "score": score}
                      for index, score in zip(indices.tolist(), scores.tolist())],
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fitting = commands.add_parser("train")
    fitting.add_argument("--data", required=True)
    fitting.add_argument("--output", default="training_output")
    fitting.add_argument("--epochs", type=int, default=5)
    fitting.add_argument("--batch-size", type=int, default=32)
    fitting.add_argument("--workers", type=int, default=2)
    fitting.add_argument("--lr", type=float, default=0.0003)
    fitting.add_argument("--seed", type=int, default=42)
    fitting.add_argument("--compare", action="store_true", help="Compare 0° and ±15° rotations")
    fitting.add_argument("--scratch", action="store_true", help="Train without ImageNet weights")
    infer = commands.add_parser("predict")
    infer.add_argument("--model", required=True)
    infer.add_argument("--image", required=True)
    args = parser.parse_args()
    if args.command == "train":
        if min(args.epochs, args.batch_size) < 1 or args.workers < 0 or args.lr <= 0:
            parser.error("Expected positive epochs, batch size and learning rate, and nonnegative workers")
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
