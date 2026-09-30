import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True
torch.backends.cudnn.benchmark = True

STRATEGIES = ["agnostic", "debiased", "female_biased"]
IMG_EXT = ".jpg"


class ImagesDataset(Dataset):
    def __init__(self, df, images_dir, transform):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.images_dir / row["split"] / f"{row['uri']}{IMG_EXT}").convert("RGB")
        return self.transform(img), torch.tensor(row["label"], dtype=torch.long)


def build_model():
    model = models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def run_epoch(model, loader, criterion, optimizer, device, train, use_amp):
    model.train(train)
    total_loss, preds, labels = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(x)
                loss = criterion(out.float(), y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            preds += out.argmax(1).cpu().tolist()
            labels += y.cpu().tolist()
    return {
        "loss": total_loss / len(loader.dataset),
        "acc": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
    }, labels, preds


def train_strategy(name, seed, args, device, use_amp, all_labels):
    torch.manual_seed(seed)
    out_dir = Path(args.output_dir) / name / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(Path(args.labels_dir) / f"final_{name}.csv")
    parts = {s: df[df["split"] == s] for s in ["train", "val", "test"]}
    print(f"[{name} s{seed}] " + "  ".join(f"{s}: {len(d)}" for s, d in parts.items()))

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([transforms.Resize(256), transforms.RandomCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
    eval_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), norm])

    images_dir = Path(args.images_dir)
    def loader(split, tf, shuffle):
        return DataLoader(ImagesDataset(parts[split], images_dir, tf), batch_size=args.batch_size,
                          shuffle=shuffle, num_workers=args.num_workers, pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
    train_loader = loader("train", train_tf, True)
    val_loader = loader("val", eval_tf, False)
    test_loader = loader("test", eval_tf, False)

    counts = parts["train"]["label"].value_counts().sort_index()
    weights = (len(parts["train"]) / (2 * counts)).to_numpy()
    print(f"[{name} s{seed}] pesi classe: {weights.round(2)}")

    model = build_model().to(device).to(memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best, log = -1.0, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, True, use_amp)
        va, _, _ = run_epoch(model, val_loader, criterion, optimizer, device, False, use_amp)
        log.append({"epoch": epoch, **{f"train_{k}": v for k, v in tr.items()},
                    **{f"val_{k}": v for k, v in va.items()}, "seconds": time.time() - t0})
        print(f"[{name} s{seed}] {epoch}/{args.epochs} train_loss={tr['loss']:.4f} train_f1={tr['f1']:.4f} val_loss={va['loss']:.4f} val_f1={va['f1']:.4f} val_recall={va['recall']:.4f}")
        if va[args.select_metric] > best:
            best = va[args.select_metric]
            torch.save(model.state_dict(), out_dir / "best_model.pt")
    pd.DataFrame(log).to_csv(out_dir / "train_log.csv", index=False)

    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))
    te, y_true, y_pred = run_epoch(model, test_loader, criterion, optimizer, device, False, use_amp)
    cm = confusion_matrix(y_true, y_pred)
    print(f"[{name} s{seed}] TEST acc={te['acc']:.4f} f1={te['f1']:.4f} recall={te['recall']:.4f}\n{cm}")

    with open(out_dir / "test_results.txt", "w") as f:
        f.write(f"strategy: {name}\nseed: {seed}\nselect_metric: {args.select_metric}\ntest_accuracy: {te['acc']:.4f}\ntest_f1: {te['f1']:.4f}\n"
                f"test_recall_sensibile: {te['recall']:.4f}\nconfusion_matrix:\n{cm}\n")

    preds = parts["test"][["uri", "split"]].copy()
    preds["pred"] = y_pred
    preds.merge(all_labels, on="uri", how="left").to_csv(out_dir / "test_predictions.csv", index=False)

    del model, optimizer, train_loader, val_loader, test_loader
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images_dir", required=True)
    p.add_argument("--labels_dir", default="resnet152/final")
    p.add_argument("--output_dir", default="./output")
    p.add_argument("--strategies", nargs="+", default=STRATEGIES, choices=STRATEGIES)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--no_amp", action="store_true", help="Disattiva la mixed precision")
    p.add_argument("--select_metric", default="f1", choices=["f1", "recall"])
    p.add_argument("--num_workers", type=int, default=4)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    print(f"Device: {device} | AMP bf16: {use_amp}")

    all_labels = None
    for s in STRATEGIES:
        d = pd.read_csv(Path(args.labels_dir) / f"final_{s}.csv")[["uri", "label"]].rename(columns={"label": f"label_{s}"})
        all_labels = d if all_labels is None else all_labels.merge(d, on="uri")

    for seed in args.seeds:
        for name in args.strategies:
            train_strategy(name, seed, args, device, use_amp, all_labels)


if __name__ == "__main__":
    main()