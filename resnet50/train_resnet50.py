import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from sklearn.metrics import f1_score, recall_score, roc_auc_score, average_precision_score
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True
torch.backends.cudnn.benchmark = True

STRATEGIES = ["agnostic", "debiased", "female_biased"]
IMG_EXT = ".jpg"
AMB = 0.5
REF = "agnostic"


class ImagesDataset(Dataset):
    def __init__(self, df, images_dir, transform):
        self.df = df.reset_index(drop=True)
        self.images_dir, self.transform = images_dir, transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(self.images_dir / r["split"] / f"{r['uri']}{IMG_EXT}").convert("RGB")
        return self.transform(img), torch.tensor(r["label"], dtype=torch.float32)


def build_model():
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


def soft_bce(logit, y, pos_w):
    """BCE con target soft (0 / 0.5 / 1). pos_w pesa solo i positivi netti (y == 1);
    con pos_w = 1 è la BCE standard e le probabilità restano calibrate."""
    loss = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    w = 1.0 + (pos_w - 1.0) * (y == 1.0).float()
    return (loss * w).sum() / w.sum()


def metrics(labels, probs, thr):
    labels, probs = np.asarray(labels, dtype=float), np.asarray(probs)
    clear = labels != AMB
    y, p = labels[clear].astype(int), probs[clear]
    two = len(np.unique(y)) > 1
    return {
        "auc": roc_auc_score(y, p) if two else float("nan"),
        "ap": average_precision_score(y, p) if two else float("nan"),
        "f1": f1_score(y, p > thr, zero_division=0),
        "recall": recall_score(y, p > thr, zero_division=0),
        "amb_n": int((~clear).sum()),
        "amb_dev": float(np.abs(probs[~clear] - 0.5).mean()) if (~clear).any() else float("nan"),
    }


def best_threshold(labels, probs):
    labels, probs = np.asarray(labels, dtype=float), np.asarray(probs)
    clear = labels != AMB
    y, p = labels[clear].astype(int), probs[clear]
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[np.argmax([f1_score(y, p > t, zero_division=0) for t in grid])])


def train_epoch(model, loader, optimizer, device, use_amp, pos_w):
    model.train()
    total = 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(x).squeeze(1)
        loss = soft_bce(out.float(), y, pos_w)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)


@torch.no_grad()
def predict(model, loader, device, use_amp, pos_w):
    model.eval()
    total, labels, probs = 0.0, [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model(x).squeeze(1)
        out = out.float()
        total += soft_bce(out, y, pos_w).item() * x.size(0)
        probs += torch.sigmoid(out).cpu().tolist()
        labels += y.cpu().tolist()
    return total / len(loader.dataset), np.array(labels), np.array(probs)


def train_strategy(name, seed, args, device, use_amp, all_labels):
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir = Path(args.output_dir) / name / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(Path(args.labels_dir) / f"final_{name}.csv")
    parts = {s: df[df["split"] == s] for s in ["train", "val", "test"]}
    print(f"[{name} s{seed}] " + "  ".join(
        f"{s}: {len(d)} (amb: {(d['label'] == AMB).sum()})" for s, d in parts.items()))

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([transforms.Resize(256), transforms.RandomCrop(224),
                                   transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
    eval_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                  transforms.ToTensor(), norm])
    images_dir = Path(args.images_dir)

    def loader(split, tf, shuffle):
        return DataLoader(ImagesDataset(parts[split], images_dir, tf), batch_size=args.batch_size,
                          shuffle=shuffle, num_workers=args.num_workers,
                          pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
    train_loader, val_loader, test_loader = (loader("train", train_tf, True),
                                             loader("val", eval_tf, False),
                                             loader("test", eval_tf, False))

    model = build_model().to(device).to(memory_format=torch.channels_last)
    head = list(model.fc.parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": args.lr_backbone},
                                   {"params": head, "lr": args.lr_head}], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best, best_state, log = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss = train_epoch(model, train_loader, optimizer, device, use_amp, args.pos_weight)
        scheduler.step()
        va_loss, va_y, va_p = predict(model, val_loader, device, use_amp, args.pos_weight)
        va = metrics(va_y, va_p, 0.5)
        log.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                    **{f"val_{k}": v for k, v in va.items()}, "seconds": time.time() - t0})
        print(f"[{name} s{seed}] {epoch}/{args.epochs} train_loss={tr_loss:.4f} val_loss={va_loss:.4f} "
              f"val_auc={va['auc']:.4f} val_ap={va['ap']:.4f} val_amb_dev={va['amb_dev']:.3f}")
        score = va[args.select_metric]
        if best_state is None or score > best:
            best = score
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    pd.DataFrame(log).to_csv(out_dir / "train_log.csv", index=False)

    # best model: soglia scelta sul val (label proprie), poi test
    model.load_state_dict(best_state)
    _, va_y, va_p = predict(model, val_loader, device, use_amp, args.pos_weight)
    thr = best_threshold(va_y, va_p)
    _, te_y, te_p = predict(model, test_loader, device, use_amp, args.pos_weight)
    te = metrics(te_y, te_p, thr)

    ref_labels = parts["test"][["uri"]].merge(all_labels, on="uri", how="left")[f"label_{REF}"].to_numpy()
    ref = metrics(ref_labels, te_p, thr)
    print(f"[{name} s{seed}] TEST (label proprie) auc={te['auc']:.4f} ap={te['ap']:.4f} "
          f"f1={te['f1']:.4f} recall={te['recall']:.4f} thr={thr:.2f} | amb n={te['amb_n']} dev={te['amb_dev']:.3f}")
    print(f"[{name} s{seed}] TEST vs {REF}: auc={ref['auc']:.4f} ap={ref['ap']:.4f} f1={ref['f1']:.4f}")

    preds = parts["test"][["uri"]].copy()
    preds["prob_sensibile"] = te_p
    preds.merge(all_labels, on="uri", how="left").to_csv(out_dir / "test_predictions.csv", index=False)

    res = {"strategy": name, "seed": seed, "thr": thr,
           **{k: te[k] for k in ["auc", "ap", "f1", "recall", "amb_n", "amb_dev"]},
           "ref_auc": ref["auc"], "ref_ap": ref["ap"], "ref_f1": ref["f1"],
           "pred_pos_rate_05": float((te_p > 0.5).mean())}
    del model, optimizer, best_state, train_loader, val_loader, test_loader
    torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images_dir", required=True)
    p.add_argument("--labels_dir", default="resnet50/final")
    p.add_argument("--output_dir", default="./output_r50")
    p.add_argument("--strategies", nargs="+", default=STRATEGIES, choices=STRATEGIES)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr_backbone", type=float, default=3e-5)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--pos_weight", type=float, default=1.0)
    p.add_argument("--select_metric", default="auc", choices=["auc", "ap", "f1"])
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--num_workers", type=int, default=4)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    print(f"Device: {device} | AMP bf16: {use_amp}")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    all_labels = None
    for s in STRATEGIES:
        d = pd.read_csv(Path(args.labels_dir) / f"final_{s}.csv")[["uri", "label"]].rename(columns={"label": f"label_{s}"})
        all_labels = d if all_labels is None else all_labels.merge(d, on="uri")

    results = [train_strategy(n, s, args, device, use_amp, all_labels)
               for s in args.seeds for n in args.strategies]
    summary = pd.DataFrame(results)
    summary.to_csv(Path(args.output_dir) / "summary.csv", index=False)
    cols = ["auc", "ap", "f1", "recall", "amb_dev", "ref_auc", "ref_ap", "pred_pos_rate_05"]
    print("\n=== Media e std sui seed ===")
    print(summary.groupby("strategy")[cols].agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()