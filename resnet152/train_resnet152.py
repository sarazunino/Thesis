import argparse
import os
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


# CONFIGURAZIONE 
ID_COL = "uri"
LABEL_COL = "label"
IMG_EXT = ".jpg"  
LABEL_MAP = None  


def image_path_for_id(images_dir: Path, image_id, split: str) -> Path:
    return images_dir / split / f"{image_id}{IMG_EXT}"


# DATASET
class SensitiveImagesDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, images_dir: Path, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.images_dir = images_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = image_path_for_id(self.images_dir, row[ID_COL], row["split"])
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = row[LABEL_COL]
        return image, torch.tensor(label, dtype=torch.long)


# MODELLO
def build_model() -> nn.Module:
    model = models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V2)

    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 2)
    return model


# TRAIN
def run_epoch(model, dataloader, criterion, optimizer, device, train: bool, use_amp: bool = False):
    model.train() if train else model.eval()

    total_loss = 0.0
    all_preds, all_labels = [], []

    torch.set_grad_enabled(train)
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        if train:
            optimizer.zero_grad()

        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(images)
                loss = criterion(outputs, labels)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)

        if train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / len(dataloader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)  
    return avg_loss, acc, f1, recall, all_labels, all_preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels_csv", type=str, required=True, help="Percorso al csv delle etichette (label_agnostic.csv o label_debiased.csv)")
    parser.add_argument("--images_dir", type=str, required=True, help="Cartella contenente le immagini")
    parser.add_argument("--output_dir", type=str, default="./output", help="Dove salvare checkpoint e log")
    parser.add_argument("--run_name", type=str, required=True, help="Nome identificativo dell'esperimento, es. 'agnostic' o 'debiased'")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=16, help="Più piccolo di prima")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate basso di default")
    parser.add_argument("--use_amp", action="store_true", help="Usa mixed precision (bfloat16)")
    parser.add_argument("--select_metric", type=str, default="f1", choices=["f1", "recall"], help="Metrica su cui scegliere il checkpoint migliore (default f1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4, help="Processi paralleli per il caricamento immagini")
    args = parser.parse_args()

    output_dir = Path(args.output_dir) / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.run_name}] Device: {device}")

    df = pd.read_csv(args.labels_csv)
    if LABEL_MAP is not None:
        df[LABEL_COL] = df[LABEL_COL].map(LABEL_MAP)
    df = df.dropna(subset=[LABEL_COL])
    df[LABEL_COL] = df[LABEL_COL].astype(int)

    if "split" not in df.columns:
        raise ValueError("Il csv non contiene la colonna 'split'")

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]
    print(f"[{args.run_name}] Train: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_transform = transforms.Compose([transforms.Resize(256),transforms.RandomCrop(224),transforms.RandomHorizontalFlip(),transforms.ToTensor(),normalize,])
    
    eval_transform = transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),normalize,])

    images_dir = Path(args.images_dir)
    train_ds = SensitiveImagesDataset(train_df, images_dir, train_transform)
    val_ds = SensitiveImagesDataset(val_df, images_dir, eval_transform)
    test_ds = SensitiveImagesDataset(test_df, images_dir, eval_transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # --- modello, loss, optimizer ---
    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[{args.run_name}] Fine-tuning completo -- parametri allenabili: {n_trainable:,} / {n_total:,} "
          f"({n_trainable / n_total * 100:.1f}%)")
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr)

    best_val_metric = -1.0
    log_path = output_dir / "train_log.csv"
    with open(log_path, "w") as f:
        f.write("epoch,train_loss,train_acc,train_f1,train_recall,val_loss,val_acc,val_f1,val_recall,seconds\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc, train_f1, train_recall, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, train=True, use_amp=args.use_amp)

        val_loss, val_acc, val_f1, val_recall, _, _ = run_epoch(model, val_loader, criterion, optimizer, device, train=False, use_amp=args.use_amp)
        dt = time.time() - t0

        print(f"[{args.run_name}] Epoch {epoch}/{args.epochs} "
              f"train_loss={train_loss:.4f} train_f1={train_f1:.4f} train_recall={train_recall:.4f} "
              f"val_loss={val_loss:.4f} val_f1={val_f1:.4f} val_recall={val_recall:.4f} ({dt:.1f}s)")

        with open(log_path, "a") as f:
            f.write(f"{epoch},{train_loss:.4f},{train_acc:.4f},{train_f1:.4f},{train_recall:.4f},"
                    f"{val_loss:.4f},{val_acc:.4f},{val_f1:.4f},{val_recall:.4f},{dt:.1f}\n")

        val_metric = val_f1 if args.select_metric == "f1" else val_recall
        if val_metric > best_val_metric:
            best_val_metric = val_metric
            torch.save(model.state_dict(), output_dir / "best_model.pt")

    # --- valutazione finale su test set, con il modello migliore ---
    model.load_state_dict(torch.load(output_dir / "best_model.pt", map_location=device))
    test_loss, test_acc, test_f1, test_recall, test_labels, test_preds = run_epoch(
        model, test_loader, criterion, optimizer, device, train=False, use_amp=args.use_amp
    )
    cm = confusion_matrix(test_labels, test_preds)

    print(f"[{args.run_name}] TEST  acc={test_acc:.4f}  f1={test_f1:.4f}  recall_sensibile={test_recall:.4f}")
    print(f"[{args.run_name}] Confusion matrix:\n{cm}")

    with open(output_dir / "test_results.txt", "w") as f:
        f.write(f"run_name: {args.run_name}\n")
        f.write(f"labels_csv: {args.labels_csv}\n")
        f.write(f"select_metric: {args.select_metric}\n")
        f.write(f"test_accuracy: {test_acc:.4f}\n")
        f.write(f"test_f1: {test_f1:.4f}\n")
        f.write(f"test_recall_sensibile: {test_recall:.4f}\n")
        f.write(f"confusion_matrix:\n{cm}\n")

    test_df = test_df.copy()
    test_df["pred"] = test_preds
    test_df["true"] = test_labels
    test_df.to_csv(output_dir / "test_predictions.csv", index=False)

    print(f"[{args.run_name}] Fatto. Risultati salvati in: {output_dir}")


if __name__ == "__main__":
    main()