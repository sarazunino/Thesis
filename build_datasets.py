import os
from functools import reduce
from pathlib import Path
import pandas as pd

LABEL_MAP = {"Sensibile": 1, "Non sensibile": 0}
AMBIGUOUS_VALUE = 0.5
BASE_IMAGES_DIR = "./images"
SUBFOLDERS = ["train", "val", "test"]
OUTPUT_DIR = Path("resnet50/final")

STRATEGIES = {
    "agnostic": ("label_data/Dataset agnostic.csv", "label_data/Dataset agnostic nuove.csv"),
    "debiased": ("label_data/Dataset debiased.csv", "label_data/Dataset debiased nuove.csv"),
    "female_biased": ("label_data/Dataset female biased.csv", "label_data/Dataset female biased nuove.csv"),
}


def load_and_merge(base_csv, nuove_csv):
    df = pd.concat([pd.read_csv(base_csv), pd.read_csv(nuove_csv)], ignore_index=True)
    n_dup = df["uri"].duplicated().sum()
    if n_dup > 0:
        print(f"!!!: {n_dup} uri duplicati tra {base_csv} e {nuove_csv}")
    return df


def scan_split_folders():
    rows = []
    for sub in SUBFOLDERS:
        path = Path(BASE_IMAGES_DIR) / sub
        if not path.exists():
            print(f"ATTENZIONE: cartella non trovata: {path}")
            continue
        for filename in os.listdir(path):
            stem, _ = os.path.splitext(filename)
            if stem.isdigit():
                rows.append({"uri": int(stem), "split": sub})
    df = pd.DataFrame(rows)
    n_dup = df["uri"].duplicated().sum()
    if n_dup > 0:
        print(f"!!!: {n_dup} uri compaiono in più cartelle split.")
    return df


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    loaded = {name: load_and_merge(*paths) for name, paths in STRATEGIES.items()}

    label_cols = [f"label_{name}" for name in loaded]
    merged = reduce(
        lambda left, right: left.merge(right, on="uri", how="inner"),
        [df[["uri", "label"]].rename(columns={"label": f"label_{name}"}) for name, df in loaded.items()],
    )
    merged["n_ambiguous"] = merged[label_cols].isna().sum(axis=1)
    print(f"Uri in comune: {len(merged)}")
    print("Immagini per numero di strategie in pareggio:")
    print(merged["n_ambiguous"].value_counts().sort_index())

    split_df = scan_split_folders()

    for name in loaded:
        df = (merged[["uri", f"label_{name}"]]
              .rename(columns={f"label_{name}": "label"})
              .assign(label=lambda d: d["label"].map(LABEL_MAP).fillna(AMBIGUOUS_VALUE))
              .merge(split_df, on="uri", how="inner"))
        out = OUTPUT_DIR / f"final_{name}.csv"
        df.to_csv(out, index=False)
        print(f"\n{out}: {len(df)} righe")
        print(df.groupby("split")["label"].value_counts())

    # solo per l'analisi (non serve al training)
    ambiguity = merged[["uri", "n_ambiguous"]].merge(split_df, on="uri", how="inner")
    ambiguity.to_csv(OUTPUT_DIR / "ambiguity_info.csv", index=False)