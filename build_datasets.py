import os
from pathlib import Path

import pandas as pd

LABEL_MAP = {"Sensibile": 1, "Non sensibile": 0}
BASE_IMAGES_DIR = "./images"
SUBFOLDERS = ["train", "val", "test"]
IMG_EXT = ".jpg"


# unione dei lotti e allineamento dei casi ambigui
def load_and_merge(base_csv: str, nuove_csv: str) -> pd.DataFrame:
    df_base = pd.read_csv(base_csv)
    df_nuove = pd.read_csv(nuove_csv)
    df = pd.concat([df_base, df_nuove], ignore_index=True)

    n_dup = df["uri"].duplicated().sum()
    if n_dup > 0:
        print(f"  ATTENZIONE: {n_dup} uri duplicati tra {base_csv} e {nuove_csv}")
    return df


def prepare(agnostic_base, agnostic_nuove, debiased_base, debiased_nuove, output_dir="label_clean"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== PARTE 1: unione lotti e allineamento casi ambigui ===")
    print("Carico e unisco i lotti...")
    agn = load_and_merge(agnostic_base, agnostic_nuove)
    deb = load_and_merge(debiased_base, debiased_nuove)

    print(f"Agnostic totale: {len(agn)} righe")
    print(f"Debiased totale: {len(deb)} righe")

    only_in_agn = set(agn["uri"]) - set(deb["uri"])
    only_in_deb = set(deb["uri"]) - set(agn["uri"])
    if only_in_agn or only_in_deb:
        print(f"  ATTENZIONE: {len(only_in_agn)} uri presenti solo in agnostic, "
              f"{len(only_in_deb)} solo in debiased.")

    merged = agn.merge(deb, on="uri", how="inner", suffixes=("_agn", "_deb"))

    is_nan_agn = merged["label_agn"].isna()
    is_nan_deb = merged["label_deb"].isna()
    excluded_mask = is_nan_agn | is_nan_deb

    n_total = len(merged)
    n_excluded = excluded_mask.sum()
    print(f"\nUri in comune tra agnostic e debiased: {n_total}")
    print(f"  di cui NaN solo in agnostic: {(is_nan_agn & ~is_nan_deb).sum()}")
    print(f"  di cui NaN solo in debiased: {(is_nan_deb & ~is_nan_agn).sum()}")
    print(f"  di cui NaN in entrambi:      {(is_nan_agn & is_nan_deb).sum()}")
    print(f"Totale uri esclusi (ambigui in almeno una versione): {n_excluded}")
    print(f"Uri rimanenti dopo pulizia: {n_total - n_excluded}")

    excluded_df = merged.loc[excluded_mask, ["uri", "label_agn", "label_deb"]]
    excluded_df.to_csv(output_dir / "excluded_ids.csv", index=False)

    clean = merged.loc[~excluded_mask].copy()

    agn_clean = clean[["uri", "label_agn"]].rename(columns={"label_agn": "label"})
    deb_clean = clean[["uri", "label_deb"]].rename(columns={"label_deb": "label"})

    agn_clean["label"] = agn_clean["label"].map(LABEL_MAP)
    deb_clean["label"] = deb_clean["label"].map(LABEL_MAP)

    assert agn_clean["label"].isna().sum() == 0, "Restano NaN in agnostic dopo il mapping!"
    assert deb_clean["label"].isna().sum() == 0, "Restano NaN in debiased dopo il mapping!"

    agn_clean.to_csv(output_dir / "label_agnostic_clean.csv", index=False)
    deb_clean.to_csv(output_dir / "label_debiased_clean.csv", index=False)

    print(f"\nDistribuzione classi - agnostic pulito:\n{agn_clean['label'].value_counts()}")
    print(f"\nDistribuzione classi - debiased pulito:\n{deb_clean['label'].value_counts()}")

    print(f"\nFile salvati in: {output_dir.resolve()}")
    print("  - label_agnostic_clean.csv")
    print("  - label_debiased_clean.csv")
    print("  - excluded_ids.csv\n")

    return agn_clean, deb_clean

# aggiunta dello split e creazione dei csv finali
def scan_split_folders() -> pd.DataFrame:
    rows = []
    for sub in SUBFOLDERS:
        path = Path(BASE_IMAGES_DIR) / sub
        if not path.exists():
            print(f"ATTENZIONE: cartella non trovata: {path}")
            continue
        for filename in os.listdir(path):
            stem, ext = os.path.splitext(filename)
            if not stem.isdigit():
                continue
            rows.append({"uri": int(stem), "split": sub})

    df = pd.DataFrame(rows)
    dup = df["uri"].duplicated().sum()
    if dup > 0:
        print(f"ATTENZIONE: {dup} uri compaiono in piu' di una cartella split (controlla duplicati tra train/val/test).")
    return df


def build_final(labels_df: pd.DataFrame, split_df: pd.DataFrame, output_csv: str):
    merged = labels_df.merge(split_df, on="uri", how="left")

    missing_image = merged["split"].isna()
    n_missing = missing_image.sum()
    if n_missing > 0:
        print(f"  ATTENZIONE ({output_csv}): {n_missing} uri hanno una label ma "
              f"nessuna immagine trovata in train/val/test. Vengono esclusi.")
        merged.loc[missing_image, ["uri"]].to_csv(
            output_csv.replace(".csv", "_missing_images.csv"), index=False
        )

    final_df = merged.loc[~missing_image].copy()
    final_df["split"] = final_df["split"].astype(str)
    final_df.to_csv(output_csv, index=False)

    print(f"{output_csv}: {len(final_df)} righe totali")
    print(final_df["split"].value_counts())
    print(final_df.groupby("split")["label"].value_counts())
    print()


if __name__ == "__main__":
    agn_clean, deb_clean = prepare(
        agnostic_base="label_data/Dataset agnostic.csv",
        agnostic_nuove="label_data/Dataset agnostic nuove.csv",
        debiased_base="label_data/Dataset debiased.csv",
        debiased_nuove="label_data/Dataset debiased nuove.csv",
        output_dir="label_clean",
    )

    print("=== PARTE 2: scansione split e creazione csv finali ===")
    print("Scansiono le cartelle immagini per split...")
    split_df = scan_split_folders()
    print(f"Trovate {len(split_df)} immagini totali nelle cartelle train/val/test.\n")

    output_dir = Path("resnet152/final")
    output_dir.mkdir(parents=True, exist_ok=True)

    build_final(agn_clean, split_df, str(output_dir / "final_agnostic.csv"))
    build_final(deb_clean, split_df, str(output_dir / "final_debiased.csv"))

    print(f"Fatto. Dataset finali pronti in {output_dir}/")