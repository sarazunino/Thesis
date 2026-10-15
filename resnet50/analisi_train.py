import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

S = ["agnostic", "debiased", "female_biased"]
OUT = Path("output_r50")
LAB = [f"label_{s}" for s in S]
rng = np.random.default_rng(0)
B = 2000


def mean_prob(n):
    d = pd.concat([pd.read_csv(f) for f in sorted((OUT / n).glob("seed*/test_predictions.csv"))])
    return d.groupby("uri")["prob_sensibile"].mean().rename(f"p_{n}")


first = pd.read_csv(next((OUT / S[0]).glob("seed*/test_predictions.csv")))[["uri"] + LAB]
df = first.set_index("uri").join([mean_prob(n) for n in S]).reset_index()

ag, fb = df["label_agnostic"], df["label_female_biased"]
df["group"] = np.select(
    [df[LAB].nunique(axis=1) == 1, (ag == 1) & (fb == 0), (ag == 0) & (fb == 1), ag == AMB if (AMB := 0.5) else False],
    ["stabili", "ag=1 -> fb=0", "ag=0 -> fb=1", "agnostic ambigua"], default="altre contese")


def ci(x, f=np.mean):
    x = np.asarray(x)
    s = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(B)]
    return np.percentile(s, [2.5, 97.5]).round(3)


print("=== Numerosità gruppi (test) ===")
print(df["group"].value_counts().to_string())

print("\n=== Probabilità media predetta per gruppo ===")
print(df.groupby("group")[[f"p_{n}" for n in S]].mean().round(3).to_string())

print("\n=== Brier vs label PROPRIA (errore del modello sulle proprie label) ===")
brier = pd.DataFrame({n: (df[f"p_{n}"] - df[f"label_{n}"]) ** 2 for n in S})
print(brier.groupby(df["group"]).mean().round(4).to_string())

print("\n=== Spostamento p(female_biased) - p(agnostic) per gruppo, IC 95% ===")
diff = df["p_female_biased"] - df["p_agnostic"]
for g, d in diff.groupby(df["group"]):
    print(f"{g:20s} n={len(d):4d}  media={d.mean():+.3f}  IC={ci(d)}")

print("\n=== AUC sulle immagini STABILI (stessa label per tutti), IC 95% ===")
st = df[(df["group"] == "stabili") & (df["label_agnostic"] != 0.5)]
y = st["label_agnostic"].astype(int).to_numpy()
for n in S:
    p = st[f"p_{n}"].to_numpy()
    idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]
    aucs = [roc_auc_score(y[i], p[i]) for i in idx if len(np.unique(y[i])) > 1]
    print(f"{n:14s} AUC={roc_auc_score(y, p):.3f}  IC={np.percentile(aucs, [2.5, 97.5]).round(3)}")