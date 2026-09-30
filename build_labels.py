import numpy as np
import pandas as pd


df_v1 = pd.read_csv("data/Immagini S4S-annotation gender.csv")
df_v2 = pd.read_csv("data/Immagini S4S nuove-annotation gender.csv")


#label gender-agnostic: maggioranza assoluta dei voti, senza considerare il genere dell'annotatore.
labels_agnostic_v1 = df_v1.groupby(["uri", "tag_name"]).size().unstack(fill_value=0)
label_agnostic_v1 = labels_agnostic_v1.idxmax(axis=1)

labels_agnostic_v2 = df_v2.groupby(["uri", "tag_name"]).size().unstack(fill_value=0)
label_agnostic_v2 = labels_agnostic_v2.idxmax(axis=1)


#label gender-debiased: le distribuzioni delle etichette dei gruppi M e F vengono combinate assegnando lo stesso peso ai due gruppi.
gender_label_distribution_v1 = (df_v1.groupby(["uri", "gender"])["tag_name"].value_counts(normalize=True).unstack(fill_value=0))
gender_label_distribution_v2 = (df_v2.groupby(["uri", "gender"])["tag_name"].value_counts(normalize=True).unstack(fill_value=0))

labels_debiased_score_v1 = gender_label_distribution_v1.groupby(level=0).mean()
labels_debiased_score_v2 = gender_label_distribution_v2.groupby(level=0).mean()

label_debiased_v1 = labels_debiased_score_v1.idxmax(axis=1)
label_debiased_v2 = labels_debiased_score_v2.idxmax(axis=1)


#label female biased: più peso al gruppo F rispetto al gruppo M
W_GENDER = {"F": 2 / 3, "M": 1 / 3}

def weighted_gender_score(gender_label_distribution, w_gender):
    w = gender_label_distribution.index.get_level_values("gender").map(w_gender).values
    return gender_label_distribution.mul(w, axis=0).groupby(level=0).sum()

labels_fbiased_score_v1 = weighted_gender_score(gender_label_distribution_v1, W_GENDER)
labels_fbiased_score_v2 = weighted_gender_score(gender_label_distribution_v2, W_GENDER)

label_fbiased_v1 = labels_fbiased_score_v1.idxmax(axis=1)
label_fbiased_v2 = labels_fbiased_score_v2.idxmax(axis=1)


#conteggio ties per ciascuna strategia.
def count_ties(scores):
    is_max = np.isclose(scores.values, scores.max(axis=1).values[:, None])
    return pd.Series(is_max.sum(axis=1), index=scores.index)


ties_agnostic_v1 = count_ties(labels_agnostic_v1)
ties_agnostic_v2 = count_ties(labels_agnostic_v2)
ties_debiased_v1 = count_ties(labels_debiased_score_v1)
ties_debiased_v2 = count_ties(labels_debiased_score_v2)
ties_fbiased_v1 = count_ties(labels_fbiased_score_v1)
ties_fbiased_v2 = count_ties(labels_fbiased_score_v2)

print("\nDistribuzione pareggi: agnostic v1:")
print(ties_agnostic_v1.value_counts())
print("\nDistribuzione pareggi: agnostic v2:")
print(ties_agnostic_v2.value_counts())
print("\nDistribuzione pareggi: debiased v1:")
print(ties_debiased_v1.value_counts())
print("\nDistribuzione pareggi: debiased v2:")
print(ties_debiased_v2.value_counts())
print("\nDistribuzione pareggi: female biased v1:")
print(ties_fbiased_v1.value_counts())
print("\nDistribuzione pareggi: female biased v2:")
print(ties_fbiased_v2.value_counts())


#nei pareggi la label viene impostata a NaN
label_agnostic_v1 = label_agnostic_v1.where(ties_agnostic_v1 == 1)
label_agnostic_v2 = label_agnostic_v2.where(ties_agnostic_v2 == 1)
label_debiased_v1 = label_debiased_v1.where(ties_debiased_v1 == 1)
label_debiased_v2 = label_debiased_v2.where(ties_debiased_v2 == 1)
label_fbiased_v1 = label_fbiased_v1.where(ties_fbiased_v1 == 1)
label_fbiased_v2 = label_fbiased_v2.where(ties_fbiased_v2 == 1)

LABELS = ["Non sensibile", "Sensibile"]

# Confronto tra due strategie
def compare(label_a, label_b, name_a, name_b, version):
    comp = pd.DataFrame({name_a: label_a, name_b: label_b}).dropna()
    changed = comp[name_a] != comp[name_b]
    print(f"\n[{name_a} -> {name_b}] ({version}), casi validi: {len(comp)}")
    print("Numero di disaccordi:", int(changed.sum()))
    print("Percentuale di cambio etichetta:")
    print(changed.value_counts(normalize=True).mul(100).round(2))
    table = pd.crosstab(comp.loc[changed, name_a], comp.loc[changed, name_b])
    table = table.reindex(index=LABELS, columns=LABELS, fill_value=0)
    table.index.name = f"{name_a} -> {name_b}"
    table.columns.name = None
    print("Tabella di transizione:")
    print(table)


for version, ag, de, fb in [("v1", label_agnostic_v1, label_debiased_v1, label_fbiased_v1), 
                            ("v2", label_agnostic_v2, label_debiased_v2, label_fbiased_v2)]:
    compare(ag, de, "agnostic", "debiased", version)
    compare(ag, fb, "agnostic", "female biased", version)
    compare(de, fb, "debiased", "female biased", version)


# Creazione dei dataset puliti
dataset_agnostic_v1 = label_agnostic_v1.rename("label").reset_index()
dataset_agnostic_v2 = label_agnostic_v2.rename("label").reset_index()
dataset_debiased_v1 = label_debiased_v1.rename("label").reset_index()
dataset_debiased_v2 = label_debiased_v2.rename("label").reset_index()
dataset_fbiased_v1 = label_fbiased_v1.rename("label").reset_index()
dataset_fbiased_v2 = label_fbiased_v2.rename("label").reset_index()

dataset_agnostic_v1.to_csv("label_data/Dataset agnostic.csv", index=False)
dataset_debiased_v1.to_csv("label_data/Dataset debiased.csv", index=False)
dataset_fbiased_v1.to_csv("label_data/Dataset female biased.csv", index=False)

dataset_agnostic_v2.to_csv("label_data/Dataset agnostic nuove.csv", index=False)
dataset_debiased_v2.to_csv("label_data/Dataset debiased nuove.csv", index=False)
dataset_fbiased_v2.to_csv("label_data/Dataset female biased nuove.csv", index=False)

print("\nFatto. File salvati in label_data/:")
print("  Dataset agnostic.csv")
print("  Dataset debiased.csv")
print("  Dataset female biased.csv")
print("  Dataset agnostic nuove.csv")
print("  Dataset debiased nuove.csv")
print("  Dataset female biased nuove.csv")