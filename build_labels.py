import numpy as np
import pandas as pd

# Caricamento dati
df_v1 = pd.read_csv("data/Immagini S4S-annotation gender.csv")
df_v2 = pd.read_csv("data/Immagini S4S nuove-annotation gender.csv")


# Costruzione label gender-agnostic: maggioranza assoluta dei voti, senza considerare il genere dell'annotatore.
labels_agnostic_v1 = df_v1.groupby(["uri", "tag_name"]).size().unstack(fill_value=0)
label_agnostic_v1 = labels_agnostic_v1.idxmax(axis=1)

labels_agnostic_v2 = df_v2.groupby(["uri", "tag_name"]).size().unstack(fill_value=0)
label_agnostic_v2 = labels_agnostic_v2.idxmax(axis=1)


# Costruzione label gender-debiased: le distribuzioni delle etichette dei
# gruppi M e F vengono combinate assegnando lo stesso peso ai due gruppi.
gender_label_distribution_v1 = (df_v1.groupby(["uri", "gender"])["tag_name"].value_counts(normalize=True).unstack(fill_value=0)
                                )
gender_label_distribution_v2 = (df_v2.groupby(["uri", "gender"])["tag_name"].value_counts(normalize=True).unstack(fill_value=0))

labels_debiased_score_v1 = gender_label_distribution_v1.groupby(level=0).mean()
labels_debiased_score_v2 = gender_label_distribution_v2.groupby(level=0).mean()

label_debiased_v1 = labels_debiased_score_v1.idxmax(axis=1)
label_debiased_v2 = labels_debiased_score_v2.idxmax(axis=1)


# Confronto agnostic - debiased
comparison_v1 = pd.DataFrame({"gender_agnostic": label_agnostic_v1, "gender_debiased": label_debiased_v1})
comparison_v2 = pd.DataFrame({"gender_agnostic": label_agnostic_v2, "gender_debiased": label_debiased_v2})

mismatch_v1 = comparison_v1[comparison_v1["gender_agnostic"] != comparison_v1["gender_debiased"]]
print("Numero di disaccordi (v1):", len(mismatch_v1))

mismatch_v2 = comparison_v2[comparison_v2["gender_agnostic"] != comparison_v2["gender_debiased"]]
print("Numero di disaccordi (v2):", len(mismatch_v2))


# Conteggio pareggi (ties) per ciascuna strategia
ties_debiased_v1 = labels_debiased_score_v1.eq(labels_debiased_score_v1.max(axis=1), axis=0).sum(axis=1)
ties_debiased_v2 = labels_debiased_score_v2.eq(labels_debiased_score_v2.max(axis=1), axis=0).sum(axis=1)
ties_agnostic_v1 = labels_agnostic_v1.eq(labels_agnostic_v1.max(axis=1), axis=0).sum(axis=1)
ties_agnostic_v2 = labels_agnostic_v2.eq(labels_agnostic_v2.max(axis=1), axis=0).sum(axis=1)

print("\nDistribuzione pareggi - agnostic v1:")
print(ties_agnostic_v1.value_counts())
print("\nDistribuzione pareggi - agnostic v2:")
print(ties_agnostic_v2.value_counts())
print("\nDistribuzione pareggi - debiased v1:")
print(ties_debiased_v1.value_counts())
print("\nDistribuzione pareggi - debiased v2:")
print(ties_debiased_v2.value_counts())


# Percentuale di cambio etichetta, solo sui casi validi (senza NaN)
comparison_valid_v1 = comparison_v1.dropna()
cambiamenti_v1 = comparison_valid_v1["gender_agnostic"] != comparison_valid_v1["gender_debiased"]
print("\nPercentuale di cambio etichetta (v1):")
print(cambiamenti_v1.value_counts(normalize=True).mul(100).round(2))

comparison_valid_v2 = comparison_v2.dropna()
cambiamenti_v2 = comparison_valid_v2["gender_agnostic"] != comparison_valid_v2["gender_debiased"]
print("\nPercentuale di cambio etichetta (v2):")
print(cambiamenti_v2.value_counts(normalize=True).mul(100).round(2))


# Tabella di transizione: agnostic -> debiased, solo dove cambia l'etichetta 
label_changes_v1 = comparison_valid_v1[comparison_valid_v1["gender_agnostic"] != comparison_valid_v1["gender_debiased"]]
transition_table_v1 = pd.crosstab(label_changes_v1["gender_agnostic"], label_changes_v1["gender_debiased"])
transition_table_v1 = transition_table_v1.reindex(
    index=["Non sensibile", "Sensibile"], columns=["Non sensibile", "Sensibile"], fill_value=0
)
transition_table_v1.index.name = "agnostic -> debiased"
transition_table_v1.columns.name = None
print("\nTabella di transizione (v1):")
print(transition_table_v1)

label_changes_v2 = comparison_valid_v2[comparison_valid_v2["gender_agnostic"] != comparison_valid_v2["gender_debiased"]]
transition_table_v2 = pd.crosstab(label_changes_v2["gender_agnostic"], label_changes_v2["gender_debiased"])
transition_table_v2 = transition_table_v2.reindex(
    index=["Non sensibile", "Sensibile"], columns=["Non sensibile", "Sensibile"], fill_value=0
)
transition_table_v2.index.name = "agnostic -> debiased"
transition_table_v2.columns.name = None
print("\nTabella di transizione (v2):")
print(transition_table_v2)


# Creazione dei dataset puliti: nei casi di pareggio (Sensibile/Non sensibile a pari punteggio), la label viene impostata a NaN
dataset_agnostic_v1 = label_agnostic_v1.rename("label").reset_index()
dataset_agnostic_v1.loc[ties_agnostic_v1.reindex(dataset_agnostic_v1["uri"]).values > 1, "label"] = np.nan

dataset_agnostic_v2 = label_agnostic_v2.rename("label").reset_index()
dataset_agnostic_v2.loc[ties_agnostic_v2.reindex(dataset_agnostic_v2["uri"]).values > 1, "label"] = np.nan

dataset_debiased_v1 = label_debiased_v1.rename("label").reset_index()
dataset_debiased_v1.loc[ties_debiased_v1.reindex(dataset_debiased_v1["uri"]).values > 1, "label"] = np.nan

dataset_debiased_v2 = label_debiased_v2.rename("label").reset_index()
dataset_debiased_v2.loc[ties_debiased_v2.reindex(dataset_debiased_v2["uri"]).values > 1, "label"] = np.nan

# Salvataggio 
dataset_agnostic_v1.to_csv("label_data/Dataset agnostic.csv", index=False)
dataset_debiased_v1.to_csv("label_data/Dataset debiased.csv", index=False)

dataset_agnostic_v2.to_csv("label_data/Dataset agnostic nuove.csv", index=False)
dataset_debiased_v2.to_csv("label_data/Dataset debiased nuove.csv", index=False)

print("\nFatto. File salvati in label_data/:")
print("  Dataset agnostic.csv")
print("  Dataset debiased.csv")
print("  Dataset agnostic nuove.csv")
print("  Dataset debiased nuove.csv")