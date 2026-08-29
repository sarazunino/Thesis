import pandas as pd

df_v1 = pd.read_csv("data/Immagini S4S-annotation.csv")
df_v2 = pd.read_csv("data/Immagini S4S nuove-annotation.csv")

df_sens1 = df_v1[df_v1["tag_category_name"] == "Sensibilità"].copy()
df_sens2 = df_v2[df_v2["tag_category_name"] == "Sensibilità"].copy()

print("Numero di annotazioni totali v1:", len(df_sens1))
print("Numero di annotatori v1:", df_sens1["email"].nunique())
print("Numero di immagini v1:", df_sens1["uri"].nunique())

print("Numero di annotazioni totali v2:", len(df_sens2))
print("Numero di annotatori v2:", df_sens2["email"].nunique())
print("Numero di immagini v2:", df_sens2["uri"].nunique())

annotations_per_annotator_v1 = df_sens1.groupby("email").size().sort_values(ascending=False)
print("\nAnnotazioni per annotatore (v1):")
print(annotations_per_annotator_v1)

annotations_per_annotator_v2 = df_sens2.groupby("email").size().sort_values(ascending=False)
print("\nAnnotazioni per annotatore (v2):")
print(annotations_per_annotator_v2)

annotatori_da_escludere = ["rpensa@gmail.com", "ruggero.pensa@unito.it"]
df_sens1_clean = df_sens1[~df_sens1["email"].isin(annotatori_da_escludere)].copy()
df_sens2_clean = df_sens2[~df_sens2["email"].isin(annotatori_da_escludere)].copy()

print("\nDopo l'esclusione:")
print("Numero di annotazioni totali v1:", len(df_sens1_clean))
print("Numero di annotatori v1:", df_sens1_clean["email"].nunique())
print("Numero di immagini v1:", df_sens1_clean["uri"].nunique())

print("Numero di annotazioni totali v2:", len(df_sens2_clean))
print("Numero di annotatori v2:", df_sens2_clean["email"].nunique())
print("Numero di immagini v2:", df_sens2_clean["uri"].nunique())

gender_map = {
    "federico.peiretti@unito.it": "M",
    "luca.schiavon@edu.unito.it": "M",
    "luca.traversa592@edu.unito.it": "M",
    "sara.zunino338@edu.unito.it": "F",
    "martina.audisio@edu.unito.it": "F",
    "matteo.tomaselli449@edu.unito.it": "M",
    "roberto.pegoraro@edu.unito.it": "M",
    "dennis.sayed2@gmail.com": "M",
    "noemie.petitjacqu@edu.unito.it": "F",
}

df_sens2_clean["gender"] = df_sens2_clean["email"].map(gender_map)
df_sens1_clean["gender"] = df_sens1_clean["email"].map(gender_map)

df_sens2_clean.to_csv("data/Immagini S4S nuove-annotation gender.csv", index=False)
df_sens1_clean.to_csv("data/Immagini S4S-annotation gender.csv", index=False)

print("\nFatto. File salvati:")
print("  data/Immagini S4S-annotation gender.csv")
print("  data/Immagini S4S nuove-annotation gender.csv")