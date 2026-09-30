import pandas as pd

df_v1 = pd.read_csv("data/Immagini S4S-annotation.csv")
df_v2 = pd.read_csv("data/Immagini S4S nuove-annotation.csv")

annotator_mapping = {
    "federico.peiretti@unito.it": {"id": "Utente 1", "gender": "M"},
    "luca.schiavon@edu.unito.it": {"id": "Utente 2", "gender": "M"},
    "luca.traversa592@edu.unito.it": {"id": "Utente 3", "gender": "M"},
    "sara.zunino338@edu.unito.it": {"id": "Utente 4", "gender": "F"},
    "martina.audisio@edu.unito.it": {"id": "Utente 5", "gender": "F"},
    "matteo.tomaselli449@edu.unito.it": {"id": "Utente 6", "gender": "M"},
    "roberto.pegoraro@edu.unito.it": {"id": "Utente 7", "gender": "M"},
    "dennis.sayed2@gmail.com": {"id": "Utente 8", "gender": "M"},
    "noemie.petitjacqu@edu.unito.it": {"id": "Utente 9", "gender": "F"},
    "ruggero.pensa@unito.it": {"id": "Utente 10", "gender": "M"},
    "rpensa@gmail.com": {"id": "Utente 11", "gender": "M"},
}

df_sens1 = df_v1[df_v1["tag_category_name"] == "Sensibilità"].copy()
df_sens2 = df_v2[df_v2["tag_category_name"] == "Sensibilità"].copy()

for df in [df_sens1, df_sens2]:
    df["annotator_id"] = df["email"].map(lambda x: annotator_mapping[x]["id"])
    df["gender"] = df["email"].map(lambda x: annotator_mapping[x]["gender"])
    df["annotator_label"] = df["annotator_id"] + " (" + df["gender"] + ")"

annotatori_da_escludere = ["Utente 10 (M)", "Utente 11 (M)"]
df_sens1_clean = df_sens1[~df_sens1["annotator_label"].isin(annotatori_da_escludere)].copy()
df_sens2_clean = df_sens2[~df_sens2["annotator_label"].isin(annotatori_da_escludere)].copy()

df_sens1_clean.drop(columns=["email"], inplace=True)
df_sens2_clean.drop(columns=["email"], inplace=True)

print("Numero di annotazioni totali v1:", len(df_sens1_clean))
print("Numero di annotatori v1:", df_sens1_clean["annotator_id"].nunique())
print("Numero di immagini v1:", df_sens1_clean["uri"].nunique())

print("\nNumero di annotazioni totali v2:", len(df_sens2_clean))
print("Numero di annotatori v2:", df_sens2_clean["annotator_id"].nunique())
print("Numero di immagini v2:", df_sens2_clean["uri"].nunique())

df_sens2_clean.to_csv("data/Immagini S4S nuove-annotation gender.csv", index=False)
df_sens1_clean.to_csv("data/Immagini S4S-annotation gender.csv", index=False)

print("\nFatto. File salvati:")
print("  data/Immagini S4S-annotation gender.csv")
print("  data/Immagini S4S nuove-annotation gender.csv")