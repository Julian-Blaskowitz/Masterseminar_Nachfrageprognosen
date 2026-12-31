import os
import numpy as np
import pandas as pd

# ==============================================================================
# 1. DATENIMPORT & ZEITLICHE ABGRENZUNG (FILIALE CA_3)
# ==============================================================================
# 1.1 Lokalen Projektpfad definieren und Zielordner anlegen (falls nicht vorhanden)
projekt_pfad = r"C:\Users\julian\Desktop\Masterseminar"
os.makedirs(projekt_pfad, exist_ok=True)

# 1.2 Kerntabellen des M5-Datensatzes direkt aus dem Projektordner einlesen
kalender = pd.read_csv(os.path.join(projekt_pfad, "calendar.csv"))
verkaeufe = pd.read_csv(os.path.join(projekt_pfad, "sales_train_evaluation.csv"))
preise = pd.read_csv(os.path.join(projekt_pfad, "sell_prices.csv"))

# 1.3 Verkaufs- und Preisdaten auf die kalifornische Referenzfiliale 'CA_3' einschränken
verkaeufe_ca3 = verkaeufe[verkaeufe["store_id"] == "CA_3"].copy().reset_index(drop=True)
preise_ca3 = preise[preise["store_id"] == "CA_3"].copy()

# 1.4 Kalendertabelle auf die 1.941 historischen Evaluationstage (d_1 bis d_1941) begrenzen
alle_tages_spalten = [spalte for spalte in verkaeufe_ca3.columns if spalte.startswith("d_")]
kalender_eval = kalender[kalender["d"].isin(alle_tages_spalten)].copy()
kalender_eval["datum_dt"] = pd.to_datetime(kalender_eval["date"])
kalender_eval = kalender_eval.sort_values("datum_dt").reset_index(drop=True)

# 1.5 Preistabelle auf die Kalenderwochen innerhalb des Evaluationszeitraums (bis d_1941) filtern
preise_ca3 = preise_ca3[preise_ca3["wm_yr_wk"].isin(kalender_eval["wm_yr_wk"])].copy()

# 1.6 Zentrale Stichtage passend zu den beiden Testzeiträumen (23.07.–19.08.2015 & 01.02.–28.02.2016) definieren:
# - stichtag_listung: Spätestens 2 Jahre vor Beginn von Testzeitraum 1 im Sortiment geführt
# - ende_trainingsfenster: Ende des 2-jährigen Zeitraums für die SBC-Nachfrageklassifikation
# - stichtag_preis_ende: Lückenlose Sortimentslistung bis einschließlich Ende von Testzeitraum 2
stichtag_listung = pd.Timestamp("2013-07-23")
ende_trainingsfenster = pd.Timestamp("2015-07-22")
stichtag_preis_ende = pd.Timestamp("2016-02-28")

# ==============================================================================
# 2. LISTUNGSDATUM, LÜCKENLOSE VERFÜGBARKEIT & ERSTEN VERKAUFSTAG BESTIMMEN
# ==============================================================================
# 2.1 Zugehörige Walmart-Wochen-IDs ('wm_yr_wk') und Anzahl benötigter Wochen (136 Wochen) ermitteln
start_woche_id = kalender_eval.loc[kalender_eval["datum_dt"] == stichtag_listung, "wm_yr_wk"].values[0]
ende_woche_id = kalender_eval.loc[kalender_eval["datum_dt"] == stichtag_preis_ende, "wm_yr_wk"].values[0]

benoetigte_wochen = kalender_eval[
    (kalender_eval["wm_yr_wk"] >= start_woche_id) & (kalender_eval["wm_yr_wk"] <= ende_woche_id)
]["wm_yr_wk"].unique()
anzahl_benoetigte_wochen = len(benoetigte_wochen)

# 2.2 Frühestes Listungsdatum laut Preistabelle ('sell_prices.csv') je Artikel ermitteln:
# Im M5-Datensatz existiert für einen Artikel erst ab dem Zeitpunkt ein Eintrag in 'sell_prices.csv',
# ab dem er in der jeweiligen Filiale tatsächlich im Sortiment geführt und verkauft werden kann.
wochen_startdaten = kalender_eval.groupby("wm_yr_wk", as_index=False)["datum_dt"].min()
preise_ca3_mit_datum = preise_ca3.merge(wochen_startdaten, on="wm_yr_wk", how="left")

erstes_preis_datum_df = (
    preise_ca3_mit_datum.groupby("item_id", as_index=False)["datum_dt"]
    .min()
    .rename(columns={"datum_dt": "listungsdatum_preis"})
)
verkaeufe_ca3 = verkaeufe_ca3.merge(erstes_preis_datum_df, on="item_id", how="left")

# 2.3 Lückenlose Sortimentsverfügbarkeit vom 23.07.2013 bis 28.02.2016 prüfen:
# Stellt sicher, dass nur Artikel ausgewählt werden, die (1) spätestens zum Startstichtag eingeführt
# wurden und (2) über alle 136 Wochen (104 Trainings- + 32 Testwochen) ohne Unterbrechung gelistet waren.
artikel_listung = preise_ca3.groupby("item_id")["wm_yr_wk"].agg(erste_woche="min").reset_index()
wochen_im_fenster = (
    preise_ca3[preise_ca3["wm_yr_wk"].isin(benoetigte_wochen)]
    .groupby("item_id")["wm_yr_wk"]
    .nunique()
    .reset_index(name="aktive_wochen")
)
gueltige_artikel_ids = artikel_listung.merge(wochen_im_fenster, on="item_id")
gueltige_artikel_ids = gueltige_artikel_ids[
    (gueltige_artikel_ids["erste_woche"] <= start_woche_id)
    & (gueltige_artikel_ids["aktive_wochen"] == anzahl_benoetigte_wochen)
]["item_id"]

# 2.4 Erstes tatsächliches Verkaufsdatum (Absatz > 0) im Trainingsfenster bis 22.07.2015 bestimmen
trainings_tages_spalten = kalender_eval.loc[kalender_eval["datum_dt"] <= ende_trainingsfenster, "d"].tolist()
trainings_datums_array = kalender_eval.loc[kalender_eval["datum_dt"] <= ende_trainingsfenster, "date"].values

verkaufs_matrix_training = verkaeufe_ca3[trainings_tages_spalten].values
erster_verkauf_idx = (verkaufs_matrix_training > 0).argmax(axis=1)
hat_verkauf = (verkaufs_matrix_training > 0).any(axis=1)
erste_verkaufsdaten = pd.to_datetime(trainings_datums_array[erster_verkauf_idx])
verkaeufe_ca3["erster_verkaufstag"] = np.where(hat_verkauf, erste_verkaufsdaten, pd.NaT)

# 2.5 Verkaufsdaten auf die lückenlos gelisteten Artikel einschränken
gueltige_artikel_df = (
    verkaeufe_ca3[verkaeufe_ca3["item_id"].isin(gueltige_artikel_ids)]
    .copy()
    .reset_index(drop=True)
)
print(f"Artikel in CA_3 gesamt: {len(verkaeufe_ca3)}")
print(f"Artikel gültig (lückenlos 23.07.2013 bis 28.02.2016): {len(gueltige_artikel_df)}\n")

# ==============================================================================
# 3. SYNTETOS-BOYLAN-KLASSIFIKATION (SBC: 23.07.2013–22.07.2015, OHNE 25.12.)
# ==============================================================================
# 3.1 Die 728 aktiven Handelstage des 2-jährigen Trainingsfensters abgrenzen
# (der 25.12. wird ausgeschlossen, da Walmart-Filialen an diesem Tag geschlossen sind)
gueltige_historie_tage = kalender_eval[
    (kalender_eval["datum_dt"] >= stichtag_listung)
    & (kalender_eval["datum_dt"] <= ende_trainingsfenster)
    & (~kalender_eval["date"].str.endswith("-12-25"))
]["d"].tolist()

historie_werte = gueltige_artikel_df[gueltige_historie_tage].values
anzahl_perioden = len(gueltige_historie_tage)

adi_liste = []
cv2_liste = []

# 3.2 Durchschnittliches Nachfrageintervall (ADI) und quadrierten Variationskoeffizienten (CV²) berechnen:
# - ADI = Gesamtanzahl Handelstage / Anzahl Tage mit positivem Absatz (> 0)
# - CV² = (Standardabweichung der positiven Absätze / Mittelwert der positiven Absätze)²
for i in range(len(gueltige_artikel_df)):
    zeitreihe = historie_werte[i]
    positive_verkaeufe = zeitreihe[zeitreihe > 0]
    anzahl_positiv = len(positive_verkaeufe)

    if anzahl_positiv == 0:
        adi_liste.append(np.nan)
        cv2_liste.append(np.nan)
        continue

    adi = anzahl_perioden / anzahl_positiv
    mittelwert_positiv = positive_verkaeufe.mean()
    std_positiv = positive_verkaeufe.std(ddof=1) if anzahl_positiv > 1 else 0.0
    cv2 = (std_positiv / mittelwert_positiv) ** 2 if mittelwert_positiv > 0 else 0.0

    adi_liste.append(adi)
    cv2_liste.append(cv2)

gueltige_artikel_df["ADI"] = adi_liste
gueltige_artikel_df["CV2"] = cv2_liste

# 3.3 Zuordnung zu den vier SBC-Nachfrageklassen anhand der Schwellenwerte ADI = 1,32 und CV² = 0,49:
# - Smooth:       ADI < 1,32 und CV² < 0,49 (regelmäßige, gleichmäßige Nachfrage)
# - Erratic:      ADI < 1,32 und CV² >= 0,49 (regelmäßige, aber stark schwankende Nachfrage)
# - Intermittent: ADI >= 1,32 und CV² < 0,49 (sporadische Nachfrage mit gleichmäßigen Mengen)
# - Lumpy:        ADI >= 1,32 und CV² >= 0,49 (sporadische Nachfrage mit stark schwankenden Mengen)
sbc_klassen = ["Smooth", "Erratic", "Intermittent", "Lumpy"]
sbc_bedingungen = [
    (gueltige_artikel_df["ADI"] < 1.32) & (gueltige_artikel_df["CV2"] < 0.49),
    (gueltige_artikel_df["ADI"] < 1.32) & (gueltige_artikel_df["CV2"] >= 0.49),
    (gueltige_artikel_df["ADI"] >= 1.32) & (gueltige_artikel_df["CV2"] < 0.49),
    (gueltige_artikel_df["ADI"] >= 1.32) & (gueltige_artikel_df["CV2"] >= 0.49),
]
gueltige_artikel_df["demand_class"] = np.select(sbc_bedingungen, sbc_klassen, default="Unbekannt")
gueltige_artikel_df = gueltige_artikel_df[gueltige_artikel_df["demand_class"] != "Unbekannt"].copy().reset_index(drop=True)

# 3.4 Verfügbare Grundgesamtheit je Schicht (Warengruppe × SBC-Klasse) zur Kontrolle ausgeben
grundgesamtheit = pd.crosstab(gueltige_artikel_df["cat_id"], gueltige_artikel_df["demand_class"])[sbc_klassen]
print(f"Verfügbare Grundgesamtheit je Zelle (Gültig: {len(gueltige_artikel_df)} | Kleinste Zelle: {int(grundgesamtheit.min().min())}):")
print(grundgesamtheit)
print("=" * 70)

# ==============================================================================
# 4. GESCHICHTETE ZUFALLSSTICHPROBEN ZIEHEN (STICHPROBE 1 & STICHPROBE 2)
# ==============================================================================
# 4.1 Ziehungspläne für beide Stichproben definieren:
# - Stichprobe 1 (120 Artikel): Gleichverteilt über alle 12 Schichten (10 Artikel je Zelle)
# - Stichprobe 2 (277 Artikel): Erweiterter Trainingspool für das Cross-Learning-Experiment (Analyse 4)
ziehplaene = {
    "Stichprobe_1": (
        "CA3_Stichprobe_1_120_Artikel.csv",
        {
            "FOODS":     {"Smooth": 10, "Erratic": 10, "Intermittent": 10, "Lumpy": 10},
            "HOBBIES":   {"Smooth": 10, "Erratic": 10, "Intermittent": 10, "Lumpy": 10},
            "HOUSEHOLD": {"Smooth": 10, "Erratic": 10, "Intermittent": 10, "Lumpy": 10},
        },
    ),
    "Stichprobe_2": (
        "CA3_Stichprobe_2_277_Artikel.csv",
        {
            "FOODS":     {"Smooth": 20, "Erratic": 30, "Intermittent": 20, "Lumpy": 20},
            "HOBBIES":   {"Smooth": 20, "Erratic": 27, "Intermittent": 20, "Lumpy": 20},
            "HOUSEHOLD": {"Smooth": 30, "Erratic": 10, "Intermittent": 30, "Lumpy": 30},
        },
    ),
}

zu_speichernde_spalten = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "listungsdatum_preis",
    "erster_verkaufstag",
    "ADI",
    "CV2",
    "demand_class",
]

# 4.2 Beide Stichproben reproduzierbar (random_state=42) ziehen, kontrollieren und speichern
for stichprobe_name, (dateiname_csv, schicht_plan) in ziehplaene.items():
    stichproben_teile = []

    for warengruppe, klassen_anzahlen in schicht_plan.items():
        for nachfrage_klasse, ziel_anzahl in klassen_anzahlen.items():
            schicht_pool = gueltige_artikel_df[
                (gueltige_artikel_df["cat_id"] == warengruppe)
                & (gueltige_artikel_df["demand_class"] == nachfrage_klasse)
            ]
            if len(schicht_pool) < ziel_anzahl:
                raise ValueError(
                    f"Zu wenige Artikel in Zelle ({warengruppe}, {nachfrage_klasse}): "
                    f"{len(schicht_pool)} verfügbar, {ziel_anzahl} benötigt!"
                )
            gezogene_artikel = schicht_pool.sample(n=ziel_anzahl, random_state=42)
            stichproben_teile.append(gezogene_artikel)

    gezogene_stichprobe_df = pd.concat(stichproben_teile, ignore_index=True)

    # 4.3 Kontrolltabelle (Warengruppe × SBC-Klasse inkl. Randsummen) in der Konsole ausgeben
    kontroll_tabelle = pd.crosstab(
        gezogene_stichprobe_df["cat_id"],
        gezogene_stichprobe_df["demand_class"],
        margins=True,
        margins_name="Gesamt",
    )[sbc_klassen + ["Gesamt"]]

    print(f"\nGezogene {stichprobe_name} (n = {len(gezogene_stichprobe_df)}):")
    print(kontroll_tabelle)

    # 4.4 Stichprobendatei im deutschen CSV-Format (Semikolon & Komma) im Projektordner speichern
    ausgabe_pfad = os.path.join(projekt_pfad, dateiname_csv)
    gezogene_stichprobe_df[zu_speichernde_spalten].to_csv(
        ausgabe_pfad, index=False, sep=";", decimal=","
    )
    print(f"Erfolgreich gespeichert unter: {ausgabe_pfad}")
