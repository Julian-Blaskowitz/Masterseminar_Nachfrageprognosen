import os
import numpy as np
import pandas as pd

# ==============================================================================
# 1. DATENIMPORT
# ==============================================================================
# 1.1 Projektpfad definieren (Raw-String 'r' verhindert Escape-Zeichen-Fehler bei Backslashes)
projekt_pfad = r"C:\Users\julian\Desktop\Masterseminar"

# 1.2 Einlesen der drei Kerntabellen des M5-Datensatzes direkt aus dem Projektordner:
# - kalender: Mapping zwischen Datum, Kalenderwoche (wm_yr_wk) und Tages-ID (d_1 bis d_1969)
# - preise: Wöchentliche Verkaufspreise je Artikel und Filiale (Indikator für Sortimentslistung)
# - verkaeufe: Tägliche Verkaufsstückzahlen (d_1 bis d_1941) inkl. Artikel- und Filial-Hierarchie
kalender = pd.read_csv(os.path.join(projekt_pfad, "calendar.csv"))
preise = pd.read_csv(os.path.join(projekt_pfad, "sell_prices.csv"))
verkaeufe = pd.read_csv(os.path.join(projekt_pfad, "sales_train_evaluation.csv"))


# ==============================================================================
# 2. ZEITRAUM-DEFINITION & KALENDER-FILTERUNG (GEMÄSS KAPITEL 4.4)
# ==============================================================================
# 2.1 Alle historischen Tages-Spalten aus der Verkaufstabelle extrahieren (d_1 bis d_1941)
alle_tages_spalten = [spalte for spalte in verkaeufe.columns if spalte.startswith("d_")]

# 2.2 Kalendertabelle (1.969 Tage) auf die 1.941 Tage der Verkaufsdatei zuschneiden,
# um die letzten 28 Tage (d_1942 bis d_1969, geheimer Kaggle-Testzeitraum ohne Verkaufsdaten) auszuschließen
kalender_eval = kalender[kalender["d"].isin(alle_tages_spalten)].copy()

# 2.3 Stichtage in die M5-spezifische Wochen-ID ('wm_yr_wk') übersetzen (Brücke zur Preistabelle):
# - Start (23.07.2013): Exakt 2 Jahre Trainingshistorie vor Beginn des 1. Testzeitraums (23.07.2015)
# - Ende (28.02.2016): Ende des 2. Testzeitraums; stellt durchgehende Listung über alle Testphasen sicher
stichtag_start_woche = kalender_eval[kalender_eval["date"] == "2013-07-23"].iloc[0]["wm_yr_wk"]
stichtag_ende_woche = kalender_eval[kalender_eval["date"] == "2016-02-28"].iloc[0]["wm_yr_wk"]

# 2.4 Alle relevanten Kalenderwochen im gesamten Untersuchungsfenster (Training + Testzeiträume) bestimmen.
# Hinweis zu .unique(): Da 'kalender_eval' auf Tagesebene vorliegt, taucht jede Wochen-ID ('wm_yr_wk')
# dort 7-mal auf (einmal pro Wochentag). Mit .unique() werden diese Duplikate entfernt, sodass jede
# Kalenderwoche nur einmal gezählt wird (136 Wochen statt 952 Tage) – passend zur Wochenstruktur von 'sell_prices.csv'.
benoetigte_wochen = kalender_eval[
    (kalender_eval["wm_yr_wk"] >= stichtag_start_woche) & (kalender_eval["wm_yr_wk"] <= stichtag_ende_woche)
]["wm_yr_wk"].unique()
anzahl_benoetigte_wochen = len(benoetigte_wochen)  # Soll-Anzahl an Wochen für eine lückenlose Listung
print(f"Untersuchungsfenster (2.4): {anzahl_benoetigte_wochen} Wochen (von {benoetigte_wochen[0]} bis {benoetigte_wochen[-1]})")

# 2.5 Trainingszeitraum für die Nachfrageklassifikation (SBC) abgrenzen:
# - Exakt 2 Jahre vor Testzeitraum 1 (23.07.2013 bis 22.07.2015)
# - Ausschluss des 25. Dezembers (1. Weihnachtsfeiertag), da Walmart-Filialen geschlossen sind
#   und strukturelle Nullverkäufe das Average Demand Interval (ADI) verzerren würden
trainings_kalender = kalender_eval[
    (kalender_eval["date"] >= "2013-07-23")
    & (kalender_eval["date"] <= "2015-07-22")
    & (~kalender_eval["date"].str.endswith("-12-25"))
]
trainings_tages_spalten = trainings_kalender["d"].tolist()

# ==============================================================================
# 3. NACHFRAGEKLASSIFIKATION NACH SYNTETOS, BOYLAN & CROSTON (SBC)
# ==============================================================================
def berechne_sbc(zeile: pd.Series) -> pd.Series:
    """
    Klassifiziert eine Zeitreihe anhand ihrer Nachfrage-Intermittenz (ADI) und
    Nachfrage-Variabilität (CV²) in eine der vier SBC-Kategorien.
    """
    # 3.1 Verkaufszahlen im Trainingszeitraum extrahieren und auf positive Nachfragetage (> 0) filtern
    nachfrage = zeile[trainings_tages_spalten].values.astype(float)
    positive_nachfrage = nachfrage[nachfrage > 0]

    anzahl_verkaufstage = len(positive_nachfrage)  # Anzahl der Perioden mit positiver Nachfrage (p)
    gesamt_handelstage = len(nachfrage)            # Gesamtanzahl der betrachteten Handelstage ohne 25.12. (N)

    # 3.2 Sonderfall prüfen: Artikel ohne jeglichen Verkauf im 2-jährigen Trainingsfenster
    if anzahl_verkaufstage == 0:
        return pd.Series([np.nan, np.nan, "No Demand"])

    # 3.3 Average Demand Interval (ADI) berechnen: Durchschnittlicher Abstand zwischen zwei Verkäufen
    adi = gesamt_handelstage / anzahl_verkaufstage

    # 3.4 Squared Coefficient of Variation (CV²) berechnen: Quadrierter Variationskoeffizient der Absatzmengen
    mittelwert_nachfrage = np.mean(positive_nachfrage)
    # Stichprobenstandardabweichung (0 bei nur 1 Verkaufstag)
    standardabweichung_nachfrage = np.std(positive_nachfrage, ddof=1) if anzahl_verkaufstage > 1 else 0.0
    cv2 = (standardabweichung_nachfrage / mittelwert_nachfrage) ** 2

    # 3.5 Zuordnung in die 4 SBC-Quadranten gemäß Literatur-Schwellenwerten (ADI = 1.32, CV² = 0.49)
    if adi < 1.32 and cv2 < 0.49:
        sbc_klasse = "Smooth"        # Regelmäßige Nachfrage, geringe Mengenschwankung
    elif adi >= 1.32 and cv2 < 0.49:
        sbc_klasse = "Intermittent"  # Sporadische Nachfrage, geringe Mengenschwankung
    elif adi < 1.32 and cv2 >= 0.49:
        sbc_klasse = "Erratic"       # Regelmäßige Nachfrage, starke Mengenschwankung
    else:
        sbc_klasse = "Lumpy"         # Sporadische Nachfrage, starke Mengenschwankung

    return pd.Series([adi, cv2, sbc_klasse])

# ==============================================================================
# 4. FILIALWEISE STICHPROBENPRÜFUNG & KREUZTABELLIERUNG
# ==============================================================================
# 4.1 Alle 10 Walmart-Filialen alphabetisch sortieren und Ergebnisliste initialisieren
alle_filialen = sorted(verkaeufe["store_id"].unique())
zusammenfassung_liste = []

for filiale in alle_filialen:
    # 4.2 Verkaufs- und Preisdaten auf die aktuell betrachtete Filiale einschränken,
    # da Markteinführungen und Sortimentslistungen im M5-Datensatz filialspezifisch variieren
    verkaeufe_filiale = verkaeufe[verkaeufe["store_id"] == filiale].copy()
    preise_filiale = preise[preise["store_id"] == filiale].copy()

    # 4.3 Woche der Markteinführung (kleinste Wochen-ID) pro Artikel in dieser Filiale bestimmen:
    # Hintergrund: In der Verkaufstabelle ('sales_train_evaluation.csv') stehen für alle 3.049 Artikel
    # durchgehend Zahlen – eine '0' zeigt dort aber nicht an, ob ein Artikel im Regal lag und nur nicht
    # gekauft wurde (echte Nullnachfrage) oder gar nicht im Sortiment geführt wurde (unechte Null).
    # In 'sell_prices.csv' existiert hingegen erst ab dem Zeitpunkt ein Eintrag, ab dem der Artikel
    # in der jeweiligen Filiale tatsächlich im Sortiment geführt und verkauft werden kann.
    # Daher entspricht der kleinste Wochenwert (.agg(erste_woche="min")) exakt der Markteinführung.
    artikel_listung = preise_filiale.groupby("item_id")["wm_yr_wk"].agg(erste_woche="min").reset_index()

    # 4.4 Anzahl der aktiv gelisteten Wochen innerhalb des Untersuchungsfensters (136 Wochen) zählen:
    # Da 'sell_prices.csv' nur in den Wochen einen Preiseintrag enthält, in denen das Produkt aktiv
    # im Sortiment geführt wurde, lässt sich über die Anzahl eindeutiger Wochen (.nunique()) prüfen,
    # ob der Artikel über das gesamte Fenster hinweg ohne Unterbrechung verkäuflich war.
    wochen_im_fenster = (
        preise_filiale[preise_filiale["wm_yr_wk"].isin(benoetigte_wochen)]
        .groupby("item_id")["wm_yr_wk"]
        .nunique()
        .reset_index(name="aktive_wochen")
    )

    # 4.5 Nur Artikel behalten, die ohne Unterbrechung im Sortiment geführt wurden:
    # 1. Spätestens zu Beginn des Trainingszeitraums (stichtag_start_woche) eingeführt
    # 2. Lückenlos über alle 136 Wochen gelistet (keine vorzeitige Auslistung / Sortimentsbereinigung
    #    vor Ende von Testzeitraum 2 und keine saisonalen Listungspausen zwischendurch)
    gueltige_artikel = artikel_listung.merge(wochen_im_fenster, on="item_id")
    gueltige_artikel = gueltige_artikel[
        (gueltige_artikel["erste_woche"] <= stichtag_start_woche)
        & (gueltige_artikel["aktive_wochen"] == anzahl_benoetigte_wochen)
    ]["item_id"]

    # 4.6 SBC-Klassifikation auf die gültigen Artikel anwenden & 'No Demand'-Artikel ausschließen
    verkaeufe_gefiltert = verkaeufe_filiale[verkaeufe_filiale["item_id"].isin(gueltige_artikel)].copy()
    verkaeufe_gefiltert[["ADI", "CV2", "SBC_Klasse"]] = verkaeufe_gefiltert.apply(berechne_sbc, axis=1)
    verkaeufe_bereinigt = verkaeufe_gefiltert[verkaeufe_gefiltert["SBC_Klasse"] != "No Demand"]

    # 4.7 Kreuztabelle (Warengruppe x SBC-Klasse) erstellen und Spalten logisch sortieren
    kreuztabelle = pd.crosstab(verkaeufe_bereinigt["cat_id"], verkaeufe_bereinigt["SBC_Klasse"])
    spalten_reihenfolge = [klasse for klasse in ["Smooth", "Erratic", "Intermittent", "Lumpy"] if klasse in kreuztabelle.columns]
    kreuztabelle = kreuztabelle.reindex(columns=spalten_reihenfolge, fill_value=0)

    # 4.8 Kleinste Zellenbesetzung ermitteln (für geschichtete Stichprobenziehung) & Filialergebnis speichern
    min_zelle = int(kreuztabelle.min().min())
    print(f"\n--- {filiale} (Gültig: {len(verkaeufe_bereinigt)} | Kleinste Zelle: {min_zelle}) ---")
    print(kreuztabelle)

    zusammenfassung_liste.append({
        "Filiale": filiale,
        "Gültige_Artikel": len(verkaeufe_bereinigt),
        "Min_pro_Zelle": min_zelle
    })

# 4.9 Abschließende Gesamtübersicht über alle 10 Filialen ausgeben
print("\n================ ZUSAMMENFASSUNG KLEINSTE ZELLE JE FILIALE ================")
print(pd.DataFrame(zusammenfassung_liste).to_string(index=False))
