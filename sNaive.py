import os
import numpy as np
import pandas as pd

# ==============================================================================
# 1. DATENIMPORT & VORBEREITUNG (STICHPROBE 1, FILIALE CA_3)
# ==============================================================================
# 1.1 Lokalen Projektpfad definieren und Zielordner anlegen (falls nicht vorhanden)
projekt_pfad = r"C:\Users\julian\Desktop\Masterseminar"
os.makedirs(projekt_pfad, exist_ok=True)

# 1.2 Kerntabellen des M5-Datensatzes direkt aus dem Projektordner einlesen
kalender = pd.read_csv(os.path.join(projekt_pfad, "calendar.csv"))
verkaeufe = pd.read_csv(os.path.join(projekt_pfad, "sales_train_evaluation.csv"))
preise = pd.read_csv(os.path.join(projekt_pfad, "sell_prices.csv"))

# 1.3 Geschichtete Stichprobe (120 Artikel in CA_3) einlesen (deutsches CSV-Format mit Semikolon & Komma)
stichprobe_pfad = os.path.join(projekt_pfad, "CA3_Stichprobe_1_120_Artikel.csv")
stichprobe_1 = pd.read_csv(stichprobe_pfad, sep=";", decimal=",")

# 1.4 Stichproben-Metadaten mit den täglichen Verkaufszeitreihen verknüpfen
stichprobe_daten = stichprobe_1.merge(
    verkaeufe, on=["id", "item_id", "dept_id", "cat_id", "store_id"], how="left"
)

# 1.5 Kalendertabelle auf die 1.941 historischen Evaluationstage (d_1 bis d_1941) begrenzen
alle_tages_spalten = [spalte for spalte in verkaeufe.columns if spalte.startswith("d_")]
kalender_eval = kalender[kalender["d"].isin(alle_tages_spalten)].copy()
kalender_eval["datum_dt"] = pd.to_datetime(kalender_eval["date"])
kalender_eval = kalender_eval.sort_values("datum_dt").reset_index(drop=True)

# 1.6 Preistabelle vorab auf Filiale CA_3 und die 120 Stichproben-Artikel filtern
# (spart Rechenzeit, da nicht bei jedem Durchlauf alle 6,8 Mio. Zeilen durchsucht werden müssen)
preise_ca3 = preise[
    (preise["store_id"] == "CA_3")
    & (preise["item_id"].isin(stichprobe_daten["item_id"]))
].copy()

# ==============================================================================
# 2. TESTZEITRÄUME & SZENARIEN DER VERFÜGBAREN VERKAUFSHISTORIE DEFINIEREN
# ==============================================================================
# 2.1 Die beiden 28-tägigen Prognosefenster (Out-of-Sample) gemäß Kapitel 4.4 festlegen
test_zeitraeume = [
    ("Zeitraum 1", "2015-07-23", "2015-08-19"),
    ("Zeitraum 2", "2016-02-01", "2016-02-28"),
]

# 2.2 Zwei Szenarien zur Einordnung in den Gesamtvergleich (2Jahre vs. 28Tage):
# Hinweis: Die Seasonal-Naive-Prognose selbst nutzt stets nur die letzten 7 Tage (t-7).
# Der Skalierungs-Nenner (RMSSE/MASE) wird in beiden Durchläufen einheitlich auf Basis der
# 2-Jahres-Historie berechnet (analog zu SARIMA/SARIMAX und LightGBM), damit alle Modelle
# auf derselben Maßstabsebene vergleichbar sind.
historien_szenarien = [
    ("2Jahre", pd.DateOffset(years=2)),
    ("28Tage", pd.Timedelta(days=28)),
]

# ==============================================================================
# 3. SEASONAL-NAIVE-PROGNOSE & EVALUATION FÜR BEIDE SZENARIEN
# ==============================================================================
for historie_name, historie_versatz in historien_szenarien:
    ergebnisse_gesamt = []
    prognosen_gesamt = []

    for zeitraum_name, start_str, ende_str in test_zeitraeume:
        start_dt = pd.Timestamp(start_str)
        ende_dt = pd.Timestamp(ende_str)

        # 3.1 Die 28 zu prognostizierenden Testtage abgrenzen
        test_kalender = kalender_eval[
            (kalender_eval["datum_dt"] >= start_dt) & (kalender_eval["datum_dt"] <= ende_dt)
        ].copy()
        test_tage = test_kalender["d"].tolist()

        # 3.2 Basiswoche (die letzten 7 Tage unmittelbar vor dem Testzeitraum) bestimmen:
        # Seasonal Naive (s=7) schreibt genau diese letzte bekannte Woche unverändert fort
        basis_start_dt = start_dt - pd.Timedelta(days=7)
        basis_ende_dt = start_dt - pd.Timedelta(days=1)
        basis_tage = kalender_eval[
            (kalender_eval["datum_dt"] >= basis_start_dt) & (kalender_eval["datum_dt"] <= basis_ende_dt)
        ]["d"].tolist()

        # 3.3 Skalierungs-Nenner für RMSSE und MASE einheitlich auf Basis der 2 Jahre abgrenzen:
        # Auch im Szenario "28Tage" wird hier bewusst die volle 2-Jahres-Historie (ohne den 25.12.)
        # herangezogen (analog zu SARIMA/SARIMAX, LightGBM und N-Beats), damit alle Modelle auf derselben
        # Skala vergleichbar bleiben und bei 28 Nullverkäufen keine Division durch 0 entsteht.
        skalierung_start_2j = start_dt - pd.DateOffset(years=2)
        historie_tage = kalender_eval[
            (kalender_eval["datum_dt"] >= skalierung_start_2j)
            & (kalender_eval["datum_dt"] < start_dt)
            & (~kalender_eval["date"].str.endswith("-12-25"))
        ]["d"].tolist()

        assert len(test_tage) == 28, f"Testzeitraum hat {len(test_tage)} statt 28 Tage!"
        assert len(basis_tage) == 7, "Basiswoche hat nicht 7 Tage!"

        # 3.4 Ist-Werte und Basiswoche als 2D-Matrizen extrahieren (120 Artikel x Tage)
        y_wahr = stichprobe_daten[test_tage].values.astype(float)        # Form: (120, 28)
        letzte_woche = stichprobe_daten[basis_tage].values.astype(float) # Form: (120, 7)

        # 3.5 Seasonal-Naive-Prognose erzeugen:
        # Die 7 Tageswerte der Basiswoche werden mit np.tile(..., (1, 4)) 4-mal hintereinander
        # wiederholt, um alle 28 Tage (4 Wochen) des Testzeitraums abzudecken -> Form: (120, 28)
        y_prognose = np.tile(letzte_woche, (1, 4))
        fehler_matrix = y_wahr - y_prognose

        # 3.6 Tagesgenaue Verkaufspreise für die 28 Testtage als Matrix (120 Artikel x 28 Tage) aufbauen:
        # Über die Wochen-ID ('wm_yr_wk') werden die Wochenpreise an die 28 Testtage gespielt und
        # per .pivot() in dieselbe Artikel-x-Tage-Struktur wie 'y_wahr' und 'y_prognose' gebracht.
        test_wochen = test_kalender[["d", "wm_yr_wk"]].copy()
        preis_raster = (
            stichprobe_daten[["item_id"]]
            .merge(preise_ca3[["item_id", "wm_yr_wk", "sell_price"]], on="item_id", how="left")
        )
        preis_test_df = (
            test_wochen.merge(preis_raster, on="wm_yr_wk", how="left")
            .pivot(index="item_id", columns="d", values="sell_price")
            .reindex(index=stichprobe_daten["item_id"], columns=test_tage)
        )
        verkaufspreise_matrix = preis_test_df.values.astype(float)

        # 3.7 Artikelweise Berechnung der Fehlermaße (RMSSE, MASE, MASE_s7) & Speichern der Einzelprognosen
        # Hinweis: 'aktive_historie' umfasst in beiden Szenarien ("2Jahre" und "28Tage") stets
        # die vollen 2 Jahre (728 Handelstage ohne 25.12.) als einheitliche Vergleichsbasis für die Fehlerberechnung.
        historie_matrix = stichprobe_daten[historie_tage].values.astype(float)
        rmsse_liste = []
        mase_liste = []
        mase_s7_liste = []

        for i in range(len(stichprobe_daten)):
            aktive_historie = historie_matrix[i]

            # 1. RMSSE (Root Mean Squared Scaled Error – offizielles M5-Evaluationsmaß):
            #    Teilt den mittleren quadrierten Prognosefehler durch den durchschnittlichen
            #    quadrierten Einschritt-Fehler (y_t - y_{t-1}) der 2-jährigen Vergleichsbasis.
            nenner_rmsse = np.mean(np.diff(aktive_historie) ** 2)
            rmsse_wert = (
                np.sqrt(np.mean(fehler_matrix[i] ** 2) / nenner_rmsse) if nenner_rmsse > 0 else np.nan
            )

            # 2. MASE (Mean Absolute Scaled Error, nicht-saisonal m = 1):
            #    Teilt den mittleren absoluten Prognosefehler durch die durchschnittliche
            #    absolute Tagesveränderung (|y_t - y_{t-1}|) der 2-jährigen Vergleichsbasis.
            nenner_mase = np.mean(np.abs(np.diff(aktive_historie)))
            mase_wert = (
                np.mean(np.abs(fehler_matrix[i])) / nenner_mase if nenner_mase > 0 else np.nan
            )

            # 3. Saisonales MASE (m = 7, Wochenrhythmus):
            #    Teilt den mittleren absoluten Prognosefehler durch die durchschnittliche
            #    absolute Vorwochen-Veränderung (|y_t - y_{t-7}|) der 2-jährigen Vergleichsbasis.
            nenner_mase_s7 = np.mean(np.abs(aktive_historie[7:] - aktive_historie[:-7]))
            mase_s7_wert = (
                np.mean(np.abs(fehler_matrix[i])) / nenner_mase_s7 if nenner_mase_s7 > 0 else np.nan
            )

            rmsse_liste.append(rmsse_wert)
            mase_liste.append(mase_wert)
            mase_s7_liste.append(mase_s7_wert)

            # 3.8 Tagesgenaue Prognosen, Ist-Werte und Verkaufspreise für nachgelagerte Analysen ablegen
            prognose_zeile = {
                "id": stichprobe_daten.loc[i, "id"],
                "item_id": stichprobe_daten.loc[i, "item_id"],
                "cat_id": stichprobe_daten.loc[i, "cat_id"],
                "dept_id": stichprobe_daten.loc[i, "dept_id"],
                "demand_class": stichprobe_daten.loc[i, "demand_class"],
                "Modell": "Seasonal Naive (t-7)",
                "Verfuegbare_Historie": historie_name,
                "Zeitraum": zeitraum_name,
            }
            for schritt in range(28):
                prognose_zeile[f"pred_d{schritt + 1}"] = y_prognose[i, schritt]
                prognose_zeile[f"true_d{schritt + 1}"] = y_wahr[i, schritt]
                prognose_zeile[f"price_d{schritt + 1}"] = verkaufspreise_matrix[i, schritt]
            prognosen_gesamt.append(prognose_zeile)

        # 3.9 Kennzahlen des aktuellen Testzeitraums zusammenführen
        zeitraum_ergebnis_df = stichprobe_daten[["id", "item_id", "cat_id", "dept_id", "demand_class"]].copy()
        zeitraum_ergebnis_df["Modell"] = "Seasonal Naive (t-7)"
        zeitraum_ergebnis_df["Verfuegbare_Historie"] = historie_name
        zeitraum_ergebnis_df["Zeitraum"] = zeitraum_name
        zeitraum_ergebnis_df["RMSSE"] = rmsse_liste
        zeitraum_ergebnis_df["MASE"] = mase_liste
        zeitraum_ergebnis_df["MASE_s7"] = mase_s7_liste
        ergebnisse_gesamt.append(zeitraum_ergebnis_df)

    # 3.10 Ergebnisse beider Testzeiträume für das aktuelle Szenario kombinieren
    ergebnisse_df = pd.concat(ergebnisse_gesamt, ignore_index=True)
    prognosen_df = pd.DataFrame(prognosen_gesamt)

    # 3.11 Aggregierte Kennzahlen (Gesamt & nach Nachfrageklasse) in der Konsole ausgeben
    print(f"\n===============================================================================")
    print(f"ERGEBNIS SEASONAL NAIVE | VERFÜGBARE VERKAUFSHISTORIE: {historie_name} (n = 120)")
    print(f"===============================================================================")
    print(
        ergebnisse_df.groupby("Zeitraum")[["RMSSE", "MASE", "MASE_s7"]]
        .agg(["mean", "median"])
        .round(3)
    )

    print(f"\n--- Nach Nachfrageklasse (Verfügbare Historie: {historie_name}, Mittelwert) ---")
    print(
        ergebnisse_df.groupby(["Zeitraum", "demand_class"])[["RMSSE", "MASE", "MASE_s7"]]
        .mean()
        .round(3)
    )

    # 3.12 Ergebnis- und Prognosetabellen im deutschen CSV-Format (Semikolon & Komma) exportieren
    ausgabe_ergebnisse_csv = os.path.join(
        projekt_pfad, f"Ergebnisse_Seasonal_Naive_{historie_name}_Stichprobe1.csv"
    )
    ausgabe_prognosen_csv = os.path.join(
        projekt_pfad, f"Prognosen_28Tage_Seasonal_Naive_{historie_name}_Stichprobe1.csv"
    )

    ergebnisse_df.to_csv(ausgabe_ergebnisse_csv, index=False, sep=";", decimal=",")
    prognosen_df.to_csv(ausgabe_prognosen_csv, index=False, sep=";", decimal=",")

    print(f"\nGespeichert ({historie_name}):")
    print(f"  -> {ausgabe_ergebnisse_csv}")
    print(f"  -> {ausgabe_prognosen_csv}")
