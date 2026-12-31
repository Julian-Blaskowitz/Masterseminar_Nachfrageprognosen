import os
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Konvergenz-Warnungen von statsmodels unterdrücken, um die Konsolenausgabe lesbar zu halten
warnings.filterwarnings("ignore")

# ==============================================================================
# 1. DATENIMPORT & FEATURE-AUFBEREITUNG (STICHPROBE 1, FILIALE CA_3)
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

# 1.6 Exogene Kalender-Features für SARIMAX aufbereiten.
# Hinweis zu .astype(float): Die Optimierer in 'statsmodels' (Kalman-Filter) erwarten eine einheitliche
# Gleitkomma-Matrix (float64) und können bei booleschen oder gemischten Integer-Typen Typfehler werfen.
# - ist_ereignis: Binärer Indikator (1.0), falls an diesem Tag ein Feiertag/Event stattfindet
# - ist_weihnachten: Binärer Indikator (1.0) für den 25.12. (Filialschließung bei Walmart)
# - snap_CA: Binärer Indikator (1.0) für kalifornische SNAP-Auszahlungstage (01.–10. des Monats)
# - wday, tag, monat: Kalendarische Saisonalitäts-Merkmale
kalender_eval["ist_ereignis"] = kalender_eval["event_name_1"].notna().astype(float)
kalender_eval["ist_weihnachten"] = kalender_eval["date"].str.endswith("-12-25").astype(float)
kalender_eval["snap_CA"] = kalender_eval["snap_CA"].astype(float)
kalender_eval["wday"] = kalender_eval["wday"].astype(float)
kalender_eval["tag"] = kalender_eval["datum_dt"].dt.day.astype(float)
kalender_eval["monat"] = kalender_eval["datum_dt"].dt.month.astype(float)

# 1.7 Preistabelle vorab auf Filiale CA_3 und die 120 Stichproben-Artikel filtern:
# Da 'sell_prices.csv' rund 6,8 Millionen Zeilen umfasst, reduziert diese einmalige Vorfilterung
# die Datenmenge drastisch, sodass in der Artikelschleife (Schritt 3.2, 240 Durchläufe insgesamt)
# nicht bei jedem Artikel erneut die gesamte Gesamttabelle durchsucht werden muss.
preise_ca3 = preise[
    (preise["store_id"] == "CA_3")
    & (preise["item_id"].isin(stichprobe_daten["item_id"]))
].copy()

# ==============================================================================
# 2. TESTZEITRÄUME & SZENARIEN DEFINIEREN
# ==============================================================================
# 2.1 Die beiden 28-tägigen Prognosefenster (Out-of-Sample) gemäß Kapitel 4.4 festlegen
test_zeitraeume = [
    ("Zeitraum 1", "2015-07-23", "2015-08-19"),
    ("Zeitraum 2", "2016-02-01", "2016-02-28"),
]

# 2.2 Zwei Modellierungs-Szenarien zum Vergleich unterschiedlicher Trainingshistorien:
# Aufbau je Tupel: (Name, Historienlänge, order, seasonal_order, Stabilitätszwang)
# - Szenario "2Jahre":
#     * order=(1, 1, 1): Modelliert nicht die absoluten Stückzahlen, sondern die tägliche Veränderung
#       zum Vortag (y_t - y_{t-1}), um langfristige Niveauverschiebungen und Trends über die 2 Jahre
#       zu entfernen, und nutzt dabei den Vortagswert sowie die Übungsabweichung im Training.
#     * seasonal_order=(1, 1, 1, 7): Bildet die Veränderung zum gleichen Wochentag der Vorwoche
#       (y_t - y_{t-7}) ab, da bei 730 Tagen über 100 Wochenzyklen für stabile Wochentagsmuster vorliegen.
# - Szenario "28Tage":
#     * order=(1, 0, 1): Rechnet direkt auf den tatsächlichen Verkaufszahlen (0 = keine Differenzbildung),
#       da innerhalb von 28 Tagen kaum langfristige Trends entstehen und kein Startwert verloren geht.
#     * seasonal_order=(0, 0, 0, 0): Verzichtet auf den Vorwochen-Vergleich (y_t - y_{t-7}), da dieser
#       sofort die ersten 7 Tage der ohnehin kurzen 28-Tage-Historie aufbrauchen und zu instabilen
#       Prognosen führen würde.
szenarien = [
    ("2Jahre", pd.DateOffset(years=2), (1, 1, 1), (1, 1, 1, 7), False),
    ("28Tage", pd.Timedelta(days=28), (1, 0, 1), (0, 0, 0, 0), True),
]

# 2.3 Liste der 8 exogenen Einflussvariablen für das SARIMAX-Modell
exogene_spalten = [
    "sell_price",
    "preis_rel_mittel",
    "snap_CA",
    "ist_ereignis",
    "ist_weihnachten",
    "wday",
    "tag",
    "monat",
]

anzahl_artikel = len(stichprobe_daten)

# ==============================================================================
# 3. SARIMA & SARIMAX SCHÄTZUNG + 28-TAGE-PROGNOSEN SPEICHERN
# ==============================================================================
for szenario_name, historie_versatz, modell_ordnung, saison_ordnung, erzwinge_stabilitaet in szenarien:
    ergebnisse_gesamt = []
    prognosen_gesamt = []

    print(f"\nStarte SARIMA & SARIMAX | Szenario: {szenario_name} (n = {anzahl_artikel})...")

    for i in range(anzahl_artikel):
        zeile = stichprobe_daten.iloc[i]
        artikel_id = zeile["item_id"]

        # 3.1 Komplette Tages-Zeitreihe (1.941 Tage) für den aktuellen Artikel aufbauen
        artikel_zeitreihe = kalender_eval[
            [
                "d",
                "datum_dt",
                "wm_yr_wk",
                "snap_CA",
                "ist_ereignis",
                "ist_weihnachten",
                "wday",
                "tag",
                "monat",
            ]
        ].copy()
        artikel_zeitreihe["y"] = zeile[alle_tages_spalten].values.astype(float)

        # 3.2 Wöchentliche Verkaufspreise über 'wm_yr_wk' an die 1.941-Tage-Gesamtreihe anspielen:
        # Da 'artikel_zeitreihe' hier noch alle Tage ab 2011 umfasst (Zuschnitt auf das Trainings-
        # fenster erfolgt erst in Schritt 3.3), bewahrt 'how="left"' die vollständige Tagesstruktur
        # auch für Artikel, die vor dem Stichtag 23.07.2013 noch nicht gelistet waren (.ffill().bfill()
        # füllt die frühen Randzeilen ohne NaN-Werte auf).
        artikel_preise = preise_ca3[preise_ca3["item_id"] == artikel_id][
            ["wm_yr_wk", "sell_price"]
        ]
        artikel_zeitreihe = artikel_zeitreihe.merge(artikel_preise, on="wm_yr_wk", how="left")
        artikel_zeitreihe["sell_price"] = artikel_zeitreihe["sell_price"].ffill().bfill()

        for zeitraum_name, start_str, ende_str in test_zeitraeume:
            start_dt = pd.Timestamp(start_str)
            ende_dt = pd.Timestamp(ende_str)
            historie_start_dt = start_dt - historie_versatz

            # 3.3 Strikter Informations-Cut (Vermeidung von Data Leakage):
            # Training endet exakt einen Tag vor Beginn des Testzeitraums (< start_dt)
            trainings_df = artikel_zeitreihe[
                (artikel_zeitreihe["datum_dt"] >= historie_start_dt)
                & (artikel_zeitreihe["datum_dt"] < start_dt)
            ].copy()
            test_df = artikel_zeitreihe[
                (artikel_zeitreihe["datum_dt"] >= start_dt)
                & (artikel_zeitreihe["datum_dt"] <= ende_dt)
            ].copy()

            assert len(test_df) == 28, f"Testzeitraum hat {len(test_df)} statt 28 Tage!"

            # 3.4 Relativen Preis (Aktions-/Rabattindikator) berechnen:
            # Normierung erfolgt ausschließlich über den Durchschnittspreis der Trainingshistorie,
            # damit keine Zukunftsinformationen aus dem Testfenster in das Training einfließen.
            mittelwert_hist_preis = trainings_df["sell_price"].mean()
            trainings_df["preis_rel_mittel"] = trainings_df["sell_price"] / mittelwert_hist_preis
            test_df["preis_rel_mittel"] = test_df["sell_price"] / mittelwert_hist_preis

            y_train = trainings_df["y"].values
            X_train = trainings_df[exogene_spalten].values
            y_wahr = test_df["y"].values
            X_test = test_df[exogene_spalten].values
            verkaufspreise_test = test_df["sell_price"].values

            # 3.5 Modellschätzung (SARIMA & SARIMAX) mit den szenariospezifischen Parametern:
            # - order=(p,d,q): Nicht-saisonaler Teil -> p=1 (Autoregression Vortag),
            #   d=1 (1. Differenz zur Trendbereinigung; d=0 = keine Differenzierung),
            #   q=1 (Fehlerkorrektur anhand der Übungsabweichung vom Vortag im Training).
            # - seasonal_order=(P,D,Q,s): Saisonaler Wochenzyklus (s=7 Tage) bei 2 Jahren;
            #   s=0 deaktiviert die Saisonkomponente bei 28 Tagen (zu wenige Datenpunkte).
            # - enforce_stationarity / enforce_invertibility: Bei 2 Jahren False (vermeidet
            #   Schätzabbrüche bei intermittierenden Reihen); bei 28 Tagen True (verhindert
            #   explodierende Prognosen bei kurzer Historie).
            # - .fit(disp=False, maxiter=60): Unterdrückt Konsolen-Logs und begrenzt Iterationen.
            modell_sarima = SARIMAX(
                y_train,
                order=modell_ordnung,
                seasonal_order=saison_ordnung,
                enforce_stationarity=erzwinge_stabilitaet,
                enforce_invertibility=erzwinge_stabilitaet,
            ).fit(disp=False, maxiter=60)
            prognose_sarima = np.clip(modell_sarima.forecast(steps=28), 0, None)

            modell_sarimax = SARIMAX(
                y_train,
                exog=X_train,
                order=modell_ordnung,
                seasonal_order=saison_ordnung,
                enforce_stationarity=erzwinge_stabilitaet,
                enforce_invertibility=erzwinge_stabilitaet,
            ).fit(disp=False, maxiter=60)
            prognose_sarimax = np.clip(modell_sarimax.forecast(steps=28, exog=X_test), 0, None)

            # 3.6 Skalierungs-Nenner für RMSSE und MASE einheitlich auf Basis der 2 Jahre berechnen:
            # Auch im Szenario "28Tage" wird hier bewusst die volle 2-Jahres-Historie (ohne den 25.12.)
            # herangezogen (analog zu LightGBM). Dadurch bleiben die Kennzahlen über alle Szenarien
            # ("2Jahre", "28Tage", "0Tage") und alle Modelle hinweg auf derselben Skala vergleichbar,
            # und Artikel mit 28 Nullverkäufen im Kurzzeitfenster erzeugen keine Division durch 0.
            skalierung_start_2j = start_dt - pd.DateOffset(years=2)
            gueltige_skalierungs_reihe = artikel_zeitreihe.loc[
                (artikel_zeitreihe["datum_dt"] >= skalierung_start_2j)
                & (artikel_zeitreihe["datum_dt"] < start_dt)
                & (artikel_zeitreihe["ist_weihnachten"] == 0),
                "y",
            ].values
            nenner_rmsse = np.mean(np.diff(gueltige_skalierungs_reihe) ** 2)
            nenner_mase = np.mean(np.abs(np.diff(gueltige_skalierungs_reihe)))


            # 3.7 Fehlermaße (RMSSE & MASE) und 28-Tage-Einzelprognosen je Modell speichern
            for modell_name, y_prognose in [("SARIMA", prognose_sarima), ("SARIMAX", prognose_sarimax)]:
                fehler = y_wahr - y_prognose

                # Root Mean Squared Scaled Error (offizielles M5-Evaluationsmaß)
                rmsse_wert = (
                    np.sqrt(np.mean(fehler ** 2) / nenner_rmsse) if nenner_rmsse > 0 else np.nan
                )
                # Mean Absolute Scaled Error
                mase_wert = (
                    np.mean(np.abs(fehler)) / nenner_mase if nenner_mase > 0 else np.nan
                )

                ergebnisse_gesamt.append(
                    {
                        "id": zeile["id"],
                        "item_id": artikel_id,
                        "cat_id": zeile["cat_id"],
                        "dept_id": zeile["dept_id"],
                        "demand_class": zeile["demand_class"],
                        "Modell": modell_name,
                        "Verfuegbare_Historie": szenario_name,
                        "Zeitraum": zeitraum_name,
                        "RMSSE": rmsse_wert,
                        "MASE": mase_wert,
                    }
                )

                # Tagesgenaue Prognosen, Ist-Werte und Verkaufspreise für nachgelagerte Analysen ablegen
                prognose_zeile = {
                    "id": zeile["id"],
                    "item_id": artikel_id,
                    "cat_id": zeile["cat_id"],
                    "dept_id": zeile["dept_id"],
                    "demand_class": zeile["demand_class"],
                    "Modell": modell_name,
                    "Verfuegbare_Historie": szenario_name,
                    "Zeitraum": zeitraum_name,
                }
                for schritt in range(28):
                    prognose_zeile[f"pred_d{schritt + 1}"] = y_prognose[schritt]
                    prognose_zeile[f"true_d{schritt + 1}"] = y_wahr[schritt]
                    prognose_zeile[f"price_d{schritt + 1}"] = verkaufspreise_test[schritt]
                prognosen_gesamt.append(prognose_zeile)

        # 3.8 Fortschrittsanzeige alle 30 Artikel ausgeben
        if (i + 1) % 30 == 0 or (i + 1) == anzahl_artikel:
            print(f"  [{szenario_name}] Fortschritt: {i + 1} / {anzahl_artikel} Artikel berechnet...")

    # 3.9 Ergebnisse des aktuellen Szenarios in DataFrames überführen
    ergebnisse_df = pd.DataFrame(ergebnisse_gesamt)
    prognosen_df = pd.DataFrame(prognosen_gesamt)

    # 3.10 Aggregierte Kennzahlen (Gesamt, nach Nachfrageklasse und nach Warengruppe) in der Konsole ausgeben
    print(f"\n===============================================================================")
    print(f"ERGEBNIS SARIMA & SARIMAX | SZENARIO: {szenario_name} (n = {anzahl_artikel})")
    print(f"===============================================================================")
    print(
        ergebnisse_df.groupby(["Modell", "Zeitraum"])[["RMSSE", "MASE"]]
        .agg(["count", "mean", "median"])
        .round(3)
    )

    print(f"\n--- Nach Nachfrageklasse ({szenario_name}, Mittelwert) ---")
    print(
        ergebnisse_df.groupby(["Modell", "Zeitraum", "demand_class"])[["RMSSE", "MASE"]]
        .mean()
        .round(3)
    )

    print(f"\n--- Nach Warengruppe ({szenario_name}, Mittelwert) ---")
    print(
        ergebnisse_df.groupby(["Modell", "Zeitraum", "cat_id"])[["RMSSE", "MASE"]]
        .mean()
        .round(3)
    )

    # 3.11 Ergebnis- und Prognosetabellen im deutschen CSV-Format (Semikolon & Komma) exportieren
    ausgabe_ergebnisse_csv = os.path.join(
        projekt_pfad, f"Ergebnisse_SARIMA_SARIMAX_{szenario_name}_Stichprobe1.csv"
    )
    ausgabe_prognosen_csv = os.path.join(
        projekt_pfad, f"Prognosen_28Tage_SARIMA_SARIMAX_{szenario_name}_Stichprobe1.csv"
    )

    ergebnisse_df.to_csv(ausgabe_ergebnisse_csv, index=False, sep=";", decimal=",")
    prognosen_df.to_csv(ausgabe_prognosen_csv, index=False, sep=";", decimal=",")

    print(f"\nGespeichert ({szenario_name}):")
    print(f"  -> {ausgabe_ergebnisse_csv}")
    print(f"  -> {ausgabe_prognosen_csv}")
