import os
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb

# Warnungen unterdrücken und Zufalls-Seed für reproduzierbare Ergebnisse setzen
warnings.filterwarnings("ignore")
np.random.seed(42)

# ==============================================================================
# 1. DATENIMPORT & KALENDER-VORBEREITUNG (STICHPROBE 1 & STICHPROBE 2)
# ==============================================================================
# 1.1 Zentralen Projektordner definieren (alle M5-Datensätze, Stichproben & Ergebnisse liegen hier)
projekt_pfad = r"C:\Users\julian\Desktop\Masterseminar"
os.makedirs(projekt_pfad, exist_ok=True)

# 1.2 Kerntabellen des M5-Datensatzes aus dem Projektordner einlesen
kalender = pd.read_csv(os.path.join(projekt_pfad, "calendar.csv"))
verkaeufe = pd.read_csv(os.path.join(projekt_pfad, "sales_train_evaluation.csv"))
preise = pd.read_csv(os.path.join(projekt_pfad, "sell_prices.csv"))

# 1.3 Beide geschichteten Stichproben einlesen (deutsches CSV-Format: Semikolon & Komma)
stichprobe_1 = pd.read_csv(
    os.path.join(projekt_pfad, "CA3_Stichprobe_1_120_Artikel.csv"), sep=";", decimal=","
)
stichprobe_2 = pd.read_csv(
    os.path.join(projekt_pfad, "CA3_Stichprobe_2_277_Artikel.csv"), sep=";", decimal=","
)

# 1.4 Stichproben-Metadaten mit den täglichen Verkaufszeitreihen verknüpfen
stichprobe_daten_1 = stichprobe_1.merge(
    verkaeufe, on=["id", "item_id", "dept_id", "cat_id", "store_id"], how="left"
)
stichprobe_daten_2 = stichprobe_2.merge(
    verkaeufe, on=["id", "item_id", "dept_id", "cat_id", "store_id"], how="left"
)

# 1.5 Kalendertabelle auf die 1.941 historischen Evaluationstage (d_1 bis d_1941) begrenzen
alle_tages_spalten = [spalte for spalte in verkaeufe.columns if spalte.startswith("d_")]
kalender_eval = kalender[kalender["d"].isin(alle_tages_spalten)].copy()
kalender_eval["datum_dt"] = pd.to_datetime(kalender_eval["date"])
kalender_eval = kalender_eval.sort_values("datum_dt").reset_index(drop=True)

# 1.6 Exogene Kalender-Merkmale für LightGBM+ aufbereiten
kalender_eval["ist_ereignis"] = kalender_eval["event_name_1"].notna().astype(float)
kalender_eval["ist_weihnachten"] = kalender_eval["date"].str.endswith("-12-25").astype(float)
kalender_eval["snap_CA"] = kalender_eval["snap_CA"].astype(float)
kalender_eval["wday"] = kalender_eval["wday"].astype(int)
kalender_eval["tag"] = kalender_eval["datum_dt"].dt.day.astype(int)
kalender_eval["monat"] = kalender_eval["datum_dt"].dt.month.astype(int)

# 1.7 Preistabelle vorab auf Filiale CA_3 und die benötigten Artikel beider Stichproben filtern
alle_benoetigten_artikel = set(stichprobe_daten_1["item_id"]).union(set(stichprobe_daten_2["item_id"]))
preise_ca3 = preise[
    (preise["store_id"] == "CA_3")
    & (preise["item_id"].isin(alle_benoetigten_artikel))
].copy()

# ==============================================================================
# 2. PANEL-DATENSÄTZE (LONG-FORMAT) FÜR STICHPROBE 1 & 2 AUFBAUEN
# ==============================================================================
# Warum die Umwandlung vom breiten Wide-Format (Spalten d_1 bis d_1941) ins Long-Format nötig ist:
# 1. Globales Cross-Learning über alle Artikel hinweg:
#    Anders als SARIMA (ein separates Einzelmodell je Artikel) trainiert LightGBM ein einziges
#    globales Entscheidungsbaum-Modell gleichzeitig über alle Artikel hinweg. Dafür wird eine
#    klassische ML-Tabelle (X und y) benötigt, in der alle Beobachtungen untereinanderstehen
#    (z. B. 120 Artikel × 1.941 Tage = 232.920 Zeilen bei Stichprobe 1).
# 2. Verknüpfung von tagesgenauen Zusatzinformationen (sell_price, snap_CA, ist_ereignis):
#    Im breiten Originalformat lassen sich Wochentage, Feiertage oder wöchentliche Preise nicht
#    sauber pro Tag zuordnen. Im Long-Format erhält jede Tageszeile eines Artikels exakt den an
#    diesem Tag gültigen Verkaufspreis, Wochentag und SNAP-Status.
# 3. Einheitliche Kategorien-Kodierung (setze_kategorische_datentypen):
#    Damit LightGBM Text-IDs (item_id, dept_id, cat_id) als kategoriale Merkmale verarbeiten kann
#    und Stichprobe 1 (120 Artikel) sowie Stichprobe 2 (277 Artikel) exakt dieselbe interne
#    Kategorien-Zuordnung besitzen, wird vorab ein gemeinsames Kategorien-Verzeichnis festgelegt.
kategoriale_spalten = ["item_id", "dept_id", "cat_id"]

alle_artikel_kategorien = sorted(list(alle_benoetigten_artikel))
alle_abteilungs_kategorien = sorted(
    list(set(stichprobe_daten_1["dept_id"]).union(set(stichprobe_daten_2["dept_id"])))
)
alle_warengruppen_kategorien = sorted(
    list(set(stichprobe_daten_1["cat_id"]).union(set(stichprobe_daten_2["cat_id"])))
)

def setze_kategorische_datentypen(df: pd.DataFrame) -> pd.DataFrame:
    """Weist den ID-Spalten ein einheitliches Kategorien-Verzeichnis über beide Stichproben zu."""
    df["item_id"] = pd.Categorical(df["item_id"], categories=alle_artikel_kategorien)
    df["dept_id"] = pd.Categorical(df["dept_id"], categories=alle_abteilungs_kategorien)
    df["cat_id"] = pd.Categorical(df["cat_id"], categories=alle_warengruppen_kategorien)
    return df

def erstelle_panel(stichprobe_daten: pd.DataFrame, stichprobe_label: str) -> pd.DataFrame:
    """Überführt das breite Verkaufsformat in ein langes Panel-Format (Artikel × Tag) inkl. Preisen."""
    anzahl_artikel = len(stichprobe_daten)
    print(f"Bereite Panel-Datensatz für {stichprobe_label} ({anzahl_artikel} Artikel) vor...")
    panel_liste = []
    for i in range(anzahl_artikel):
        zeile = stichprobe_daten.iloc[i]
        artikel_id = zeile["item_id"]

        artikel_zeitreihe = kalender_eval[
            ["d", "datum_dt", "wm_yr_wk", "snap_CA", "ist_ereignis", "ist_weihnachten", "wday", "tag", "monat"]
        ].copy()
        artikel_zeitreihe["id"] = zeile["id"]
        artikel_zeitreihe["item_id"] = artikel_id
        artikel_zeitreihe["cat_id"] = zeile["cat_id"]
        artikel_zeitreihe["dept_id"] = zeile["dept_id"]
        artikel_zeitreihe["demand_class"] = zeile["demand_class"]
        artikel_zeitreihe["y"] = zeile[alle_tages_spalten].values.astype(float)

        # Wöchentliche Preise anspielen ('how="left"' bewahrt alle 1.941 Tage vor dem Stichtag)
        artikel_preise = preise_ca3[preise_ca3["item_id"] == artikel_id][["wm_yr_wk", "sell_price"]]
        artikel_zeitreihe = artikel_zeitreihe.merge(artikel_preise, on="wm_yr_wk", how="left")
        artikel_zeitreihe["sell_price"] = artikel_zeitreihe["sell_price"].ffill().bfill()
        panel_liste.append(artikel_zeitreihe)

    panel_df = pd.concat(panel_liste, ignore_index=True)
    return setze_kategorische_datentypen(panel_df)

gesamt_panel_1 = erstelle_panel(stichprobe_daten_1, "Stichprobe 1")
gesamt_panel_2 = erstelle_panel(stichprobe_daten_2, "Stichprobe 2")

# ==============================================================================
# 3. FEATURE-ENGINEERING (MERKMALS-ERSTELLUNG OHNE DATA LEAKAGE)
# ==============================================================================
# 3.1 Strikte Feature-Funktion (für das 2-Jahres-Szenario und den Zielartikel im 28-Tage-Szenario):
# Warum starten alle Verzögerungen (Lags) und rollierenden Fenster erst bei 28 Tagen (shift(28))?
# -> Da alle 28 Tage des Testzeitraums auf einmal prognostiziert werden (Direct Forecasting),
#    darf auch der 28. Testtag nur auf echte Daten zugreifen, die mindestens 28 Tage zurückliegen.
# -> Die Lags (28, 35, 42, 49, 56) sind Vielfache von 7 und greifen exakt auf denselben Wochentag
#    4, 5, 6, 7 und 8 Wochen zuvor zurück.
def erstelle_features_strikt(df_teil: pd.DataFrame, historie_start_dt: pd.Timestamp, start_dt: pd.Timestamp) -> pd.DataFrame:
    """Berechnet Lags und rollierende Statistiken strikt auf Daten >= historie_start_dt."""
    df = df_teil[df_teil["datum_dt"] >= historie_start_dt].sort_values(["item_id", "datum_dt"]).copy()
    gruppe_y = df.groupby("item_id", observed=True)["y"]

    # Wochentags-Lags (4 bis 8 Wochen zurück)
    for lag in [28, 35, 42, 49, 56]:
        df[f"lag_{lag}"] = gruppe_y.shift(lag)

    # Rollierende Mittelwerte und Standardabweichungen über 7 bzw. 28 Tage (verschoben um 28 Tage)
    df["roll_mittel_7_d28"] = gruppe_y.transform(lambda s: s.shift(28).rolling(7, min_periods=1).mean())
    df["roll_std_7_d28"] = gruppe_y.transform(lambda s: s.shift(28).rolling(7, min_periods=1).std()).fillna(0)
    df["roll_mittel_28_d28"] = gruppe_y.transform(lambda s: s.shift(28).rolling(28, min_periods=1).mean())
    df["roll_std_28_d28"] = gruppe_y.transform(lambda s: s.shift(28).rolling(28, min_periods=1).std()).fillna(0)

    # Gesamt-Statistiken strikt aus dem Trainingsfenster (< start_dt) ableiten
    nur_historie = df[(df["datum_dt"] >= historie_start_dt) & (df["datum_dt"] < start_dt)]
    historie_stats = (
        nur_historie.groupby("item_id", observed=True)["y"]
        .agg(
            hist_mittel="mean",
            hist_std="std",
            hist_max="max",
            hist_verkaufsrate=lambda s: (s > 0).mean(),  # Anteil der Tage mit positivem Absatz (> 0)
        )
        .reset_index()
    )
    historie_stats["hist_std"] = historie_stats["hist_std"].fillna(0)

    # Durchschnittlicher Absatz je Wochentag im Trainingszeitraum
    wochentag_stats = (
        nur_historie.groupby(["item_id", "wday"], observed=True)["y"]
        .mean()
        .reset_index()
        .rename(columns={"y": "hist_wochentag_mittel"})
    )

    df = df.merge(historie_stats, on="item_id", how="left")
    df = df.merge(wochentag_stats, on=["item_id", "wday"], how="left")

    # Relativer Preis (Rabatt-/Aktionsindikator), normiert am Durchschnittspreis der Trainingshistorie
    mittlere_preise = (
        nur_historie.groupby("item_id", observed=True)["sell_price"]
        .mean()
        .reset_index()
        .rename(columns={"sell_price": "hist_mittel_preis"})
    )
    df = df.merge(mittlere_preise, on="item_id", how="left")
    df["preis_rel_mittel"] = df["sell_price"] / df["hist_mittel_preis"]

    return setze_kategorische_datentypen(df)

# 3.2 Kompatible Feature-Funktion für die 2-Jahres-Hilfsartikel im 28-Tage-Cross-Learning:
# Warum wird hier eine zweite Funktion benötigt?
# -> Im Szenario "28Tage" hat der Zielartikel nur 28 Tage eigene Historie; seine hist_*-Kennzahlen
#    stammen also aus einem 28-Tage-Fenster. Damit die 119 Hilfsartikel (aus denen das Modell lernt)
#    denselben Informationsgehalt in ihren Merkmalen tragen, werden deren hist_*-Kennzahlen hier
#    ebenfalls rollierend über exakt 28 Tage (ab t-28) berechnet.
def erstelle_features_cross_2jahre(df_teil: pd.DataFrame, historie_start_2j: pd.Timestamp) -> pd.DataFrame:
    """Berechnet rollierende 28-Tage-Kennzahlen für den 2-Jahres-Cross-Learning-Trainingspool."""
    df = df_teil[df_teil["datum_dt"] >= historie_start_2j].sort_values(["item_id", "datum_dt"]).copy()
    gruppe_y = df.groupby("item_id", observed=True)["y"]
    gruppe_preis = df.groupby("item_id", observed=True)["sell_price"]

    for lag in [28, 35, 42, 49, 56]:
        df[f"lag_{lag}"] = gruppe_y.shift(lag)

    df["roll_mittel_7_d28"] = gruppe_y.transform(lambda s: s.shift(28).rolling(7, min_periods=1).mean())
    df["roll_std_7_d28"] = gruppe_y.transform(lambda s: s.shift(28).rolling(7, min_periods=1).std()).fillna(0)
    df["roll_mittel_28_d28"] = gruppe_y.transform(lambda s: s.shift(28).rolling(28, min_periods=1).mean())
    df["roll_std_28_d28"] = gruppe_y.transform(lambda s: s.shift(28).rolling(28, min_periods=1).std()).fillna(0)

    df["hist_mittel"] = df["roll_mittel_28_d28"]
    df["hist_std"] = df["roll_std_28_d28"]
    df["hist_max"] = gruppe_y.transform(lambda s: s.shift(28).rolling(28, min_periods=1).max())
    df["hist_verkaufsrate"] = gruppe_y.transform(
        lambda s: (s.shift(28) > 0).astype(float).rolling(28, min_periods=1).mean()
    )
    # Durchschnitt derselben 4 Wochentage aus den letzten 28 Tagen (t-28 bis t-49)
    df["hist_wochentag_mittel"] = (
        gruppe_y.shift(28) + gruppe_y.shift(35) + gruppe_y.shift(42) + gruppe_y.shift(49)
    ) / 4.0

    hist_mittel_preis_28 = gruppe_preis.transform(lambda s: s.shift(28).rolling(28, min_periods=1).mean())
    df["preis_rel_mittel"] = df["sell_price"] / hist_mittel_preis_28

    return setze_kategorische_datentypen(df)

# 3.3 Merkmals-Listen definieren:
# - features_basis (LightGBM): Artikel-Hierarchie + historische Verkaufs-Muster (17 Merkmale)
# - features_exog (LightGBM+): Basis-Merkmale + 8 externe Preis- und Kalender-Infos (25 Merkmale)
features_basis = kategoriale_spalten + [
    "lag_28", "lag_35", "lag_42", "lag_49", "lag_56",
    "roll_mittel_7_d28", "roll_std_7_d28", "roll_mittel_28_d28", "roll_std_28_d28",
    "hist_mittel", "hist_std", "hist_max", "hist_verkaufsrate", "hist_wochentag_mittel",
]

features_exog = features_basis + [
    "sell_price", "preis_rel_mittel",
    "snap_CA", "ist_ereignis", "ist_weihnachten",
    "wday", "tag", "monat",
]

# - Kaltstart-Merkmale (0 Tage eigene Historie): Da keine eigenen Verkäufe vorliegen, entfallen
#   alle Lag- und Historien-Merkmale; das Modell überträgt rein über Artikelgruppe, Preis & Kalender.
features_basis_0d = kategoriale_spalten
features_exog_0d = kategoriale_spalten + [
    "sell_price",
    "snap_CA", "ist_ereignis", "ist_weihnachten",
    "wday", "tag", "monat",
]

# ==============================================================================
# 4. TESTZEITRÄUME, HYPERPARAMETER & ALLE 4 ANALYSE-SZENARIEN
# ==============================================================================
# 4.1 Die beiden 28-tägigen Prognosefenster (Out-of-Sample) gemäß Kapitel 4.4 festlegen
test_zeitraeume = [
    ("Zeitraum 1", "2015-07-23", "2015-08-19"),
    ("Zeitraum 2", "2016-02-01", "2016-02-28"),
]

# 4.2 Alle 4 Szenarien zur Untersuchung der Historienlänge & Cross-Learning-Basis:
# Aufbau je Tupel: (Name, Historienlänge, min_data_in_leaf=50)
# Hinweis zur 50: Legt die Mindestanzahl von 50 Beobachtungen (Artikel-Tagen) pro Blattknoten
# im Entscheidungsbaum fest, damit LightGBM keine einzelnen Ausreißer-Tage isoliert (Overfitting-Schutz).
# - 2Jahre: Volle 2 Jahre Trainingshistorie auf Stichprobe 1 (n = 120)
# - 28Tage: 28 Tage eigene Historie + 2 Jahre Cross-Learning der 119 übrigen Artikel (Leave-One-Item-Out)
# - 0Tage_CrossLearning_SP1: Kaltstart (0 eigene Tage) für 10 Zielartikel, trainiert auf SP1 (n = 110)
# - 0Tage_CrossLearning_SP2: Kaltstart (0 eigene Tage) für 10 Zielartikel, trainiert auf SP2 (n = 267)
historien_szenarien = [
    ("2Jahre", pd.DateOffset(years=2), 50),
    ("28Tage", pd.Timedelta(days=28), 50),
    ("0Tage_CrossLearning_SP1", pd.Timedelta(days=0), 50),
    ("0Tage_CrossLearning_SP2", pd.Timedelta(days=0), 50),
]

anzahl_artikel_1 = len(stichprobe_daten_1)

for historie_name, historie_versatz, min_blatt in historien_szenarien:
    ergebnisse_gesamt = []
    prognosen_gesamt = []

    # 4.3 LightGBM-Hyperparameter:
    # - objective="tweedie" (variance_power=1.1): Speziell für rechtsschiefe Verkaufsdaten mit vielen
    #   Nullen (Kombination aus Poisson- und Gamma-Verteilung, bewährter Standard im M5-Wettbewerb).
    # - learning_rate=0.05 & n_estimators=400: 400 schrittweise verfeinerte Entscheidungsbäume.
    # - num_leaves=31 & min_data_in_leaf=50: Begrenzt die Baumkomplexität gegen Overfitting.
    lgb_parameter = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": min_blatt,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "n_estimators": 400,
        "random_state": 42,
        "deterministic": True,
        "n_jobs": -1,
        "verbose": -1,
    }

    for zeitraum_name, start_str, ende_str in test_zeitraeume:
        print(f"\nTrainiere LightGBM | Szenario: {historie_name} | {zeitraum_name}...")
        start_dt = pd.Timestamp(start_str)
        ende_dt = pd.Timestamp(ende_str)

        # ----------------------------------------------------------------------
        # 4.4 ANALYSE 1: 2 Jahre Historie auf Stichprobe 1 (120 Artikel)
        # ----------------------------------------------------------------------
        if historie_name == "2Jahre":
            historie_start_dt = start_dt - historie_versatz
            teil_panel = gesamt_panel_1[gesamt_panel_1["datum_dt"] <= ende_dt].copy()
            feature_panel = erstelle_features_strikt(teil_panel, historie_start_dt, start_dt)

            # Nur Trainingszeilen mit vollständigem 56-Tage-Lag (< start_dt) verwenden
            trainings_panel = feature_panel[
                (feature_panel["datum_dt"] >= historie_start_dt)
                & (feature_panel["datum_dt"] < start_dt)
                & (feature_panel["lag_56"].notna())
            ].copy()

            modell_basis = lgb.LGBMRegressor(**lgb_parameter)
            modell_basis.fit(
                trainings_panel[features_basis], trainings_panel["y"], categorical_feature=kategoriale_spalten
            )

            modell_exog = lgb.LGBMRegressor(**lgb_parameter)
            modell_exog.fit(
                trainings_panel[features_exog], trainings_panel["y"], categorical_feature=kategoriale_spalten
            )

            test_maske = (feature_panel["datum_dt"] >= start_dt) & (feature_panel["datum_dt"] <= ende_dt)

            for modell_name, modell_objekt, feature_liste in [
                ("LightGBM (Basis)", modell_basis, features_basis),
                ("LightGBM (+ Zusatzinfos)", modell_exog, features_exog),
            ]:
                test_prognose_df = feature_panel[test_maske].copy()
                test_prognose_df["y_prognose"] = np.clip(
                    modell_objekt.predict(test_prognose_df[feature_liste]), 0, None
                )

                for i in range(anzahl_artikel_1):
                    zeile = stichprobe_daten_1.iloc[i]
                    artikel_id = zeile["item_id"]

                    # Skalierungs-Nenner auf der 2-Jahres-Historie (ohne 25.12.) berechnen
                    artikel_historie = feature_panel[
                        (feature_panel["item_id"] == artikel_id)
                        & (feature_panel["datum_dt"] >= historie_start_dt)
                        & (feature_panel["datum_dt"] < start_dt)
                        & (feature_panel["ist_weihnachten"] == 0)
                    ].sort_values("datum_dt")

                    gueltige_skalierungs_reihe = artikel_historie["y"].values
                    nenner_rmsse = np.mean(np.diff(gueltige_skalierungs_reihe) ** 2)
                    nenner_mase = np.mean(np.abs(np.diff(gueltige_skalierungs_reihe)))

                    artikel_test = test_prognose_df[test_prognose_df["item_id"] == artikel_id].sort_values("datum_dt")
                    assert len(artikel_test) == 28, f"Testzeitraum hat {len(artikel_test)} statt 28 Tage!"

                    y_wahr = artikel_test["y"].values
                    y_prognose = artikel_test["y_prognose"].values
                    verkaufspreise_test = artikel_test["sell_price"].values

                    fehler = y_wahr - y_prognose
                    rmsse_wert = np.sqrt(np.mean(fehler ** 2) / nenner_rmsse) if nenner_rmsse > 0 else np.nan
                    mase_wert = np.mean(np.abs(fehler)) / nenner_mase if nenner_mase > 0 else np.nan

                    ergebnisse_gesamt.append(
                        {
                            "id": zeile["id"],
                            "item_id": artikel_id,
                            "cat_id": zeile["cat_id"],
                            "dept_id": zeile["dept_id"],
                            "demand_class": zeile["demand_class"],
                            "Modell": modell_name,
                            "Verfuegbare_Historie": historie_name,
                            "Zeitraum": zeitraum_name,
                            "RMSSE": rmsse_wert,
                            "MASE": mase_wert,
                        }
                    )

                    prognose_zeile = {
                        "id": zeile["id"],
                        "item_id": artikel_id,
                        "cat_id": zeile["cat_id"],
                        "dept_id": zeile["dept_id"],
                        "demand_class": zeile["demand_class"],
                        "Modell": modell_name,
                        "Verfuegbare_Historie": historie_name,
                        "Zeitraum": zeitraum_name,
                    }
                    for schritt in range(28):
                        prognose_zeile[f"pred_d{schritt + 1}"] = y_prognose[schritt]
                        prognose_zeile[f"true_d{schritt + 1}"] = y_wahr[schritt]
                        prognose_zeile[f"price_d{schritt + 1}"] = verkaufspreise_test[schritt]
                    prognosen_gesamt.append(prognose_zeile)

        # ----------------------------------------------------------------------
        # 4.5 ANALYSE 2: 28 Tage eigene Historie + 2 Jahre Cross-Learning (Leave-One-Item-Out)
        # ----------------------------------------------------------------------
        elif historie_name == "28Tage":
            historie_start_2j = start_dt - pd.DateOffset(years=2)
            historie_start_28d = start_dt - pd.Timedelta(days=28)

            teil_panel = gesamt_panel_1[gesamt_panel_1["datum_dt"] <= ende_dt].copy()

            # Trainingspool der 119 übrigen Artikel (volle 2 Jahre, rollierend kompatibel berechnet)
            feature_panel_2j = erstelle_features_cross_2jahre(
                teil_panel[teil_panel["datum_dt"] < start_dt], historie_start_2j
            )
            trainings_pool_2j = feature_panel_2j[
                (feature_panel_2j["datum_dt"] >= historie_start_2j)
                & (feature_panel_2j["datum_dt"] < start_dt)
                & (feature_panel_2j["lag_56"].notna())
            ].copy()

            # Kurze 28-Tage-Historie des jeweiligen Zielartikels
            feature_panel_28d = erstelle_features_strikt(teil_panel, historie_start_28d, start_dt)
            trainings_pool_28d = feature_panel_28d[
                (feature_panel_28d["datum_dt"] >= historie_start_28d)
                & (feature_panel_28d["datum_dt"] < start_dt)
            ].copy()
            test_pool_28d = feature_panel_28d[
                (feature_panel_28d["datum_dt"] >= start_dt)
                & (feature_panel_28d["datum_dt"] <= ende_dt)
            ].copy()

            for i in range(anzahl_artikel_1):
                zeile = stichprobe_daten_1.iloc[i]
                artikel_id = zeile["item_id"]

                if (i + 1) % 20 == 0 or i == 0 or (i + 1) == anzahl_artikel_1:
                    print(f"  -> {zeitraum_name}: Durchlauf {i + 1}/{anzahl_artikel_1} ({artikel_id})")

                # Leave-One-Item-Out: 2 Jahre der anderen 119 Artikel + 28 Tage des Zielartikels
                training_andere_2j = trainings_pool_2j[trainings_pool_2j["item_id"] != artikel_id]
                training_selbst_28d = trainings_pool_28d[trainings_pool_28d["item_id"] == artikel_id]
                trainings_panel = setze_kategorische_datentypen(
                    pd.concat([training_andere_2j, training_selbst_28d], ignore_index=True)
                )

                modell_basis = lgb.LGBMRegressor(**lgb_parameter)
                modell_basis.fit(
                    trainings_panel[features_basis], trainings_panel["y"], categorical_feature=kategoriale_spalten
                )

                modell_exog = lgb.LGBMRegressor(**lgb_parameter)
                modell_exog.fit(
                    trainings_panel[features_exog], trainings_panel["y"], categorical_feature=kategoriale_spalten
                )

                # Einheitliche 2-Jahres-Vergleichsbasis für die Fehlerberechnung (RMSSE & MASE)
                artikel_historie = feature_panel_2j[
                    (feature_panel_2j["item_id"] == artikel_id)
                    & (feature_panel_2j["datum_dt"] >= historie_start_2j)
                    & (feature_panel_2j["datum_dt"] < start_dt)
                    & (feature_panel_2j["ist_weihnachten"] == 0)
                ].sort_values("datum_dt")
                gueltige_skalierungs_reihe = artikel_historie["y"].values
                nenner_rmsse = np.mean(np.diff(gueltige_skalierungs_reihe) ** 2)
                nenner_mase = np.mean(np.abs(np.diff(gueltige_skalierungs_reihe)))

                artikel_test = test_pool_28d[test_pool_28d["item_id"] == artikel_id].sort_values("datum_dt").copy()
                assert len(artikel_test) == 28, f"Testzeitraum hat {len(artikel_test)} statt 28 Tage!"

                for modell_name, modell_objekt, feature_liste in [
                    ("LightGBM (Basis)", modell_basis, features_basis),
                    ("LightGBM (+ Zusatzinfos)", modell_exog, features_exog),
                ]:
                    y_wahr = artikel_test["y"].values
                    y_prognose = np.clip(modell_objekt.predict(artikel_test[feature_liste]), 0, None)
                    verkaufspreise_test = artikel_test["sell_price"].values

                    fehler = y_wahr - y_prognose
                    rmsse_wert = np.sqrt(np.mean(fehler ** 2) / nenner_rmsse) if nenner_rmsse > 0 else np.nan
                    mase_wert = np.mean(np.abs(fehler)) / nenner_mase if nenner_mase > 0 else np.nan

                    ergebnisse_gesamt.append(
                        {
                            "id": zeile["id"],
                            "item_id": artikel_id,
                            "cat_id": zeile["cat_id"],
                            "dept_id": zeile["dept_id"],
                            "demand_class": zeile["demand_class"],
                            "Modell": modell_name,
                            "Verfuegbare_Historie": historie_name,
                            "Zeitraum": zeitraum_name,
                            "RMSSE": rmsse_wert,
                            "MASE": mase_wert,
                        }
                    )

                    prognose_zeile = {
                        "id": zeile["id"],
                        "item_id": artikel_id,
                        "cat_id": zeile["cat_id"],
                        "dept_id": zeile["dept_id"],
                        "demand_class": zeile["demand_class"],
                        "Modell": modell_name,
                        "Verfuegbare_Historie": historie_name,
                        "Zeitraum": zeitraum_name,
                    }
                    for schritt in range(28):
                        prognose_zeile[f"pred_d{schritt + 1}"] = y_prognose[schritt]
                        prognose_zeile[f"true_d{schritt + 1}"] = y_wahr[schritt]
                        prognose_zeile[f"price_d{schritt + 1}"] = verkaufspreise_test[schritt]
                    prognosen_gesamt.append(prognose_zeile)

        # ----------------------------------------------------------------------
        # 4.6 ANALYSE 3 & 4: Kaltstart (0 Tage eigene Historie für 10 Zielartikel)
        # ----------------------------------------------------------------------
        elif historie_name in ["0Tage_CrossLearning_SP1", "0Tage_CrossLearning_SP2"]:
            # Die 10 Zielartikel aus dem Segment HOUSEHOLD × Erratic isolieren
            ziel_artikel_0d = stichprobe_daten_1[
                (stichprobe_daten_1["cat_id"] == "HOUSEHOLD")
                & (stichprobe_daten_1["demand_class"].str.lower() == "erratic")
            ].copy().reset_index(drop=True)
            ziel_ids_0d = set(ziel_artikel_0d["item_id"])

            # Trainingsbasis wählen (Stichprobe 1 oder erweiterte Stichprobe 2, strikt ohne Zielartikel)
            quell_panel = gesamt_panel_1 if historie_name == "0Tage_CrossLearning_SP1" else gesamt_panel_2
            sp_historie_start = start_dt - pd.DateOffset(years=2)

            trainings_panel = setze_kategorische_datentypen(
                quell_panel[
                    (~quell_panel["item_id"].isin(ziel_ids_0d))
                    & (quell_panel["datum_dt"] >= sp_historie_start)
                    & (quell_panel["datum_dt"] < start_dt)
                ].copy()
            )
            print(f"  -> {zeitraum_name}: Cross-Learning-Basis = {trainings_panel['item_id'].nunique()} Artikel")

            modell_basis = lgb.LGBMRegressor(**lgb_parameter)
            modell_basis.fit(
                trainings_panel[features_basis_0d], trainings_panel["y"], categorical_feature=kategoriale_spalten
            )

            modell_exog = lgb.LGBMRegressor(**lgb_parameter)
            modell_exog.fit(
                trainings_panel[features_exog_0d], trainings_panel["y"], categorical_feature=kategoriale_spalten
            )

            test_prognose_basis = setze_kategorische_datentypen(
                gesamt_panel_1[
                    (gesamt_panel_1["item_id"].isin(ziel_ids_0d))
                    & (gesamt_panel_1["datum_dt"] >= start_dt)
                    & (gesamt_panel_1["datum_dt"] <= ende_dt)
                ].copy()
            )

            # 2-Jahres-Vergleichsbasis der 10 Zielartikel für die einheitliche Fehlerberechnung
            skalierung_start_2j = start_dt - pd.DateOffset(years=2)
            skalierungs_panel = gesamt_panel_1[
                (gesamt_panel_1["item_id"].isin(ziel_ids_0d))
                & (gesamt_panel_1["datum_dt"] >= skalierung_start_2j)
                & (gesamt_panel_1["datum_dt"] < start_dt)
            ].copy()

            for modell_name, modell_objekt, feature_liste in [
                ("LightGBM (Basis)", modell_basis, features_basis_0d),
                ("LightGBM (+ Zusatzinfos)", modell_exog, features_exog_0d),
            ]:
                test_prognose_df = test_prognose_basis.copy()
                test_prognose_df["y_prognose"] = np.clip(
                    modell_objekt.predict(test_prognose_df[feature_liste]), 0, None
                )

                for i in range(len(ziel_artikel_0d)):
                    zeile = ziel_artikel_0d.iloc[i]
                    artikel_id = zeile["item_id"]

                    artikel_historie = skalierungs_panel[
                        (skalierungs_panel["item_id"] == artikel_id)
                        & (skalierungs_panel["ist_weihnachten"] == 0)
                    ].sort_values("datum_dt")

                    gueltige_skalierungs_reihe = artikel_historie["y"].values
                    nenner_rmsse = np.mean(np.diff(gueltige_skalierungs_reihe) ** 2)
                    nenner_mase = np.mean(np.abs(np.diff(gueltige_skalierungs_reihe)))

                    artikel_test = test_prognose_df[test_prognose_df["item_id"] == artikel_id].sort_values("datum_dt")
                    assert len(artikel_test) == 28, f"Testzeitraum hat {len(artikel_test)} statt 28 Tage!"

                    y_wahr = artikel_test["y"].values
                    y_prognose = artikel_test["y_prognose"].values
                    verkaufspreise_test = artikel_test["sell_price"].values

                    fehler = y_wahr - y_prognose
                    rmsse_wert = np.sqrt(np.mean(fehler ** 2) / nenner_rmsse) if nenner_rmsse > 0 else np.nan
                    mase_wert = np.mean(np.abs(fehler)) / nenner_mase if nenner_mase > 0 else np.nan

                    ergebnisse_gesamt.append(
                        {
                            "id": zeile["id"],
                            "item_id": artikel_id,
                            "cat_id": zeile["cat_id"],
                            "dept_id": zeile["dept_id"],
                            "demand_class": zeile["demand_class"],
                            "Modell": modell_name,
                            "Verfuegbare_Historie": historie_name,
                            "Zeitraum": zeitraum_name,
                            "RMSSE": rmsse_wert,
                            "MASE": mase_wert,
                        }
                    )

                    prognose_zeile = {
                        "id": zeile["id"],
                        "item_id": artikel_id,
                        "cat_id": zeile["cat_id"],
                        "dept_id": zeile["dept_id"],
                        "demand_class": zeile["demand_class"],
                        "Modell": modell_name,
                        "Verfuegbare_Historie": historie_name,
                        "Zeitraum": zeitraum_name,
                    }
                    for schritt in range(28):
                        prognose_zeile[f"pred_d{schritt + 1}"] = y_prognose[schritt]
                        prognose_zeile[f"true_d{schritt + 1}"] = y_wahr[schritt]
                        prognose_zeile[f"price_d{schritt + 1}"] = verkaufspreise_test[schritt]
                    prognosen_gesamt.append(prognose_zeile)

    # 4.7 Ergebnisse des aktuellen Szenarios zusammenführen, ausgeben und exportieren
    ergebnisse_df = pd.DataFrame(ergebnisse_gesamt)
    prognosen_df = pd.DataFrame(prognosen_gesamt)

    anzahl_bewertet = ergebnisse_df["item_id"].nunique()
    print(f"\n===============================================================================")
    print(f"ERGEBNIS LIGHTGBM | SZENARIO: {historie_name} (Gesamt: n = {anzahl_bewertet})")
    print(f"===============================================================================")
    print(
        ergebnisse_df.groupby(["Modell", "Zeitraum"])[["RMSSE", "MASE"]]
        .agg(["count", "mean", "median"])
        .round(3)
    )

    df_hh_erratic = ergebnisse_df[
        (ergebnisse_df["cat_id"] == "HOUSEHOLD")
        & (ergebnisse_df["demand_class"].str.lower() == "erratic")
    ]
    print(f"\n--- Nur HOUSEHOLD + Erratic ({historie_name}, n = {df_hh_erratic['item_id'].nunique()}) ---")
    print(
        df_hh_erratic.groupby(["Modell", "Zeitraum"])[["RMSSE", "MASE"]]
        .agg(["count", "mean", "median"])
        .round(3)
    )

    ausgabe_ergebnisse_csv = os.path.join(
        projekt_pfad, f"Ergebnisse_LightGBM_{historie_name}_Stichprobe1.csv"
    )
    ausgabe_prognosen_csv = os.path.join(
        projekt_pfad, f"Prognosen_28Tage_LightGBM_{historie_name}_Stichprobe1.csv"
    )

    ergebnisse_df.to_csv(ausgabe_ergebnisse_csv, index=False, sep=";", decimal=",")
    prognosen_df.to_csv(ausgabe_prognosen_csv, index=False, sep=";", decimal=",")

    print(f"\nGespeichert ({historie_name}):")
    print(f"  -> {ausgabe_ergebnisse_csv}")
    print(f"  -> {ausgabe_prognosen_csv}")
