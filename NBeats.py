import os
import warnings
import numpy as np
import pandas as pd
import torch
from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATS, NBEATSx
from neuralforecast.losses.pytorch import MAE

# Warnungen unterdrücken und Reproduzierbarkeit sicherstellen
warnings.filterwarnings("ignore")
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
torch.manual_seed(42)
np.random.seed(42)

# ==============================================================================
# 1. Pfade definieren, Rohdaten & Stichproben einlesen
# ==============================================================================
desktop_pfad = r"C:\Users\julia\Desktop"
projekt_pfad = r"C:\Users\julia\Desktop\Masterseminar"
os.makedirs(projekt_pfad, exist_ok=True)

# M5-Basisdateien laden (Kalender, Verkaufszahlen, Verkaufspreise)
kalender = pd.read_csv(os.path.join(desktop_pfad, "calendar.csv"))
verkaeufe = pd.read_csv(os.path.join(desktop_pfad, "sales_train_evaluation.csv"))
preise = pd.read_csv(os.path.join(desktop_pfad, "sell_prices.csv"))

def lade_stichprobendatei(dateiname):
    """Sucht die Stichprobendatei zuerst im Projektordner, alternativ auf dem Desktop."""
    pfad = os.path.join(projekt_pfad, dateiname)
    if not os.path.exists(pfad):
        pfad = os.path.join(desktop_pfad, dateiname)
    return pd.read_csv(pfad, sep=";", decimal=",")

# Beide Stichproben einlesen (SP1: 120 Zielartikel, SP2: 277 Artikel für Cross-Learning)
stichprobe_1 = lade_stichprobendatei("CA3_Stichprobe_1_120_Artikel.csv")
stichprobe_2 = lade_stichprobendatei("CA3_Stichprobe_2_277_Artikel.csv")

# Stichproben mit den historischen Verkaufszeitreihen (d_1 bis d_1941) verknüpfen
df_stichprobe_1 = stichprobe_1.merge(
    verkaeufe, on=["id", "item_id", "dept_id", "cat_id", "store_id"], how="left"
)
df_stichprobe_2 = stichprobe_2.merge(
    verkaeufe, on=["id", "item_id", "dept_id", "cat_id", "store_id"], how="left"
)

# Alle Tages-Spalten (d_1, d_2, ...) identifizieren und Kalender auf diesen Zeitraum filtern
alle_tag_spalten = [spalte for spalte in verkaeufe.columns if spalte.startswith("d_")]
kalender_eval = kalender[kalender["d"].isin(alle_tag_spalten)].copy()
kalender_eval["datum_dt"] = pd.to_datetime(kalender_eval["date"])
kalender_eval = kalender_eval.sort_values("datum_dt").reset_index(drop=True)

# Exogene Kalender-Features als Fließkommazahlen (float) für das neuronale Netz aufbereiten
kalender_eval["ist_event"] = kalender_eval["event_name_1"].notna().astype(float)
kalender_eval["ist_weihnachten"] = kalender_eval["date"].str.endswith("-12-25").astype(float)
kalender_eval["snap_CA"] = kalender_eval["snap_CA"].astype(float)
kalender_eval["wday"] = kalender_eval["wday"].astype(float)
kalender_eval["tag"] = kalender_eval["datum_dt"].dt.day.astype(float)
kalender_eval["monat"] = kalender_eval["datum_dt"].dt.month.astype(float)

# Preisdaten vorab auf den betrachteten Store CA_3 und relevante Artikel eingrenzen
alle_benoetigten_artikel = set(df_stichprobe_1["item_id"]).union(set(df_stichprobe_2["item_id"]))
preise_ca3 = preise[
    (preise["store_id"] == "CA_3")
    & (preise["item_id"].isin(alle_benoetigten_artikel))
].copy()

# Definition der exogenen Feature-Sets (exakt analog zum LightGBM-Setup)
# Mit Historie (inkl. relativem Preis zum historischen Mittelwert)
exog_spalten_mit_hist = [
    "sell_price",
    "preis_rel_mittel",
    "snap_CA",
    "ist_event",
    "ist_weihnachten",
    "wday",
    "tag",
    "monat",
]

# Ohne eigene Historie / Kaltstart (ohne relativen Preis, da kein eigener Referenzpreis existiert)
exog_spalten_0tage = [
    "sell_price",

    "snap_CA",
    "ist_event",
    "ist_weihnachten",
    "wday",
    "tag",
    "monat",
]

# ==============================================================================
# Statische Merkmale (zeitlich unveränderliche Artikel-Eigenschaften) vorbereiten
# ==============================================================================
# Statische Merkmale sind Eigenschaften eines Produkts, die sich über die Zeit nicht ändern
# (Hauptkategorie 'cat_id', Abteilung 'dept_id' und Artikelnummer 'item_id') – im Gegensatz zu
# dynamischen Merkmalen wie Preis oder Wochentag, die täglich wechseln können.
# Da sie immer gleich bleiben, werden sie nur einmal pro Artikel in einer eigenen Tabelle gespeichert.
alle_artikel_meta = pd.concat(
    [
        df_stichprobe_1[["item_id", "dept_id", "cat_id"]],
        df_stichprobe_2[["item_id", "dept_id", "cat_id"]],
    ],
    ignore_index=True,
).drop_duplicates(subset=["item_id"]).sort_values("item_id").reset_index(drop=True)

# Text-Kategorien (Produktkategorie, Abteilung, Artikel-ID) in 0/1-Spalten umwandeln (One-Hot-Encoding).
# N-BEATSx benötigt reine Zahlenwerte (float), um Artikelgruppen und einzelne Produkte im Cross-Learning zu unterscheiden.
statische_dummies = pd.get_dummies(
    alle_artikel_meta[["cat_id", "dept_id", "item_id"]],
    prefix=["cat", "dept", "item"],  # Kürzel vor den neuen Spaltennamen (z. B. "cat_HOUSEHOLD")
    dtype=float,                     # Als Kommazahlen (0.0 / 1.0) speichern, da PyTorch das erwartet
)

# Namen aller neu erzeugten 0/1-Spalten als Liste für das Modell N-BEATSx merken
stat_exog_spalten = list(statische_dummies.columns)

# Die 0/1-Spalten (statische_dummies) wieder mit der zugehörigen Artikel-ID verknüpfen,
# damit NeuralForecast weiß, welche 0/1-Zeile zu welcher Zeitreihe gehört.
# Wichtig: Die Bibliothek erwartet zwingend den Spaltennamen 'unique_id' für die Artikel-ID.
globales_static_df = pd.concat(
    [
        alle_artikel_meta[["item_id"]].rename(columns={"item_id": "unique_id"}),  # Artikel-ID holen & für NeuralForecast umbenennen
        statische_dummies,                                                       # Die dazugehörigen 0/1-Merkmalsspalten
    ],
    axis=1,  # Nebeneinander (spaltenweise) zusammenfügen
)


def hole_static_teilmenge(artikel_ids):
    """
    Filtert die Gesamttabelle aller Artikelmerkmale (globales_static_df) auf die Artikel, 
    die in der übergebenen Liste 'artikel_ids' stehen, und gibt eine Kopie davon zurück.
    
    NeuralForecast verlangt bei jedem Trainings- und Vorhersageschritt, dass die Tabelle 
    mit den statischen Merkmalen exakt nur die aktuell verwendeten Artikel enthält.
    """
    return globales_static_df[globales_static_df["unique_id"].isin(artikel_ids)].copy()

# ==============================================================================
# 2. Zeitreihen-Tabelle aufbauen & 28-Tage-Vorhersage in zwei Schritten erzeugen
# ==============================================================================
def erstelle_zeitreihen_panel(df_stichprobe, hist_start_dt, test_start_dt):
    """
    Formt die Verkaufsdaten vom breiten Tabellenformat (eine Spalte pro Tag: d_1, d_2, ...)
    in eine lange Liste um (eine Zeile pro Artikel und Tag) und ergänzt Kalender- und Preisdaten.
    
    Wichtig gegen Daten-Verfälschung (Data Leakage): Der durchschnittliche Referenzpreis eines 
    Artikels wird ausschließlich aus den Tagen VOR dem Testzeitraum (< test_start_dt) berechnet, 
    damit das Modell beim Training keine Informationen aus der Zukunft nutzt.
    """
    anzahl_artikel = len(df_stichprobe)
    panel_liste = []
    
    for idx in range(anzahl_artikel):
        zeile = df_stichprobe.iloc[idx]
        artikel_id = zeile["item_id"]

        # Basis-Zeitreihe für diesen einen Artikel aus dem Kalender kopieren
        artikel_zr = kalender_eval[
            ["d", "datum_dt", "wm_yr_wk", "snap_CA", "ist_event", "ist_weihnachten", "wday", "tag", "monat"]
        ].copy()
        artikel_zr["unique_id"] = artikel_id  # Pflicht-Spaltenname für die Artikel-ID
        artikel_zr["dept_id"] = zeile["dept_id"]
        artikel_zr["cat_id"] = zeile["cat_id"]
        artikel_zr["ds"] = artikel_zr["datum_dt"]  # Pflicht-Spaltenname für das Datum
        artikel_zr["y"] = zeile[alle_tag_spalten].values.astype(float)  # Pflicht-Spaltenname für die Verkaufsmenge

        # Alle Tage abschneiden, die vor dem gewünschten Startdatum der Historie liegen
        artikel_zr = artikel_zr[artikel_zr["ds"] >= hist_start_dt].copy()

        # Passende Wochenpreise an die jeweiligen Tage anspielen
        artikel_preise = preise_ca3[preise_ca3["item_id"] == artikel_id][["wm_yr_wk", "sell_price"]]
        artikel_zr = artikel_zr.merge(artikel_preise, on="wm_yr_wk", how="left")
        
        # Falls einzelne Preisangaben fehlen: mit dem letzten bekannten Preis auffüllen (ffill),
        # und falls ganz am Anfang Preise fehlen, mit dem ersten bekannten Preis auffüllen (bfill)
        artikel_zr["sell_price"] = artikel_zr["sell_price"].ffill().bfill()

        # Durchschnittspreis nur aus der Vergangenheit (< test_start_dt) berechnen
        hist_durchschnittspreis = artikel_zr[artikel_zr["ds"] < test_start_dt]["sell_price"].mean()
        
        # Verhältnis vom aktuellen Tagespreis zum historischen Durchschnittspreis berechnen
        # (z. B. 0.8 bedeutet: Artikel ist 20 % günstiger als im Schnitt -> Hinweis auf Rabattaktion)
        artikel_zr["preis_rel_mittel"] = artikel_zr["sell_price"] / hist_durchschnittspreis

        panel_liste.append(artikel_zr)

    # Alle einzelnen Artikel-Tabellen untereinander zu einer großen Gesamttabelle zusammenfügen
    return pd.concat(panel_liste, ignore_index=True)


def rollout_28_aus_14_tagen(nf_modell, hist_df, test_exog_gesamt, static_teil_df, aktive_exog_spalten, test_start_dt, test_ende_dt):
    """
    Erzeugt eine 28-Tage-Vorhersage mit einem Modell, das nur 14 Tage am Stück vorhersagen kann (h=14).
    
    Ablauf in zwei Schritten (rekursive Vorhersage):
    1. Das Modell sagt auf Basis der echten historischen Daten die ersten 14 Tage (Tag 1 bis 14) vorher.
    2. Diese vorhergesagten 14 Tage werden an die Historie angehängt, sodass das Modell damit 
       anschließend die zweiten 14 Tage (Tag 15 bis 28) vorhersagen kann.
       
    Da N-BEATS und N-BEATSx unterschiedliche Vorhersagen für Tag 1 bis 14 treffen, wird Schritt 2 
    für beide Modelle getrennt durchgeführt, damit jedes Modell auf seinen eigenen Vorhersagen aufbaut.
    """
    # Stichtag nach den ersten 14 Tagen bestimmen (Starttag + 13 Tage = 14 Tage insgesamt)
    mitte_dt = test_start_dt + pd.Timedelta(days=13)

    # --------------------------------------------------------------------------
    # SCHRITT 1: Tage 1 bis 14 für beide Modelle gleichzeitig vorhersagen
    # --------------------------------------------------------------------------
    test_exog_teil1 = test_exog_gesamt[
        (test_exog_gesamt["ds"] >= test_start_dt) & (test_exog_gesamt["ds"] <= mitte_dt)
    ][["unique_id", "ds"] + aktive_exog_spalten].copy()
    
    prognosen_teil1 = nf_modell.predict(
        df=hist_df, futr_df=test_exog_teil1, static_df=static_teil_df
    ).reset_index()

    # Kalender- und Preisdaten für die zweiten 14 Tage (Tag 15 bis 28) vorbereiten
    test_exog_teil2 = test_exog_gesamt[
        (test_exog_gesamt["ds"] > mitte_dt) & (test_exog_gesamt["ds"] <= test_ende_dt)
    ][["unique_id", "ds"] + aktive_exog_spalten].copy()

    # --------------------------------------------------------------------------
    # SCHRITT 2a (nur für N-BEATSx): Tage 15 bis 28 vorhersagen
    # --------------------------------------------------------------------------
    # Die N-BEATSx-Vorhersagen aus Schritt 1 als neue Zielwerte ('y') für Tag 1 bis 14 übernehmen
    teil1_nbx = test_exog_teil1.merge(
        prognosen_teil1[["unique_id", "ds", "NBEATSx"]].rename(columns={"NBEATSx": "y"}),
        on=["unique_id", "ds"],
    )
    # Negative Vorhersagewerte auf 0 setzen, da keine negativen Stückzahlen verkauft werden können
    teil1_nbx["y"] = np.clip(teil1_nbx["y"], 0, None)
    
    # Echte Historie + vorhergesagte Tage 1 bis 14 zu einer verlängerten Historie kombinieren
    hist_schritt2_nbx = pd.concat([hist_df, teil1_nbx], ignore_index=True)
    
    # Auf dieser verlängerten Historie nun Tag 15 bis 28 vorhersagen
    prognosen_teil2 = nf_modell.predict(
        df=hist_schritt2_nbx, futr_df=test_exog_teil2, static_df=static_teil_df
    ).reset_index()

    # --------------------------------------------------------------------------
    # SCHRITT 2b (nur für N-BEATS): Tage 15 bis 28 getrennt vorhersagen
    # --------------------------------------------------------------------------
    # Dasselbe Vorgehen noch einmal separat mit den Vorhersagen des Basis-Modells N-BEATS
    teil1_nb = test_exog_teil1.merge(
        prognosen_teil1[["unique_id", "ds", "NBEATS"]].rename(columns={"NBEATS": "y"}),
        on=["unique_id", "ds"],
    )
    teil1_nb["y"] = np.clip(teil1_nb["y"], 0, None)
    hist_schritt2_nb = pd.concat([hist_df, teil1_nb], ignore_index=True)
    
    prognosen_teil2_nb = nf_modell.predict(
        df=hist_schritt2_nb, futr_df=test_exog_teil2, static_df=static_teil_df
    ).reset_index()

    # Die N-BEATS-Spalte aus Schritt 2b in die Ergebnistabelle von Schritt 2a einfügen,
    # damit beide Modelle wieder sauber nebeneinander in einer Tabelle stehen
    prognosen_teil2["NBEATS"] = prognosen_teil2_nb["NBEATS"]
    
    # Block 1 (Tage 1-14) und Block 2 (Tage 15-28) untereinander zu einer 28-Tage-Vorhersage verbinden
    return pd.concat([prognosen_teil1, prognosen_teil2], ignore_index=True)


# ==============================================================================
# 3. Testzeiträume & Szenarien-Konfiguration
# ==============================================================================
testzeitraeume = [
    ("Zeitraum 1 (Hohe Unsicherheit)", "2015-07-23", "2015-08-19"),
    ("Zeitraum 2 (Relative Sicherheit)", "2016-02-01", "2016-02-28"),
]

# Format: (Szenario-Name, Historien-Offset, Input-Fenster, Prognosehorizont h, Trainingsschritte)
historien_szenarien = [
    ("2Jahre", pd.DateOffset(years=2), 56, 28, 2000),
    ("28Tage", pd.Timedelta(days=28), 14, 14, 150),
    ("0Tage_CrossLearning_SP1", pd.Timedelta(days=0), 14, 14, 2000),
    ("0Tage_CrossLearning_SP2", pd.Timedelta(days=0), 14, 14, 4850),
]

MLP_SCHICHTEN = 3 * [[256, 256]]
anzahl_artikel_sp1 = len(df_stichprobe_1)

# ==============================================================================
# 4. Hauptschleife: Training und Vorhersage für alle 4 Historien-Szenarien
# ==============================================================================
# Diese äußere Schleife geht nacheinander alle 4 definierten Experimente durch:
# 1. "2Jahre": Volle Historie (730 Tage) für alle 120 Artikel vorhanden.
# 2. "28Tage": Nur 28 Tage eigene Historie für den Zielartikel, aber 2 Jahre von anderen Artikeln.
# 3. "0Tage_CrossLearning_SP1": Komplett neuer Artikel (0 Tage Historie), Lernen aus Stichprobe 1 (110 Artikel).
# 4. "0Tage_CrossLearning_SP2": Komplett neuer Artikel (0 Tage Historie), Lernen aus Stichprobe 2 (267 Artikel).

for hist_name, hist_offset, input_laenge, horizont, max_schritte in historien_szenarien:
    ergebnisse_liste = []
    prognosen_liste = []

    # Auswahl der Einflussfaktoren (exogene Features):
    # Bei 0 Tagen eigener Historie existiert kein eigener historischer Durchschnittspreis.
    # Daher wird 'preis_rel_mittel' in diesen beiden Szenarien weggelassen.
    aktive_exog_spalten = (
        exog_spalten_0tage
        if hist_name in ["0Tage_CrossLearning_SP1", "0Tage_CrossLearning_SP2"]
        else exog_spalten_mit_hist
    )

    # Innere Schleife: Jedes Szenario wird in zwei verschiedenen Testzeiträumen geprüft
    # (Zeitraum 1 mit schwankender Nachfrage, Zeitraum 2 mit stabilerer Nachfrage).
    for zeitraum_name, start_str, ende_str in testzeitraeume:
        print(f"\nTrainiere N-BEATS & N-BEATSx | Szenario: {hist_name} (input={input_laenge}, h={horizont}, steps={max_schritte}) | {zeitraum_name}...")
        test_start_dt = pd.Timestamp(start_str)
        test_ende_dt = pd.Timestamp(ende_str)

        # ----------------------------------------------------------------------
        # Modelle definieren (für Analyse 1, 3 und 4)
        # ----------------------------------------------------------------------
        # N-BEATS (Basis-Modell): Nutzt ausschließlich die bisherigen Verkaufszahlen ('y').
        modell_nbeats = NBEATS(
            h=horizont,                  # Wie viele Tage am Stück vorhergesagt werden (28 oder 14)
            input_size=input_laenge,     # Wie viele vergangene Tage das Modell als Rückblick nutzt (56 oder 14)
            mlp_units=MLP_SCHICHTEN,     # Architektur des neuronalen Netzes (3 Blöcke mit je 2x 256 Neuronen)
            loss=MAE(),                  # Fehlermaß beim Lernen: Mittlerer Absoluter Fehler (MAE)
            max_steps=max_schritte,      # Anzahl der Trainingsschritte
            batch_size=64,               # Anzahl der Zeitreihen-Ausschnitte pro Lernschritt
            learning_rate=5e-4,          # Schrittweite, mit der das Netz seine Gewichte anpasst
            scaler_type="standard",      # Skaliert die Verkaufszahlen intern auf Mittelwert 0 und Standardabweichung 1
            random_seed=42,              # Fester Startwert für reproduzierbare Ergebnisse
            enable_progress_bar=False,
            logger=False,
        )

        # N-BEATSx (Erweitertes Modell): Nutzt zusätzlich Kalender-, Preis- und Artikelmerkmale.
        modell_nbeatsx = NBEATSx(
            h=horizont,
            input_size=input_laenge,
            mlp_units=MLP_SCHICHTEN,
            futr_exog_list=aktive_exog_spalten,  # Bekannte zukünftige Einflussfaktoren (Preise, Wochentage, Events)
            stat_exog_list=stat_exog_spalten,    # Unveränderliche Artikelmerkmale (Kategorie, Abteilung, Artikel-ID)
            loss=MAE(),
            max_steps=max_schritte,
            batch_size=64,
            learning_rate=5e-4,
            scaler_type="standard",
            random_seed=42,
            enable_progress_bar=False,
            logger=False,
        )

        # ======================================================================
        # ANALYSE 1: 2 Jahre eigene Historie auf Stichprobe 1 (120 Artikel)
        # ======================================================================
        # Ausgangslage: Für alle 120 Artikel liegen volle 2 Jahre Verkaufsdaten vor.
        # Beide Modelle werden einmalig auf allen 120 Artikeln gleichzeitig trainiert
        # und sagen direkt alle 28 Testtage auf einmal vorher (h=28, input=56).
        if hist_name == "2Jahre":
            hist_start_dt = test_start_dt - hist_offset
            stichproben_panel = erstelle_zeitreihen_panel(df_stichprobe_1, hist_start_dt=hist_start_dt, test_start_dt=test_start_dt)

            # Trainingsdaten: Alles vor dem Testzeitraum (< test_start_dt)
            trainings_panel = stichproben_panel[
                (stichproben_panel["ds"] >= hist_start_dt) & (stichproben_panel["ds"] < test_start_dt)
            ][["unique_id", "ds", "y"] + aktive_exog_spalten].copy()

            # Statische Merkmale (Kategorie, Abteilung, ID) für die 120 Artikel abrufen
            static_training = hole_static_teilmenge(trainings_panel["unique_id"].unique())

            # Training starten: 'freq="D"' (Daily) legt fest, dass die Zeitreihe aus täglichen Daten besteht,
            # damit die Datenpunkte beim Vorhersagen automatisch im 1-Tages-Takt fortgeschrieben werden.
            nf = NeuralForecast(models=[modell_nbeats, modell_nbeatsx], freq="D")
            nf.fit(df=trainings_panel, static_df=static_training)

            # Exogene Einflussfaktoren (Kalender- und Preisdaten) für den 28-tägigen Testzeitraum bereitstellen.
            # Wichtig zur Trennung von Input und Bewertung (Backtest-Prinzip):
            # - 'test_exog_df' enthält bewusst KEINE Verkaufszahlen ('y'), sondern nur die für den
            #   Prognosehorizont bekannten Rahmenbedingungen (Kalender, Events, wöchentliche Preise),
            #   die N-BEATSx als Hilfe für die Vorhersage nutzen darf.
            # - Die echten Verkaufszahlen ('y') des Testzeitraums bleiben in 'stichproben_panel' zurück
            #   und werden dem Modell niemals gezeigt – sie dienen erst in Schritt 5 als Vergleichswert
            #   ('y_wahr') zur Berechnung der Prognosefehler (RMSSE / MASE).
            test_exog_df = stichproben_panel[
                (stichproben_panel["ds"] >= test_start_dt) & (stichproben_panel["ds"] <= test_ende_dt)
            ][["unique_id", "ds"] + aktive_exog_spalten].copy()
            
            # 28-Tage-Vorhersage auf Basis der Trainingshistorie und der bekannten Zukunftsfaktoren berechnen
            prognosen_test = nf.predict(
                df=trainings_panel, futr_df=test_exog_df, static_df=static_training
            ).reset_index()

            # Vergleichs- und Skalierungstabellen für die spätere Fehlerberechnung in Schritt 5 festlegen
            df_ziel_auswertung = df_stichprobe_1.copy()
            wahres_panel = stichproben_panel.copy()       # Enthält die echten Verkäufe ('y') zur späteren Auswertung
            skalierungs_panel = trainings_panel.copy()    # Enthält nur die Trainingshistorie für den RMSSE/MASE-Nenner


        # ======================================================================
        # ANALYSE 2: 28 Tage eigene Historie + Cross-Learning (Leave-One-Item-Out)
        # ======================================================================
        # Ausgangslage: Ein neu eingeführter Artikel hat erst 28 Tage eigene Verkaufshistorie.
        # Warum werden hier trotzdem noch einmal 2-Jahres-Daten ('panel_2j') erstellt?
        # 1. Cross-Learning: Während der jeweilige Zielartikel nur 28 Tage Historie hat,
        #    bringen die anderen 119 etablierten Artikel ihre vollen 2 Jahre Historie mit,
        #    damit das globale Modell daraus allgemeine Muster (Wochentage, Events, Preise) lernt.
        # 2. Einheitlicher Bewertungsmaßstab: Der Nenner für RMSSE und MASE ('skalierungs_panel')
        #    wird wie in Analyse 1 auf den vollen 2 Jahren berechnet, damit die Fehlerwerte
        #    zwischen allen Szenarien direkt vergleichbar bleiben und bei 28 Nullverkäufen
        #    keine Division durch Null entsteht.
        elif hist_name == "28Tage":
            hist_start_2j = test_start_dt - pd.DateOffset(years=2)
            hist_start_28t = test_start_dt - pd.Timedelta(days=28)

            # 1) Komplettes 2-Jahres-Panel für die jeweils anderen 119 Artikel und den RMSSE/MASE-Nenner
            panel_2j = erstelle_zeitreihen_panel(df_stichprobe_1, hist_start_dt=hist_start_2j, test_start_dt=test_start_dt)
            trainings_pool_2j = panel_2j[
                (panel_2j["ds"] >= hist_start_2j) & (panel_2j["ds"] < test_start_dt)
            ][["unique_id", "ds", "y"] + aktive_exog_spalten].copy()

            # 2) Gekürztes 28-Tage-Panel für den jeweiligen Zielartikel (inkl. dessen 28-Tage-Referenzpreis)
            panel_28t = erstelle_zeitreihen_panel(df_stichprobe_1, hist_start_dt=hist_start_28t, test_start_dt=test_start_dt)
            trainings_pool_28t = panel_28t[
                (panel_28t["ds"] >= hist_start_28t) & (panel_28t["ds"] < test_start_dt)
            ][["unique_id", "ds", "y"] + aktive_exog_spalten].copy()

            # Zukunfts-Pool für den 28-Tage-Testzeitraum aus 'panel_28t' herausschneiden.
            # Wichtig: Es wird bewusst 'panel_28t' genutzt, damit der relative Preis ('preis_rel_mittel')
            # auch im Testzeitraum nur auf dem 28-Tage-Durchschnitt basiert (kein Data Leakage aus 2 Jahren).
            test_exog_pool_28t = panel_28t[
                (panel_28t["ds"] >= test_start_dt) & (panel_28t["ds"] <= test_ende_dt)
            ].copy()

            # Statische Artikelmerkmale (Kategorie, Abteilung, ID) einmalig für alle 120 Artikel laden,
            # da beim Training in jedem Schleifendurchlauf alle 120 Artikel beteiligt sind.
            static_sp1 = hole_static_teilmenge(df_stichprobe_1["item_id"].unique())


            prognosen_liste_28t = []
            # Schleife über alle 120 Artikel: In jedem Durchlauf wird genau ein Artikel auf 28 Tage gekürzt
            for i in range(anzahl_artikel_sp1):
                artikel_id = df_stichprobe_1.iloc[i]["item_id"]
                if (i + 1) % 10 == 0 or i == 0 or (i + 1) == anzahl_artikel_sp1:
                    print(f"  -> {zeitraum_name}: Durchlauf {i + 1}/{anzahl_artikel_sp1} ({artikel_id})")

                # Trainingsdatensatz zusammenbauen: 2 Jahre der 119 anderen + 28 Tage des aktuellen Artikels
                train_andere_2j = trainings_pool_2j[trainings_pool_2j["unique_id"] != artikel_id]
                train_selbst_28t = trainings_pool_28t[trainings_pool_28t["unique_id"] == artikel_id]
                train_loio = pd.concat([train_andere_2j, train_selbst_28t], ignore_index=True)

                # Neue Modellinstanzen pro Durchlauf anlegen (hier mit größerem Batch und Lernrate für schnelleres Training)
                m_nb = NBEATS(
                    h=horizont, input_size=input_laenge, mlp_units=MLP_SCHICHTEN, loss=MAE(),
                    max_steps=max_schritte, batch_size=128, learning_rate=1e-3, scaler_type="standard",
                    random_seed=42, enable_progress_bar=False, logger=False,
                )
                m_nbx = NBEATSx(
                    h=horizont, input_size=input_laenge, mlp_units=MLP_SCHICHTEN,
                    futr_exog_list=aktive_exog_spalten, stat_exog_list=stat_exog_spalten,
                    loss=MAE(), max_steps=max_schritte, batch_size=128, learning_rate=1e-3, scaler_type="standard",
                    random_seed=42, enable_progress_bar=False, logger=False,
                )
                nf_artikel = NeuralForecast(models=[m_nb, m_nbx], freq="D")
                nf_artikel.fit(df=train_loio, static_df=static_sp1)

                test_exog_artikel = test_exog_pool_28t[test_exog_pool_28t["unique_id"] == artikel_id].copy()
                static_artikel = hole_static_teilmenge([artikel_id])
                
                # Da input_size=14 und h=14 gewählt wurden (weil 28 Tage für input=56 + h=28 zu kurz sind),
                # wird die 28-Tage-Vorhersage in zwei 14-Tage-Schritten erzeugt.
                prognose_artikel = rollout_28_aus_14_tagen(
                    nf_artikel, train_selbst_28t, test_exog_artikel, static_artikel, aktive_exog_spalten, test_start_dt, test_ende_dt
                )
                prognosen_liste_28t.append(prognose_artikel)

            prognosen_test = pd.concat(prognosen_liste_28t, ignore_index=True)
            df_ziel_auswertung = df_stichprobe_1.copy()
            wahres_panel = panel_28t.copy()
            skalierungs_panel = trainings_pool_2j.copy()  # Einheitliche 2-Jahres-Basis für RMSSE & MASE


        # ======================================================================
        # ANALYSE 3 & 4: 0 Tage eigene Historie / Kaltstart (10 HOUSEHOLD + Erratic Artikel)
        # ======================================================================
        # Ausgangslage: Kompletter Kaltstart – für die 10 ausgewählten Zielartikel (Kategorie HOUSEHOLD,
        # unregelmäßige Nachfrage 'erratic') liegen keinerlei eigene Verkaufsdaten vor.
        # Das Modell wird ausschließlich auf anderen Artikeln (SP1 oder SP2) trainiert.
        elif hist_name in ["0Tage_CrossLearning_SP1", "0Tage_CrossLearning_SP2"]:
            # Die 10 Kaltstart-Zielartikel aus Stichprobe 1 herausfiltern
            df_ziel_auswertung = df_stichprobe_1[
                (df_stichprobe_1["cat_id"] == "HOUSEHOLD")
                & (df_stichprobe_1["demand_class"].str.lower() == "erratic")
            ].copy().reset_index(drop=True)
            ziel_ids_0t = set(df_ziel_auswertung["item_id"])

            # Trainingsbasis wählen (SP1 oder SP2) und die 10 Zielartikel komplett daraus entfernen,
            # damit das Modell sie beim Training garantiert noch nie gesehen hat.
            quell_df = df_stichprobe_1 if hist_name == "0Tage_CrossLearning_SP1" else df_stichprobe_2
            df_quelle_bereinigt = quell_df[~quell_df["item_id"].isin(ziel_ids_0t)].copy()
            print(f"  -> {zeitraum_name}: Cross-Learning-Basis = {len(df_quelle_bereinigt)} Artikel")

            sp_hist_start = test_start_dt - pd.DateOffset(years=2)
            panel_quelle = erstelle_zeitreihen_panel(df_quelle_bereinigt, hist_start_dt=sp_hist_start, test_start_dt=test_start_dt)
            trainings_panel = panel_quelle[
                (panel_quelle["ds"] >= sp_hist_start) & (panel_quelle["ds"] < test_start_dt)
            ][["unique_id", "ds", "y"] + aktive_exog_spalten].copy()

            static_quelle = hole_static_teilmenge(trainings_panel["unique_id"].unique())

            # Globales Modell auf allen anderen Artikeln trainieren
            nf = NeuralForecast(models=[modell_nbeats, modell_nbeatsx], freq="D")
            nf.fit(df=trainings_panel, static_df=static_quelle)

            # Da N-BEATS und N-BEATSx technisch zwingend 14 vergangene Tage (input_size=14) als Startwert
            # benötigen, wird für die Kaltstart-Artikel der tägliche Durchschnittsverkauf ihrer jeweiligen
            # Abteilung (dept_id) aus den letzten 14 Tagen als Ersatz-Historie (Dummy-Historie) eingesetzt.
            dummy_start_dt = test_start_dt - pd.Timedelta(days=14)
            abteilungs_tagesdurchschnitt = (
                panel_quelle[
                    (panel_quelle["ds"] >= dummy_start_dt) & (panel_quelle["ds"] < test_start_dt)
                ]
                .groupby(["dept_id", "ds"], as_index=False)["y"]
                .mean()
            )

            panel_sp1_komplett = erstelle_zeitreihen_panel(df_ziel_auswertung, hist_start_dt=sp_hist_start, test_start_dt=test_start_dt)

            # Echte Verkäufe ('y') der letzten 14 Tage löschen und durch den Abteilungsdurchschnitt ersetzen
            dummy_historie = panel_sp1_komplett[
                (panel_sp1_komplett["ds"] >= dummy_start_dt) & (panel_sp1_komplett["ds"] < test_start_dt)
            ].drop(columns=["y"]).merge(abteilungs_tagesdurchschnitt, on=["dept_id", "ds"], how="left")
            dummy_historie = dummy_historie[["unique_id", "ds", "y"] + aktive_exog_spalten].copy()

            test_exog_0t = panel_sp1_komplett[
                (panel_sp1_komplett["ds"] >= test_start_dt) & (panel_sp1_komplett["ds"] <= test_ende_dt)
            ].copy()

            static_ziel_0t = hole_static_teilmenge(ziel_ids_0t)

            # 28-Tage-Vorhersage auf Basis der Ersatz-Historie in zwei 14-Tage-Blöcken erzeugen
            prognosen_test = rollout_28_aus_14_tagen(
                nf, dummy_historie, test_exog_0t, static_ziel_0t, aktive_exog_spalten, test_start_dt, test_ende_dt
            )

            # Echte historische Daten der 10 Artikel werden nur für die spätere Bewertung (RMSSE/MASE) bereitgestellt
            wahres_panel = panel_sp1_komplett.copy()
            skalierungs_panel = panel_sp1_komplett[
                (panel_sp1_komplett["ds"] >= sp_hist_start) & (panel_sp1_komplett["ds"] < test_start_dt)
            ].copy()

        # ----------------------------------------------------------------------
        # 5. Fehlermaße (RMSSE & MASE) je Artikel und Modell berechnen
        # ----------------------------------------------------------------------
        for modell_spalte, modell_name in [("NBEATS", "N-BEATS"), ("NBEATSx", "N-BEATSx")]:
            for i in range(len(df_ziel_auswertung)):
                zeile = df_ziel_auswertung.iloc[i]
                artikel_id = zeile["item_id"]

                # Skalierungsbasis (In-Sample naive 1-Schritt-Differenzen ohne Weihnachten)
                artikel_hist = skalierungs_panel[
                    (skalierungs_panel["unique_id"] == artikel_id)
                    & (skalierungs_panel["ist_weihnachten"] == 0)
                ].sort_values("ds")

                gueltige_skalierungsreihe = artikel_hist["y"].values
                skalierung_rmsse = np.mean(np.diff(gueltige_skalierungsreihe) ** 2)
                skalierung_mase = np.mean(np.abs(np.diff(gueltige_skalierungsreihe)))

                # Tatsächliche Werte und Prognosen im 28-Tage-Testzeitraum abrufen
                artikel_wahr_df = wahres_panel[
                    (wahres_panel["unique_id"] == artikel_id)
                    & (wahres_panel["ds"] >= test_start_dt)
                    & (wahres_panel["ds"] <= test_ende_dt)
                ].sort_values("ds")

                artikel_prog_df = prognosen_test[prognosen_test["unique_id"] == artikel_id].sort_values("ds")
                assert len(artikel_prog_df) == 28, f"Testprognose hat {len(artikel_prog_df)} statt 28 Tage!"

                y_wahr = artikel_wahr_df["y"].values
                y_prog = np.clip(artikel_prog_df[modell_spalte].values, 0, None)  # Negative Werte kappen
                verkaufspreise_test = artikel_wahr_df["sell_price"].values

                # RMSSE und MASE berechnen
                fehler = y_wahr - y_prog
                rmsse_wert = np.sqrt(np.mean(fehler ** 2) / skalierung_rmsse) if skalierung_rmsse > 0 else np.nan
                mase_wert = np.mean(np.abs(fehler)) / skalierung_mase if skalierung_mase > 0 else np.nan

                ergebnisse_liste.append(
                    {
                        "id": zeile["id"],
                        "item_id": artikel_id,
                        "cat_id": zeile["cat_id"],
                        "dept_id": zeile["dept_id"],
                        "demand_class": zeile["demand_class"],
                        "Modell": modell_name,
                        "Verfuegbare_Historie": hist_name,
                        "Zeitraum": zeitraum_name,
                        "RMSSE": rmsse_wert,
                        "MASE": mase_wert,
                    }
                )

                # Tagesgenaue Prognosen, Ist-Werte und Preise für den Export speichern
                prognose_zeile = {
                    "id": zeile["id"],
                    "item_id": artikel_id,
                    "cat_id": zeile["cat_id"],
                    "dept_id": zeile["dept_id"],
                    "demand_class": zeile["demand_class"],
                    "Modell": modell_name,
                    "Verfuegbare_Historie": hist_name,
                    "Zeitraum": zeitraum_name,
                }
                for schritt in range(28):
                    prognose_zeile[f"pred_d{schritt + 1}"] = y_prog[schritt]
                    prognose_zeile[f"true_d{schritt + 1}"] = y_wahr[schritt]
                    prognose_zeile[f"price_d{schritt + 1}"] = verkaufspreise_test[schritt]
                prognosen_liste.append(prognose_zeile)

    # ==============================================================================
    # 6. Zusammenfassung ausgeben & Ergebnisse als CSV exportieren
    # ==============================================================================
    df_ergebnisse = pd.DataFrame(ergebnisse_liste)
    df_prognosen = pd.DataFrame(prognosen_liste)

    anzahl_ausgewertet = df_ergebnisse["item_id"].nunique()
    print(f"\n===============================================================================")
    print(f"ERGEBNIS N-BEATS & N-BEATSx | SZENARIO: {hist_name} (steps={max_schritte}, Gesamt: n = {anzahl_ausgewertet})")
    print(f"===============================================================================")
    print(
        df_ergebnisse.groupby(["Modell", "Zeitraum"])[["RMSSE", "MASE"]]
        .agg(["count", "mean", "median"])
        .round(3)
    )

    # Teilauswertung speziell für die 10 Kaltstart-Vergleichsartikel (HOUSEHOLD + Erratic)
    df_hh_erratic = df_ergebnisse[
        (df_ergebnisse["cat_id"] == "HOUSEHOLD")
        & (df_ergebnisse["demand_class"].str.lower() == "erratic")
    ]
    print(f"\n--- Nur HOUSEHOLD + Erratic ({hist_name}, n = {df_hh_erratic['item_id'].nunique()}) ---")
    print(
        df_hh_erratic.groupby(["Modell", "Zeitraum"])[["RMSSE", "MASE"]]
        .agg(["count", "mean", "median"])
        .round(3)
    )

    datei_zusatz = f"_{max_schritte}steps" if hist_name == "0Tage_CrossLearning_SP2" else ""
    ausgabe_ergebnisse_csv = os.path.join(
        projekt_pfad, f"Ergebnisse_NBEATS_NBEATSx_{hist_name}{datei_zusatz}_Stichprobe1.csv"
    )
    ausgabe_prognosen_csv = os.path.join(
        projekt_pfad, f"Prognosen_28Tage_NBEATS_NBEATSx_{hist_name}{datei_zusatz}_Stichprobe1.csv"
    )

    df_ergebnisse.to_csv(ausgabe_ergebnisse_csv, index=False, sep=";", decimal=",")
    df_prognosen.to_csv(ausgabe_prognosen_csv, index=False, sep=";", decimal=",")

    print(f"\nGespeichert ({hist_name}):")
    print(f"  -> {ausgabe_ergebnisse_csv}")
    print(f"  -> {ausgabe_prognosen_csv}")
