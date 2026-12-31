import os
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==============================================================================
# 1. DATENIMPORT & FILIAL-FILTERUNG
# ==============================================================================
# 1.1 Zentralen Projektordner definieren (alle M5-Datensätze & Grafiken liegen hier)
projekt_pfad = r"C:\Users\julian\Desktop\Masterseminar"
os.makedirs(projekt_pfad, exist_ok=True)

# 1.2 Kalender- und Verkaufsdaten aus dem Projektordner einlesen
kalender = pd.read_csv(os.path.join(projekt_pfad, "calendar.csv"))
verkaeufe = pd.read_csv(os.path.join(projekt_pfad, "sales_train_evaluation.csv"))

# 1.3 Verkaufsdaten auf die kalifornische Referenzfiliale 'CA_3' einschränken
verkaeufe_ca3 = verkaeufe[verkaeufe["store_id"] == "CA_3"].copy()

# 1.4 Alle historischen Tages-Spalten extrahieren (d_1 bis d_1941)
alle_tages_spalten = [spalte for spalte in verkaeufe.columns if spalte.startswith("d_")]

# ==============================================================================
# 2. ZEITRAUM-ABGRENZUNG & KALENDERAUFBEREITUNG (LETZTES DATENSATZJAHR)
# ==============================================================================
# 2.1 Kalendertabelle auf die 1.941 Tage mit bekannten Verkaufsdaten zuschneiden
# (die letzten 28 Tage d_1942–d_1969 enthalten in sales_train_evaluation.csv keine Werte)
kalender_historisch = kalender[kalender["d"].isin(alle_tages_spalten)].copy()
kalender_historisch["datum_dt"] = pd.to_datetime(kalender_historisch["date"])
kalender_historisch = kalender_historisch.sort_values("datum_dt").reset_index(drop=True)

# 2.2 Exakt das letzte volle Jahr im Datensatz abgrenzen (365 Tage: 26.04.2015 bis 24.04.2016).
# Dieses Zeitfenster dient als Grundlage für die vorangestellte explorative Analyse der
# Nachfragestruktur (Saisonalität und SNAP-Effekte), auf deren Basis im nächsten Schritt
# (Kapitel 4.4) die konkreten Trainings- und Testzeiträume abgegrenzt werden.
max_datum = kalender_historisch["datum_dt"].max()
start_datum = max_datum - pd.Timedelta(days=364)
kalender_jahr = kalender_historisch[
    (kalender_historisch["datum_dt"] >= start_datum)
    & (kalender_historisch["datum_dt"] <= max_datum)
].copy()

# 2.3 Den 25. Dezember (1. Weihnachtsfeiertag) ausschließen:
# Walmart-Filialen sind an diesem Tag geschlossen. Würde dieser Tag im Wochenmittel
# verbleiben, würde der 0-Absatz die Weihnachtswoche künstlich nach unten verzerren.
kalender_jahr = kalender_jahr[~kalender_jahr["date"].str.endswith("-12-25")].copy()

# ==============================================================================
# 3. WOCHENEINTEILUNG (MO–SO) & EXAKTE X-ACHSEN-KOORDINATEN BERECHNEN
# ==============================================================================
# 3.1 Wochenstart für jeden Tag auf den zugehörigen Montag legen (dayofweek: Mo=0 ... So=6),
# um statt der Walmart-Woche (Sa–Fr) standardisierte europäische Kalenderwochen (Mo–So) abzubilden
kalender_jahr["wochenstart"] = kalender_jahr["datum_dt"] - pd.to_timedelta(
    kalender_jahr["datum_dt"].dt.dayofweek, unit="D"
)

# 3.2 Unvollständige Randwochen (< 6 Tage) am Anfang/Ende des Zeitraums entfernen (Weihnachtswoche hat 6 Tage)
tage_pro_woche = kalender_jahr.groupby("wochenstart")["d"].transform("count")
kalender_jahr = kalender_jahr[tage_pro_woche >= 6].copy()

# 3.3 Fortlaufenden, ganzzahligen Wochen-Index (x_idx = 0, 1, 2, ...) für die X-Achse vergeben
wochen_tabelle = (
    kalender_jahr[["wochenstart"]]
    .drop_duplicates()
    .sort_values("wochenstart")
    .reset_index(drop=True)
)
wochen_tabelle["x_idx"] = wochen_tabelle.index
kalender_jahr = kalender_jahr.merge(wochen_tabelle, on="wochenstart", how="left")

# 3.4 Finale Tages-Spaltenliste und lesbaren Datumsbereich für Titel & Achsenbeschriftung erstellen
jahr_tages_spalten = kalender_jahr["d"].tolist()
min_wochenstart = wochen_tabelle["wochenstart"].min()
max_wochenende = wochen_tabelle["wochenstart"].max() + pd.Timedelta(days=6)
start_text = min_wochenstart.strftime("%d.%m.%Y")
ende_text = max_wochenende.strftime("%d.%m.%Y")
zeitraum_text = f"{start_text}–{ende_text}"

# 3.5 Tagesgenaue X-Positionen für Monatsanfänge und SNAP-Balken berechnen:
# Da jede Woche auf der X-Achse die Breite 1.0 hat (z. B. Woche 0 von x=0.0 bis x=1.0),
# entspricht jeder einzelne Kalendertag exakt einem Siebtel (1/7) dieser Breite.
alle_kalendertage = pd.date_range(
    min_wochenstart, max_wochenende + pd.Timedelta(days=1), freq="D"
)
tages_koordinaten = pd.DataFrame({"datum": alle_kalendertage})
tages_koordinaten["wochenstart"] = tages_koordinaten["datum"] - pd.to_timedelta(
    tages_koordinaten["datum"].dt.dayofweek, unit="D"
)
tages_koordinaten = tages_koordinaten.merge(wochen_tabelle, on="wochenstart", how="left")
tages_koordinaten["x_position"] = tages_koordinaten["x_idx"] + (
    tages_koordinaten["datum"].dt.dayofweek / 7.0
)
# Rechten Endpunkt (Montag nach der letzten dargestellten Woche) sauber auf max_x + 1.0 setzen
tages_koordinaten.loc[
    tages_koordinaten["datum"] == max_wochenende + pd.Timedelta(days=1), "x_position"
] = (wochen_tabelle["x_idx"].max() + 1.0)

# ==============================================================================
# 4. MONATS-TICKS & SNAP-AUSZAHLUNGSPHASEN (KALIFORNIEN) DEFINIEREN
# ==============================================================================
# 4.1 Exakte Positionen für den 1. jedes Monats als X-Achsen-Markierungen (Ticks) ermitteln
monats_anfaenge = tages_koordinaten[
    (tages_koordinaten["datum"].dt.day == 1) & (tages_koordinaten["x_position"].notna())
]
monats_ticks = monats_anfaenge["x_position"].tolist()
monats_beschriftungen = [datum.strftime("%d.%m.") for datum in monats_anfaenge["datum"]]

# 4.2 Intervalle für die SNAP-Auszahlungsphasen (Supplemental Nutrition Assistance Program) berechnen:
# In Kalifornien ('CA_3') werden Lebensmittelmarken (CalFresh/SNAP) gestaffelt vom 1. bis zum
# 10. Kalendertag jedes Monats ausgezahlt – was regelmäßig zu deutlichen Nachfragespitzen führt.
snap_intervalle = []
for monats_start in monats_anfaenge["datum"]:
    monats_zehnter = monats_start + pd.Timedelta(days=10)  # Ende des 10-Tage-Fensters (01. bis 10.)
    x_start = tages_koordinaten.loc[
        tages_koordinaten["datum"] == monats_start, "x_position"
    ].values[0]
    x_ende_serie = tages_koordinaten.loc[
        tages_koordinaten["datum"] == monats_zehnter, "x_position"
    ]
    # Falls der 10. eines Monats bereits hinter dem Plot-Ende liegt, Balken am rechten Rand abschließen
    x_ende = (
        x_ende_serie.values[0]
        if not x_ende_serie.empty
        else float(wochen_tabelle["x_idx"].max() + 1)
    )
    snap_intervalle.append((x_start, x_ende))

max_wochen_idx = int(wochen_tabelle["x_idx"].max())

# ==============================================================================
# 5. VISUALISIERUNG: 3-TEILIGES STUFENDIAGRAMM NACH WARENGRUPPE
# ==============================================================================
# 5.1 Warengruppen, Farbpalette (farbblindheitsfreundlich) und deutsche Beschriftungen festlegen
warengruppen = [
    ("FOODS", "#08519c", "FOODS (Lebensmittel)"),
    ("HOUSEHOLD", "#006d2c", "HOUSEHOLD (Haushaltswaren)"),
    ("HOBBIES", "#54278f", "HOBBIES (Freizeit & Hobby)"),
]

# 5.2 Grafik-Leinwand mit 3 untereinanderliegenden Teilplots erstellen
abbildung, achsen = plt.subplots(3, 1, figsize=(13.5, 9.8), dpi=120)

for idx, (kategorie_id, linienfarbe, titel_text) in enumerate(warengruppen):
    achse = achsen[idx]

    # 5.3 Tägliche Gesamtverkäufe der jeweiligen Warengruppe in CA_3 summieren
    kategorie_verkaeufe = (
        verkaeufe_ca3[verkaeufe_ca3["cat_id"] == kategorie_id][jahr_tages_spalten]
        .sum()
        .reset_index()
    )
    kategorie_verkaeufe.columns = ["d", "stueckzahl"]
    daten_kategorie = kalender_jahr.merge(kategorie_verkaeufe, on="d")

    # Durchschnittlichen Tagesabsatz pro Kalenderwoche berechnen (kompensiert 6-Tage-Weihnachtswoche)
    wochen_mittel = (
        daten_kategorie.groupby("x_idx", as_index=False)["stueckzahl"]
        .mean()
        .sort_values("x_idx")
        .reset_index(drop=True)
    )

    # 5.4 SNAP-Auszahlungszeiträume (01.–10. jedes Monats) als hellblaue Hintergrundbalken einzeichnen
    for snap_start, snap_ende in snap_intervalle:
        achse.axvspan(
            snap_start,
            snap_ende,
            facecolor="#74a9cf",
            alpha=0.55,
            edgecolor="#2b8cbe",
            linewidth=0.9,
            zorder=1,
        )

    # 5.5 Treppenlinie (Step-Plot) zeichnen:
    # Letzten Wert einmal anhängen, damit das letzte Plateau von Montag (max_x) bis Sonntag (max_x + 1) läuft
    x_stufen = list(wochen_mittel["x_idx"]) + [max_wochen_idx + 1]
    y_stufen = list(wochen_mittel["stueckzahl"]) + [wochen_mittel["stueckzahl"].iloc[-1]]

    achse.plot(
        x_stufen,
        y_stufen,
        drawstyle="steps-post",
        color=linienfarbe,
        linewidth=2.2,
        zorder=3,
    )

    # Gesamtdurchschnitt der Warengruppe über das ganze Jahr als gestrichelte Referenzlinie einzeichnen
    jahres_schnitt = wochen_mittel["stueckzahl"].mean()
    achse.axhline(jahres_schnitt, color="#222222", linestyle="--", linewidth=1.0, zorder=2)

    # Titel (mit Tausenderpunkt im deutschen Format), Achsen und Rasterlinien formatieren
    schnitt_text = f"{jahres_schnitt:,.0f}".replace(",", ".")
    achse.set_title(
        f"{titel_text}  |  Schnitt: {schnitt_text} Stück/Tag",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=6,
    )
    achse.set_ylabel("Stück / Tag", fontsize=9.5)

    # X-Achsen-Ticks exakt auf den 01. jedes Monats (= linker Rand der SNAP-Balken) legen
    achse.set_xticks(monats_ticks)
    achse.set_xticklabels(monats_beschriftungen, fontsize=9.0)
    achse.set_xlim(0.0, max_wochen_idx + 1.0)

    achse.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    achse.spines["top"].set_visible(False)
    achse.spines["right"].set_visible(False)

# 5.6 Gemeinsame X-Achsen-Beschriftung, Haupttitel und Legende hinzufügen
achsen[-1].set_xlabel(
    f"Zeitraum: {zeitraum_text} (Kalenderwochen: Montag bis Sonntag, ohne 25.12.)",
    fontsize=10.5,
    labelpad=8,
)

abbildung.suptitle(
    f"Wöchentlicher Nachfrageverlauf nach Warengruppe in CA_3 ({zeitraum_text})",
    fontsize=13,
    fontweight="bold",
    y=0.985,
)

legenden_eintraege = [
    mpatches.Patch(
        facecolor="#74a9cf",
        edgecolor="#2b8cbe",
        alpha=0.65,
        label="SNAP-Auszahlungsphasen (01.–10. des Monats)",
    ),
    plt.Line2D(
        [0],
        [0],
        color="#222222",
        linestyle="--",
        linewidth=1.0,
        label="Warengruppen-Durchschnitt",
    ),
]
abbildung.legend(
    handles=legenden_eintraege,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.955),
    ncol=2,
    frameon=False,
    fontsize=9.5,
)

# Layout-Abstände optimieren und Grafik hochauflösend (300 DPI) im Projektordner speichern
plt.tight_layout(rect=[0, 0, 1, 0.935], h_pad=1.6)
plot_pfad = os.path.join(projekt_pfad, "CA3_Wochen_Treppenverlauf_SNAP.png")
plt.savefig(plot_pfad, dpi=300, bbox_inches="tight")
plt.show()
