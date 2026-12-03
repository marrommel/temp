# =====================================================================
#  LASER MAPPING  -  Robotics Academy, Welt "Small Laser Mapping Warehouse"
#
#  Der Roboter baut selbst eine Karte (Occupancy Grid), schaetzt seine
#  Pose darin (Partikelfilter + Laser-Odometrie) und erkundet die Halle
#  mit Frontier-Exploration.
#
#  REGEL 1: HAL.getPose3d() wird in diesem Programm NIRGENDS aufgerufen.
#           Die Pose kommt nur aus HAL.getOdom() (nur die RELATIVE
#           Bewegung) und aus HAL.getLaserData().
#  REGEL 2: Es wird keine fremde Karte zum Fahren oder Lokalisieren
#           benutzt. Die Referenzkarten werden erst in Stufe E geladen,
#           NACH dem Ende der Erkundung, und nur fuer die Auswertung.
#
#  Aufbau der Datei:
#    0  Einstellungen und Hilfsfunktionen
#    A  Karte (Log-Odds-Occupancy-Grid)
#    B  Lokalisierung (Laser-Odometrie, Partikelfilter, Scan-Matching)
#    C  Erkundung (Frontiers, Dijkstra als Leitlinie, gewaehltes Ziel festhalten)
#    D  Fahren und Sicherheit (Targeting 2 m voraus + Virtual Force Field,
#       Fahrschlauch, Festsitz)
#    E  Auswertung (erst nach der Erkundung)
#    F  Anzeige und Diagnose
#    H  Hauptschleife
# =====================================================================

# ---------------------------------------------------------------------
# 0.1  Rechenzeit sparen: nur einen Rechenkern fuer numpy/OpenCV.
#      (Muss VOR "import numpy" stehen, sonst wirkt es nicht.)
# ---------------------------------------------------------------------
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import math
import time
import heapq
import numpy as np          # np = Rechnen mit ganzen Zahlenfeldern (Arrays)
import cv2                  # OpenCV: Bildfunktionen (Linien, Abstaende, ...)
import HAL                  # Roboter: Sensoren lesen, Fahrbefehle senden
import WebGUI               # Anzeige im Browser
import Frequency            # Takt der Hauptschleife

cv2.setNumThreads(1)
zufall = np.random.default_rng(1)   # Zufallsgenerator (fuer das Partikelrauschen)

# ---------------------------------------------------------------------
# 0.2  Einstellungen (alle Zahlen an einer Stelle, Einheiten: m, rad)
# ---------------------------------------------------------------------
# Stufe A: Karte
ZELLE = 0.10                # Kantenlaenge einer Kartenzelle in Metern
N = 240                     # Karte hat N x N Zellen  -> 24 m x 24 m
MITTE = N // 2              # "//" = ganzzahlig teilen; Startpose = Kartenmitte
L_FREI = -0.4               # Log-Odds-Aenderung: Strahl ging durch die Zelle
L_BELEGT = 0.85             # Log-Odds-Aenderung: Strahl endete in der Zelle
L_GRENZE = 5.0              # Log-Odds werden auf -5 ... +5 begrenzt
SCHWELLE_BELEGT = 0.5       # Log-Odds > 0.5  -> Zelle gilt als belegt
SCHWELLE_FREI = -0.3        # Log-Odds < -0.3 -> Zelle gilt als frei
LASER_MIN = 0.06            # kuerzere Laserwerte sind ungueltig
KARTE_MAX = 8.0             # weiter entfernte Treffer nur als Freistrahl
ROBOTER_FLAECHE = 0.20      # da, wo der Roboter steht, ist es frei

# Stufe B: Lokalisierung
NP = 200                    # Anzahl Partikel
ALPHA_VOR = 0.10            # Fahrfehler: Anteil der gefahrenen Strecke
ALPHA_VOR_DREH = 0.02       # Fahrfehler pro rad Drehung (m/rad)
ALPHA_SEIT = 0.03           # seitlicher Fehler pro gefahrenem Meter
ALPHA_DREH = 0.08           # Drehfehler: Anteil der Drehung
ALPHA_DREH_VOR = 0.02       # Drehfehler pro gefahrenem Meter (rad/m)
SIGMA = 0.12                # Breite des Likelihood-Felds (m)
P_UNBEKANNT = 0.25          # Laserpunkt in unbekannter Zelle: neutral
P_MIN = 0.02                # kleinste Wahrscheinlichkeit pro Laserpunkt
SCHAERFE = 5.0              # wie stark gute/schlechte Partikel getrennt werden
UPDATE_WEG = 0.05           # Partikelfilter-Update alle 5 cm ...
UPDATE_DREH = 0.05          # ... oder alle 0.05 rad (3 Grad) Drehung
SM_SCHRITTE_XY = np.array([-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15])
SM_SCHRITTE_W = np.radians(np.arange(-6, 6.1, 1.0))
SM_GEWINN = 0.03            # so viel besser muss der Scan-Matching-Vorschlag passen
SICHER_POS = 0.15           # Karte nur eintragen, wenn Streuung <= 0.15 m ...
SICHER_W = math.radians(10) # ... und <= 10 Grad
MIN_FREI = 1000             # unter so vielen freien Zellen gilt die Karte als klein
NACHTRAG_WEG = 1.5          # nach 1.5 m Fahrt ohne Eintrag trotzdem eintragen
EINTRAG_WEG = 0.25          # Karte erst nach 0.25 m ...
EINTRAG_DREH = math.radians(10)   # ... oder 10 Grad Bewegung wieder eintragen

# Stufe B: Laser-Odometrie (Drehung aus dem Vergleich mit einem Schluesselscan)
KZ = 0.05                   # Zellgroesse des Schluesselscan-Felds
KN = 240                    # 240 x 240 Zellen = 12 m x 12 m um den Schluesselscan
KEY_MAX = 5.5               # nur Punkte bis 5.5 m verwenden (der Laser reicht nur 3.5 m)
KEY_SIGMA = 0.06
KEY_GUETE = -2.3            # schlechterer Vergleich -> Rad-Drehung verwenden
KEY_WECHSEL_WEG = 1.0       # neuer Schluesselscan nach 1 m ...
KEY_WECHSEL_DREH = math.radians(40)   # ... oder 40 Grad

# Stufe C: Erkundung
PZ = 0.20                   # Planungsraster: 2 x 2 Kartenzellen = 0.20 m
G = N // 2                  # Planungsraster hat G x G Zellen
ROBOTER_RADIUS = 0.38       # um so viel werden Hindernisse aufgeblaeht
NOT_FAKTOR = 0.6            # zweiter Versuch mit 0.6 * Radius
START_FREI = 0.53           # Umgebung des Roboters fuer die Planung freigeben
WAND_ABSTAND = 1.0          # bis 1 m Wandabstand kostet extra ...
WAND_GEWICHT = 3.0          # ... bis zu 3-fach
VORAUS = 2.0                # Wegpunkt 2 m voraus auf dem Pfad (Targeting)
ZIEL_ERREICHT = 0.5         # naeher als 0.5 m am Ziel -> erreicht
FEST_RADIUS = 0.8           # das festgehaltene Ziel darf beim Neuplanen so weit wandern
PLAN_TAKT = 15              # alle 15 Zyklen den Weg (zum SELBEN Ziel) neu berechnen
BESUCH_RADIUS = 1.0         # fruehere Ziele in diesem Umkreis zaehlen als Besuch
MAX_BESUCHE = 3             # Cluster, die schon 3x Ziel waren, werden ignoriert
MIN_CLUSTER = 3             # Cluster mit weniger feinen Zellen sind Rauschen (kein Ziel)
KLEIN_CLUSTER = 6           # Cluster unter 6 Zellen werden zusaetzlich bestraft

# Stufe D: Fahren
# Zeit wird in neuen Laserscans gemessen, nicht in Zyklen: der Laser liefert etwa
# 5 Scans pro Sekunde SIMZEIT, egal wie schnell Gazebo oder die Schleife laufen.
STILL_SCANS = 35            # Bewegung befohlen, Pose ~35 Scans (~7 s) unveraendert -> Festsitz
RUECK_MAX_SCANS = 25        # Befreiung: hoechstens ~5 s rueckwaerts ...
DREH_MAX_SCANS = 50         # ... und hoechstens ~10 s drehen
V_MAX = 0.9                 # Hoechstgeschwindigkeit (m/s)
V_MIN = 0.12                # Schleichfahrt (m/s)
W_MAX = 1.2                 # groesste Drehrate beim Fahren (rad/s)
W_DREH = 0.8                # Drehrate beim Drehen auf der Stelle (rad/s)
SCHLAUCH = 0.35             # halbe Breite des Fahrschlauchs (m)
HALT_ABSTAND = 0.45         # Hindernis im Schlauch naeher -> Halt
REAKTION = 0.5              # Reaktionszeit fuer das Bremsprofil (s)
BREMS = 0.6                 # Bremsverzoegerung (m/s^2)
ABSTOSS_RADIUS = 0.55       # Abstossung nur von Punkten naeher als 0.55 m (Nahfeld)
ABSTOSS_K = 0.05            # Staerke der Abstossung pro Laserpunkt
ABSTOSS_MAX = 0.7           # laengenbegrenzt: kleiner als die Anziehung (1.0)
K_W = 1.5                   # Drehrate = K_W * Winkelfehler (P-Regler)
DREH_START = math.radians(100)  # erst ab 100 Grad (Ziel liegt hinten) auf der Stelle drehen
DREH_ENDE = math.radians(35)    # bis der Fehler unter 35 Grad ist (Hysterese)

# Stufe E: Referenzkarten (NUR fuer die Auswertung am Ende)
REF_BASIS = ("https://raw.githubusercontent.com/JdeRobot/RoboticsAcademy/"
             "041b9e0823696378b775ed23dcb8b0249508614f/exercises/laser_mapping/"
             "frontend/resources/")
REFERENZEN = [("map.png", 23.58), ("small_map.png", 23.53)]   # (Datei, Pixel pro Meter)

# Stufe F: Anzeige
BILD_H, BILD_B = 970, 1500  # Groesse des Bilds fuer WebGUI.setUserMap
ANZEIGE_TAKT = 60           # Karte und Diagnose alle 60 Zyklen


# ---------------------------------------------------------------------
# 0.3  Hilfsfunktionen
#      "def name(...):" definiert eine Funktion. "return" gibt das
#      Ergebnis zurueck. Eine Pose ist ein Tupel (x, y, theta).
# ---------------------------------------------------------------------
def winkel_norm(a):
    """Winkel in den Bereich -pi ... +pi bringen (geht auch fuer Arrays)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def welt_zu_zelle(x, y):
    """Meter (Kartensystem) -> Zellindex (Spalte ix, Zeile iy)."""
    ix = np.floor(np.asarray(x) / ZELLE).astype(int) + MITTE
    iy = np.floor(np.asarray(y) / ZELLE).astype(int) + MITTE
    return ix, iy


def in_karte(ix, iy):
    """True, wenn der Zellindex innerhalb der Karte liegt."""
    return (ix >= 0) & (ix < N) & (iy >= 0) & (iy < N)


def verknuepfen(pose, delta):
    """Pose + Bewegung delta (dx, dy, dtheta im Roboter-System) -> neue Pose."""
    x, y, th = pose
    dx, dy, dth = delta
    c, s = math.cos(th), math.sin(th)
    return (x + c * dx - s * dy, y + s * dx + c * dy, winkel_norm(th + dth))


def relativ(alt, neu):
    """Bewegung von Pose 'alt' nach Pose 'neu', ausgedrueckt im System von 'alt'."""
    dx, dy = neu[0] - alt[0], neu[1] - alt[1]
    c, s = math.cos(alt[2]), math.sin(alt[2])
    return (c * dx + s * dy, -s * dx + c * dy, winkel_norm(neu[2] - alt[2]))


def odom_lesen():
    """Verrauschte Odometrie. Wir benutzen spaeter NUR Differenzen davon."""
    o = HAL.getOdom()
    return (float(o.x), float(o.y), float(o.yaw))


def laser_lesen():
    """Laserwerte als Array r (Meter) und Strahlwinkel im Roboter-System.

    Robotics Academy gibt die Winkel um pi/2 verschoben aus: pi/2 bedeutet
    "geradeaus" (HAL-Winkel = ROS-Winkel + pi/2). Deshalb wird pi/2 abgezogen:
      360-Grad-Laser (Laser Mapping): minAngle pi/2 ... maxAngle 5pi/2
        -> 0 ... 360 Grad: Index 0 = vorn, 90 = links, 180 = hinten, 270 = rechts
      180-Grad-Laser (andere Uebungen): 0 ... pi -> -90 ... +90 Grad
    winkel_norm bringt alle Winkel auf -pi ... +pi (links > 0, rechts < 0).
    Ungueltig (0, nan, < 6 cm) -> nan.  Nichts getroffen -> inf.
    """
    d = HAL.getLaserData()
    r = np.array(d.values, dtype=float)
    amin, amax = float(d.minAngle), float(d.maxAngle)
    winkel = winkel_norm(np.linspace(amin, amax, len(r)) - math.pi / 2)
    rmax = float(getattr(d, "maxRange", 10.0) or 10.0)
    if not math.isfinite(rmax):
        rmax = 10.0
    r[np.isnan(r) | (r < LASER_MIN)] = np.nan
    r[r >= rmax] = np.inf
    return r, winkel, rmax


def median3(r):
    """Medianfilter ueber 3 Nachbarstrahlen (nur fuer Karte/Lokalisierung)."""
    links, rechts = np.roll(r, 1), np.roll(r, -1)
    links = np.where(np.isnan(links), r, links)      # ungueltiger Nachbar zaehlt nicht
    rechts = np.where(np.isnan(rechts), r, rechts)
    gestapelt = np.vstack([links, r, rechts])
    m = np.sort(gestapelt, axis=0)[1]       # mittlerer von 3 Werten
    m[0], m[-1] = r[0], r[-1]               # Randstrahlen unveraendert
    m[np.isnan(r)] = np.nan                 # ungueltig bleibt ungueltig
    return m


# =====================================================================
#  STUFE A: KARTE (Occupancy Grid mit Log-Odds)
#  Jede Zelle hat eine Zahl l. l > 0: eher belegt, l < 0: eher frei,
#  l = 0: unbekannt. Ein Strahl macht die Zellen, durch die er geht,
#  freier (L_FREI) und die Endzelle belegter (L_BELEGT).
# =====================================================================
def karte_eintragen(logodds, pose, r_med, winkel, rmax):
    x, y, th = pose
    # Ein Strahl OHNE Treffer (inf) darf nur freiraeumen, wenn auch die zwei
    # Nachbarn links und rechts nichts getroffen haben. Sonst koennte ein
    # Laser-Aussetzer 8 m "frei" quer durch eine Wand eintragen.
    weit = ~np.isnan(r_med) & ~(r_med <= KARTE_MAX)
    bestaetigt = weit.copy()
    for k in (1, 2):
        bestaetigt &= np.roll(weit, k) & np.roll(weit, -k)
    ok = ~np.isnan(r_med) & ((r_med <= KARTE_MAX) | bestaetigt)
    r = r_med[ok]
    a = winkel[ok] + th                          # Strahlwinkel in der Karte
    treffer = np.isfinite(r) & (r <= KARTE_MAX)  # Strahl hat etwas getroffen
    # Freistrahl endet eine Zelle VOR dem Treffer (schont die Wand)
    frei_laenge = np.where(treffer, r - ZELLE, min(rmax, KARTE_MAX))
    frei_laenge = np.clip(frei_laenge, 0.0, KARTE_MAX)
    cs, sn = np.cos(a), np.sin(a)

    # Freistrahlen zeichnen: cv2.line benutzt intern den Bresenham-Algorithmus
    rx, ry = welt_zu_zelle(x, y)
    fx, fy = welt_zu_zelle(x + frei_laenge * cs, y + frei_laenge * sn)
    frei_bild = np.zeros((N, N), np.uint8)
    for i in range(len(fx)):
        cv2.line(frei_bild, (int(rx), int(ry)), (int(fx[i]), int(fy[i])), 1)
    cv2.circle(frei_bild, (int(rx), int(ry)), int(ROBOTER_FLAECHE / ZELLE), 1, -1)

    # Trefferzellen
    tx, ty = welt_zu_zelle(x + r[treffer] * cs[treffer], y + r[treffer] * sn[treffer])
    drin = in_karte(tx, ty)
    treffer_bild = np.zeros((N, N), bool)
    treffer_bild[ty[drin], tx[drin]] = True

    # Treffer haben Vorrang: eine Zelle, die in DIESEM Scan getroffen wurde,
    # wird nicht gleichzeitig freier gemacht. Eine alte Wand (l bis +5)
    # braucht viele Freistrahlen, bis sie verschwindet.
    frei_maske = (frei_bild > 0) & ~treffer_bild
    logodds[frei_maske] += L_FREI
    logodds[treffer_bild] += L_BELEGT
    np.clip(logodds, -L_GRENZE, L_GRENZE, out=logodds)


def freie_zellen_zaehlen(logodds):
    return int(np.count_nonzero(logodds < SCHWELLE_FREI))


# =====================================================================
#  STUFE B: LOKALISIERUNG
#
#  B1  Laser-Odometrie: Translation aus der Rad-Odometrie, Drehung aus
#      dem Vergleich des aktuellen Scans mit einem Schluesselscan.
#  B2  Partikelfilter auf der EIGENEN Karte (Likelihood-Feld),
#      plus lokales Scan-Matching als Vorschlag fuer neue Partikel.
# =====================================================================

# ---------- B1: Laser-Odometrie --------------------------------------
def scanpunkte(r_med, winkel, max_r):
    """Laser-Treffer als Punkte (x, y) im Roboter-System."""
    ok = np.isfinite(r_med) & (r_med <= max_r)
    return r_med[ok] * np.cos(winkel[ok]), r_med[ok] * np.sin(winkel[ok])


def schluesselscan_feld(px, py):
    """Likelihood-Feld (Logarithmus) der Punkte eines Schluesselscans."""
    bild = np.full((KN, KN), 255, np.uint8)
    ix = np.floor(px / KZ).astype(int) + KN // 2
    iy = np.floor(py / KZ).astype(int) + KN // 2
    drin = (ix >= 0) & (ix < KN) & (iy >= 0) & (iy < KN)
    bild[iy[drin], ix[drin]] = 0
    abstand = cv2.distanceTransform(bild, cv2.DIST_L2, 5) * KZ   # Meter zum naechsten Punkt
    p = np.maximum(np.exp(-abstand ** 2 / (2 * KEY_SIGMA ** 2)), 0.01)
    return np.log(p).astype(np.float32)


def drehung_suchen(feld, px, py, tx, ty, w_mitte):
    """Beste Drehung des aktuellen Scans gegen den Schluesselscan.
    Translation (tx, ty) bleibt fest (kommt aus der Rad-Odometrie).
    Erst grob (1-Grad-Schritte), dann fein (0.1-Grad-Schritte)."""
    def bewerten(wlist):
        c = np.cos(wlist)[:, None]
        s = np.sin(wlist)[:, None]
        qx = c * px - s * py + tx
        qy = s * px + c * py + ty
        ix = np.floor(qx / KZ).astype(int) + KN // 2
        iy = np.floor(qy / KZ).astype(int) + KN // 2
        drin = (ix >= 0) & (ix < KN) & (iy >= 0) & (iy < KN)
        werte = np.full(ix.shape, math.log(0.01), np.float32)
        werte[drin] = feld[iy[drin], ix[drin]]
        return werte.mean(axis=1)
    grob = w_mitte + np.radians(np.arange(-5.0, 5.01, 1.0))
    w_grob = grob[int(np.argmax(bewerten(grob)))]
    fein = w_grob + np.radians(np.arange(-1.0, 1.001, 0.1))
    s_fein = bewerten(fein)
    i = int(np.argmax(s_fein))
    return float(fein[i]), float(s_fein[i])


# ---------- B2: Partikelfilter ---------------------------------------
LOG_UNBEKANNT = math.log(P_UNBEKANNT)
KREUZ = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)


def frontier_zellen(belegt, frei, unbekannt):
    """(Wird in Stufe B und C benutzt.)
    Frontier = freie Zelle neben einer unbekannten Zelle, aber NICHT direkt
    neben einer Wand. (Eine Luecke in einer Regalwand ist keine Frontier:
    die freie Zelle davor grenzt sonst an das unbekannte Regal-Innere.)"""
    neben_unbekannt = cv2.dilate(unbekannt.astype(np.uint8), KREUZ) > 0
    neben_wand = cv2.dilate(belegt.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return frei & neben_unbekannt & ~neben_wand


def log_feld_berechnen(logodds):
    """Likelihood-Feld der eigenen Karte: fuer jede Zelle log(p), wobei p
    gross ist, wenn eine Wand nah ist (Gauss ueber den Wandabstand).
    Zusaetzlich: Maske "rand" = unbekannte Zellen und alles bis 0.3 m um die Frontier."""
    belegt = logodds > SCHWELLE_BELEGT
    frei = logodds < SCHWELLE_FREI
    unbekannt = ~frei & ~belegt
    bild = np.where(belegt, 0, 255).astype(np.uint8)
    abstand = cv2.distanceTransform(bild, cv2.DIST_L2, 5) * ZELLE
    p = np.maximum(np.exp(-abstand ** 2 / (2 * SIGMA ** 2)), P_MIN)
    p[unbekannt] = np.maximum(p[unbekannt], P_UNBEKANNT)
    # Rand der bekannten Karte (+0.3 m). Laserpunkte dort werden NICHT zur
    # Gewichtung benutzt: Sonst gewinnt eine nach hinten verschobene Pose,
    # weil sie die neuesten Wandpunkte auf schon bekannte Wand legt statt
    # ins Unbekannte (die Pose "bleibt im Gang zurueck").
    front = frontier_zellen(belegt, frei, unbekannt)
    rand = cv2.dilate(front.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return np.log(p).astype(np.float32), rand | unbekannt


def posen_bewerten(log_feld, posen, r, a):
    """Mittleres log(p) der Laserendpunkte fuer viele Posen auf einmal.
    posen: Array (M, 3); r, a: Strahllaengen und -winkel (B Strahlen)."""
    w = posen[:, 2:3] + a[None, :]
    ex = posen[:, 0:1] + r[None, :] * np.cos(w)
    ey = posen[:, 1:2] + r[None, :] * np.sin(w)
    ix, iy = welt_zu_zelle(ex, ey)
    drin = in_karte(ix, iy)
    werte = np.full(ix.shape, LOG_UNBEKANNT, np.float32)
    werte[drin] = log_feld[iy[drin], ix[drin]]
    return werte.mean(axis=1)


def lokalisierungsstrahlen(r_med, winkel):
    """Alle gueltigen Treffer (keine Ausduennung)."""
    ok = np.isfinite(r_med) & (r_med <= KARTE_MAX)
    return r_med[ok], winkel[ok]


def partikel_bewegen(P, d):
    """Bewegungsmodell: alle Partikel um d bewegen, jeder mit eigenem Rauschen."""
    dx, dy, dth = d
    t = math.hypot(dx, dy)
    s_vor = ALPHA_VOR * t + ALPHA_VOR_DREH * abs(dth) + 0.002
    s_seit = ALPHA_SEIT * t + 0.002
    s_dreh = ALPHA_DREH * abs(dth) + ALPHA_DREH_VOR * t + 0.002
    n = len(P)
    ndx = dx + zufall.normal(0.0, s_vor, n)
    ndy = dy + zufall.normal(0.0, s_seit, n)
    ndth = dth + zufall.normal(0.0, s_dreh, n)
    c, s = np.cos(P[:, 2]), np.sin(P[:, 2])
    P[:, 0] += c * ndx - s * ndy
    P[:, 1] += s * ndx + c * ndy
    P[:, 2] = winkel_norm(P[:, 2] + ndth)


def schaetzung(P, gew):
    """Gewichteter Mittelwert der Partikel und ihre Streuung."""
    mx = float(np.sum(gew * P[:, 0]))
    my = float(np.sum(gew * P[:, 1]))
    mth = math.atan2(float(np.sum(gew * np.sin(P[:, 2]))), float(np.sum(gew * np.cos(P[:, 2]))))
    streu_pos = math.sqrt(float(np.sum(gew * ((P[:, 0] - mx) ** 2 + (P[:, 1] - my) ** 2))))
    streu_w = math.sqrt(float(np.sum(gew * winkel_norm(P[:, 2] - mth) ** 2)))
    return (mx, my, mth), streu_pos, streu_w


def resampling(P, gew):
    """Niedrigvarianz-Resampling: gute Partikel werden kopiert, schlechte fallen weg."""
    n = len(gew)
    positionen = (zufall.random() + np.arange(n)) / n
    idx = np.minimum(np.searchsorted(np.cumsum(gew), positionen), n - 1)
    return P[idx].copy(), np.full(n, 1.0 / n)


def pf_update(P, gew, d, feld_und_rand, r_l, a_l):
    """Ein Partikelfilter-Schritt: bewegen, Vorschlag, gewichten, resamplen.
    feld_und_rand ist das Paar (Likelihood-Feld, Randmaske) aus log_feld_berechnen."""
    log_feld, rand = feld_und_rand
    partikel_bewegen(P, d)
    mitte, _, _ = schaetzung(P, gew)
    # Nur Strahlen, deren Endpunkt (von der Schaetzung aus) nicht am Kartenrand liegt
    ix, iy = welt_zu_zelle(mitte[0] + r_l * np.cos(mitte[2] + a_l), mitte[1] + r_l * np.sin(mitte[2] + a_l))
    drin = in_karte(ix, iy)
    gut = drin.copy()
    gut[drin] = ~rand[iy[drin], ix[drin]]
    r_l, a_l = r_l[gut], a_l[gut]
    if len(r_l) < 10:                 # zu wenig Laserpunkte: nur bewegen
        return P, gew
    # Lokales Scan-Matching um die aktuelle Schaetzung (+-0.15 m, +-6 Grad), in drei
    # Schritten statt aller 7*7*13 Kombinationen: erst Winkel, dann Verschiebung,
    # dann Winkel fein um die beste Stelle.
    def beste(kand):
        s_k = posen_bewerten(log_feld, kand, r_l, a_l)
        i = int(np.argmax(s_k))
        return kand[i], float(s_k[i])
    m = np.array(mitte)
    s_mitte = float(posen_bewerten(log_feld, m[None, :], r_l, a_l)[0])
    k1 = np.tile(m, (len(SM_SCHRITTE_W), 1))
    k1[:, 2] += SM_SCHRITTE_W
    b1, _ = beste(k1)                                    # 1) bester Winkel
    gx, gy = np.meshgrid(SM_SCHRITTE_XY, SM_SCHRITTE_XY)
    k2 = np.tile(b1, (gx.size, 1))
    k2[:, 0] += gx.ravel()
    k2[:, 1] += gy.ravel()
    b2, _ = beste(k2)                                    # 2) beste Verschiebung
    k3 = np.tile(b2, (5, 1))
    k3[:, 2] += np.radians([-2.0, -1.0, 0.0, 1.0, 2.0])
    b3, s_best = beste(k3)                               # 3) Winkel fein
    # Nur wenn die beste Stelle DEUTLICH besser passt als die Schaetzung selbst
    # (sonst wuerde z.B. im Gang, wo vor/zurueck gleich gut passt, zufaellig gesprungen)
    if s_best > s_mitte + SM_GEWINN:
        # Vorschlag: die 10 % schlechtesten Partikel an die beste Stelle setzen
        k = NP // 10
        schlechteste = np.argsort(gew)[:k]
        P[schlechteste] = b3 + zufall.normal(0.0, [0.02, 0.02, 0.01], (k, 3))
        gew[schlechteste] = 1.0 / NP
        gew = gew / gew.sum()
    # Gewichtung: wie gut passt der Scan von jedem Partikel aus zur Karte?
    s = posen_bewerten(log_feld, P, r_l, a_l)
    gew = gew * np.exp(SCHAERFE * (s - s.max()))
    gew = gew / gew.sum()
    n_eff = 1.0 / float(np.sum(gew ** 2))     # effektive Partikelanzahl
    if n_eff < NP / 2:
        P, gew = resampling(P, gew)
    return P, gew


# =====================================================================
#  STUFE C: ERKUNDUNG (Frontier-Exploration)
#  Frontier = freie Zelle direkt neben einer unbekannten Zelle (siehe
#  frontier_zellen in Stufe B: nicht direkt an einer Wand).
#  Eine Dijkstra-Suche vom Roboter aus liefert die Wegkosten zu ALLEN
#  Zellen. Daraus wird das beste Frontier-Cluster gewaehlt.
# =====================================================================
WURZEL2 = math.sqrt(2.0)
NACHBARN = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, WURZEL2), (-1, 1, WURZEL2), (1, -1, WURZEL2), (1, 1, WURZEL2)]


def welt_zu_grob(x, y):
    gx = int(math.floor(x / PZ)) + G // 2
    gy = int(math.floor(y / PZ)) + G // 2
    return min(max(gx, 0), G - 1), min(max(gy, 0), G - 1)


def grob_zu_welt(gx, gy):
    return ((gx - G // 2 + 0.5) * PZ, (gy - G // 2 + 0.5) * PZ)


def dijkstra(befahrbar, kosten, start):
    """Dijkstra vom Start zu allen befahrbaren Zellen des Planungsrasters.
    heapq = Warteschlange, die immer die Zelle mit den kleinsten Kosten liefert.
    Rueckgabe: Kosten-Array (inf = nicht erreichbar) und Vorgaenger-Liste."""
    frei = befahrbar.ravel().tolist()     # Listen sind in Python-Schleifen schneller
    k = kosten.ravel().tolist()
    dist = [math.inf] * (G * G)
    vor = [-1] * (G * G)
    s = start[0] * G + start[1]           # start = (zeile, spalte)
    dist[s] = 0.0
    schlange = [(0.0, s)]
    while schlange:
        d, i = heapq.heappop(schlange)
        if d > dist[i]:
            continue                      # veralteter Eintrag
        z, sp = divmod(i, G)
        for dz, ds, l in NACHBARN:
            zz, ss = z + dz, sp + ds
            if 0 <= zz < G and 0 <= ss < G:
                j = zz * G + ss
                if frei[j]:
                    nd = d + l * PZ * 0.5 * (k[i] + k[j])
                    if nd < dist[j]:
                        dist[j] = nd
                        vor[j] = i
                        heapq.heappush(schlange, (nd, j))
    return np.array(dist).reshape(G, G), vor


def planen(logodds, pose, besuchte_ziele, festes_ziel, radius, kontakt_punkte):
    """Frontier-Ziel und Pfad dorthin. Rueckgabe: (ziel, pfad, frontier_zellen, sperre)
    Ist ein Ziel festgehalten (festes_ziel) und gibt es dort noch eine erreichbare
    Frontier, bleibt es das Ziel (nur der Weg wird neu berechnet). Sonst wird das
    beste neue Cluster gewaehlt. ziel = None, wenn nichts erreichbar ist."""
    belegt = logodds > SCHWELLE_BELEGT
    frei = logodds < SCHWELLE_FREI
    unbekannt = ~belegt & ~frei
    # Fuer den Laser unsichtbare Hindernisse (Stellen, an denen der Roboter
    # festsass) werden fuer die PLANUNG als Wand behandelt (nicht in der Karte)
    if kontakt_punkte:
        hart = belegt.astype(np.uint8)
        for (kx, ky) in kontakt_punkte:
            cx, cy = welt_zu_zelle(kx, ky)
            cv2.circle(hart, (int(cx), int(cy)), 2, 1, -1)
        belegt = hart > 0
        unbekannt = unbekannt & ~belegt

    # 1) Hindernisse um den Roboterradius aufblaehen (cv2.dilate = "dicker machen")
    rz = max(1, int(round(radius / ZELLE)))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rz + 1, 2 * rz + 1))
    gesperrt = cv2.dilate(belegt.astype(np.uint8), kern) > 0
    # 2 x 2 Kartenzellen -> 1 Planungszelle (befahrbar, wenn eine davon befahrbar ist)
    befahrbar = (frei & ~gesperrt).reshape(G, 2, G, 2).any(axis=(1, 3))
    belegt_g = belegt.reshape(G, 2, G, 2).any(axis=(1, 3))

    # 2) Wandabstand-Zusatzkosten (Distanztransformation: Meter zur naechsten Wand)
    abstand = cv2.distanceTransform(np.where(belegt, 0, 255).astype(np.uint8), cv2.DIST_L2, 5) * ZELLE
    abstand_g = abstand.reshape(G, 2, G, 2).min(axis=(1, 3))
    kosten = 1.0 + WAND_GEWICHT * np.clip(1.0 - abstand_g / WAND_ABSTAND, 0.0, 1.0) ** 2

    # 3) Roboterumgebung freigeben, sonst ist er an der Wand "eingemauert"
    sx, sy = welt_zu_grob(pose[0], pose[1])
    gy_, gx_ = np.mgrid[0:G, 0:G]
    nah = (gx_ - sx) ** 2 + (gy_ - sy) ** 2 <= (START_FREI / PZ) ** 2
    befahrbar[nah & ~belegt_g] = True

    # 4) EINE Dijkstra-Suche zu allen Zellen
    dist, vor = dijkstra(befahrbar, kosten, (sy, sx))
    erreichbar = np.isfinite(dist)

    # 5) Frontiers finden und zu Clustern zusammenfassen (Flood-Fill:
    #    connectedComponents gibt jeder zusammenhaengenden Gruppe eine Nummer)
    front = frontier_zellen(belegt, frei, unbekannt)
    front_g = front.reshape(G, 2, G, 2).sum(axis=(1, 3))       # feine Frontier-Zellen je Planungszelle
    n_front = int(front.sum())
    anzahl, labels = cv2.connectedComponents((front_g > 0).astype(np.uint8), connectivity=8)
    # Zielzelle darf bis 0.4 m neben der Frontier liegen (man sieht sie von dort),
    # aber nicht hinter einer Wand: zweimal um 1 Zelle wachsen, nie in Wandzellen.
    labels_breit = labels.astype(np.uint16)
    for _ in range(2):
        labels_breit = np.where(belegt_g, 0, cv2.dilate(labels_breit, np.ones((3, 3), np.uint8)))
        labels_breit = np.maximum(labels_breit, labels.astype(np.uint16))

    # 6) Cluster bewerten: Entfernung * Besuchsstrafe / sqrt(Groesse)
    bestes = None
    fest = None                                      # Kandidat beim festgehaltenen Ziel
    for l in range(1, anzahl):
        kandidaten = (labels_breit == l) & erreichbar
        if not kandidaten.any():
            continue
        d_k = np.where(kandidaten, dist, np.inf)
        i = int(np.argmin(d_k))
        zy, zx = divmod(i, G)
        ziel = grob_zu_welt(zx, zy)
        besuche = sum(1 for b in besuchte_ziele
                      if math.hypot(b[0] - ziel[0], b[1] - ziel[1]) < BESUCH_RADIUS)
        if besuche >= MAX_BESUCHE:
            continue
        im_cluster = labels == l
        groesse = int(front_g[im_cluster].sum())
        if groesse < MIN_CLUSTER:
            continue                                 # 1-2 Zellen: Rauschen, kein Ziel
        wert = (float(d_k[zy, zx]) + 0.5) * (1.0 + 1.5 * besuche) / math.sqrt(groesse)
        if groesse < KLEIN_CLUSTER:
            wert *= 3.0                              # kleine Cluster extra bestrafen
        kandidat = {"wert": wert, "ziel": ziel, "index": i, "groesse": groesse}
        if festes_ziel is not None:
            abstand_fest = math.hypot(festes_ziel[0] - ziel[0], festes_ziel[1] - ziel[1])
            if abstand_fest < FEST_RADIUS and (fest is None or abstand_fest < fest["abstand"]):
                fest = dict(kandidat, abstand=abstand_fest)
        if bestes is None or wert < bestes["wert"]:
            bestes = kandidat
    if fest is not None:
        bestes = fest                                # gewaehltes Ziel wird weiter angefahren

    # Sperre fuer die Sichtlinienpruefung zum Wegpunkt: Waende + Roboterradius,
    # damit der Roboter beim Zielen auf den Punkt 2 m voraus keine Ecken schneidet
    sperre = gesperrt
    if bestes is None:
        return None, None, n_front, sperre

    # 7) Pfad: von der Zielzelle ueber die Vorgaenger zurueck zum Start
    pfad = []
    i = bestes["index"]
    while i != -1:
        z, sp = divmod(i, G)
        pfad.append(grob_zu_welt(sp, z))
        i = vor[i]
    pfad.reverse()
    return bestes, np.array(pfad), n_front, sperre


def sichtlinie_frei(a, b, sperre):
    laenge = math.hypot(b[0] - a[0], b[1] - a[1])
    n = max(2, int(laenge / 0.05) + 1)
    ix, iy = welt_zu_zelle(np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n))
    drin = in_karte(ix, iy)
    return not sperre[iy[drin], ix[drin]].any()


def wegpunkt_bestimmen(pfad, pose, sperre):
    """Punkt ca. 0.8 m voraus auf dem Pfad, ohne Abkuerzung durch Waende."""
    d = np.hypot(pfad[:, 0] - pose[0], pfad[:, 1] - pose[1])
    i = int(np.argmin(d))
    j, laenge = i, 0.0
    while j + 1 < len(pfad) and laenge < VORAUS:
        laenge += math.hypot(pfad[j + 1, 0] - pfad[j, 0], pfad[j + 1, 1] - pfad[j, 1])
        j += 1
    while j > i + 1 and not sichtlinie_frei(pose, pfad[j], sperre):
        j -= 1
    # Mindestens 0.3 m Abstand (ausser am Pfadende): ein Wegpunkt direkt unter
    # dem Roboter haette einen zufaelligen Winkel -> endloses Drehen.
    while j + 1 < len(pfad) and d[j] < 0.3:
        j += 1
    return (float(pfad[j, 0]), float(pfad[j, 1])), j == len(pfad) - 1


# =====================================================================
#  STUFE D: FAHREN UND SICHERHEIT
#  Fuer die Sicherheit werden die ROHEN Laserwerte benutzt (kein Median).
# =====================================================================
def schlauch_abstand(r_roh, winkel, rmax):
    """Abstand zum naechsten Hindernis im Fahrschlauch (Breite 2 * 0.35 m) vor uns."""
    ok = np.isfinite(r_roh)
    px = r_roh[ok] * np.cos(winkel[ok])
    py = r_roh[ok] * np.sin(winkel[ok])
    im = (px > 0) & (np.abs(py) <= SCHLAUCH)
    return float(px[im].min()) if im.any() else rmax


def freiere_seite(r_roh, winkel):
    """+1 = links ist mehr Platz, -1 = rechts."""
    r = np.where(np.isinf(r_roh), 3.0, np.minimum(r_roh, 3.0))
    links = np.nanmean(r[winkel > 0.2]) if np.any(~np.isnan(r[winkel > 0.2])) else 0.0
    rechts = np.nanmean(r[winkel < -0.2]) if np.any(~np.isnan(r[winkel < -0.2])) else 0.0
    return 1 if links >= rechts else -1


def naechstes_hindernis_seite(r_roh, winkel):
    """Auf welcher Seite liegt der naechste Laserpunkt? (+1 links, -1 rechts)"""
    r = np.where(np.isfinite(r_roh), r_roh, np.inf)
    i = int(np.argmin(r))
    return 1 if winkel[i] > 0 else -1


def bremsprofil(d_frei):
    """Hoechste Geschwindigkeit, mit der wir vor HALT_ABSTAND noch stehen bleiben:
    Weg = v * Reaktionszeit + v^2 / (2 * Bremsverzoegerung)  -> nach v aufgeloest."""
    rest = max(0.0, d_frei - HALT_ABSTAND)
    ar = BREMS * REAKTION
    return math.sqrt(ar * ar + 2.0 * BREMS * rest) - ar


def abstossung(r_roh, winkel):
    """Virtual Force Field: jeder Laserpunkt naeher als 0.55 m stoesst ab, umso
    staerker, je naeher er ist (1/r - 1/0.55 m). Laengenbegrenzt, damit die
    Anziehung zum Wegpunkt immer gewinnt (sonst Kreisfahren/Zittern)."""
    ok = np.isfinite(r_roh) & (r_roh < ABSTOSS_RADIUS)
    if not ok.any():
        return 0.0, 0.0
    r, a = r_roh[ok], winkel[ok]
    staerke = (1.0 / r - 1.0 / ABSTOSS_RADIUS) * ABSTOSS_K
    fx = -float(np.sum(staerke * np.cos(a)))
    fy = -float(np.sum(staerke * np.sin(a)))
    betrag = math.hypot(fx, fy)
    if betrag > ABSTOSS_MAX:
        fx, fy = fx * ABSTOSS_MAX / betrag, fy * ABSTOSS_MAX / betrag
    return fx, fy


def fahren(pose, wegpunkt, r_roh, winkel, rmax, z):
    """Bahnregelung: Zielen auf den Wegpunkt 2 m voraus (Targeting) plus Virtual
    Force Field. z = Zustand (dict): Drehrichtung, Ausweichseite.
    Rueckgabe: v, w, blockiert"""
    x, y, th = pose
    dx, dy = wegpunkt[0] - x, wegpunkt[1] - y
    ziel_winkel = winkel_norm(math.atan2(dy, dx) - th)    # Richtung zum Wegpunkt (Roboter-System)
    d_frei = schlauch_abstand(r_roh, winkel, rmax)

    # a) Wegpunkt liegt HINTER dem Roboter: auf der Stelle drehen (Hysterese,
    #    Drehrichtung merken). Sonst wird im Bogen gefahren, nicht gedreht.
    if z["dreh"] == 0 and abs(ziel_winkel) > DREH_START:
        z["dreh"] = 1 if ziel_winkel > 0 else -1
    if z["dreh"] != 0 and abs(ziel_winkel) < DREH_ENDE:
        z["dreh"] = 0
    if z["dreh"] != 0:
        z["ausweich"] = 0
        return 0.0, z["dreh"] * W_DREH, False

    # b) Hindernis im Fahrschlauch: anhalten und zur freieren Seite drehen
    if d_frei <= HALT_ABSTAND:
        if z["ausweich"] == 0:
            z["ausweich"] = freiere_seite(r_roh, winkel)
        return 0.0, z["ausweich"] * W_DREH, True
    z["ausweich"] = 0

    # c) Kraftfeld: Anziehung (Einheitsvektor zum Wegpunkt) + Abstossung (Nahfeld)
    fx, fy = abstossung(r_roh, winkel)
    richtung = math.atan2(math.sin(ziel_winkel) + fy, math.cos(ziel_winkel) + fx)
    w = max(-W_MAX, min(W_MAX, K_W * richtung))
    v = V_MAX * max(0.0, math.cos(richtung))    # Kurve: langsamer, aber weiterfahren
    v = min(v, bremsprofil(d_frei))
    v = max(v, V_MIN)                           # nie ganz stehen bleiben (Schleichfahrt)
    return v, w, False


def ohne_weg(r_roh, winkel, rmax, z):
    """Kein Weg gefunden (z.B. zu nah an der Wand): langsam raus oder drehen."""
    if schlauch_abstand(r_roh, winkel, rmax) >= 0.9:
        return V_MIN, 0.0
    if z["ausweich"] == 0:
        z["ausweich"] = freiere_seite(r_roh, winkel)
    return 0.0, z["ausweich"] * 0.6


def hinten_frei(logodds, pose):
    """Zeigt die Karte hinter dem Roboter freien Raum (fuer das Rueckwaertsfahren)?"""
    xs, ys = np.meshgrid(np.arange(-0.65, -0.05, 0.05), np.arange(-0.3, 0.31, 0.1))
    c, s = math.cos(pose[2]), math.sin(pose[2])
    ix, iy = welt_zu_zelle(pose[0] + c * xs - s * ys, pose[1] + s * xs + c * ys)
    drin = in_karte(ix, iy)
    if not drin.all():
        return False
    l = logodds[iy, ix]
    return (not np.any(l > SCHWELLE_BELEGT)) and np.mean(l < SCHWELLE_FREI) >= 0.5


# =====================================================================
#  STUFE E: AUSWERTUNG (erst NACH der Erkundung, nur zum Vergleich)
# =====================================================================
def referenz_laden(url):
    import urllib.request
    with urllib.request.urlopen(url, timeout=10) as antwort:
        daten = np.frombuffer(antwort.read(), np.uint8)
    return cv2.imdecode(daten, cv2.IMREAD_GRAYSCALE)


def karte_vergleichen(logodds, ref_bild, px_pro_m):
    """Eigene Waende per Drehung + Verschiebung auf die Referenz legen.
    Rueckgabe: (Aehnlichkeit, Abdeckung, Winkel in Grad, gespiegelt)."""
    # Referenz-Waende auf das 0.10-m-Raster bringen
    f = px_pro_m * ZELLE
    hoehe, breite = int(round(ref_bild.shape[0] / f)), int(round(ref_bild.shape[1] / f))
    wand = (ref_bild < 128).astype(np.float32)
    ref_wand = cv2.resize(wand, (breite, hoehe), interpolation=cv2.INTER_AREA) > 0.15
    ref_abstand = cv2.distanceTransform(np.where(ref_wand, 0, 255).astype(np.uint8), cv2.DIST_L2, 5)
    ref_feld = np.exp(-ref_abstand ** 2 / (2 * 1.5 ** 2)).astype(np.float32)

    # Eigene Wandzellen als Punkte (Bildzeile zaehlt nach unten -> y umdrehen)
    iy, ix = np.nonzero(logodds > SCHWELLE_BELEGT)
    if len(ix) < 20:
        return None
    px0, py0 = ix - ix.mean(), (N - 1 - iy) - (N - 1 - iy).mean()

    def ausrichten(grad, spiegeln):
        a = math.radians(grad)
        qx = -px0 if spiegeln else px0
        rx = math.cos(a) * qx - math.sin(a) * py0
        ry = math.sin(a) * qx + math.cos(a) * py0
        cx = np.round(rx - rx.min()).astype(int)
        cy = np.round(ry - ry.min()).astype(int)
        if cy.max() >= hoehe or cx.max() >= breite:
            return -1.0, None
        vorlage = np.zeros((cy.max() + 1, cx.max() + 1), np.float32)
        vorlage[cy, cx] = 1.0
        ergebnis = cv2.matchTemplate(ref_feld, vorlage, cv2.TM_CCORR)
        _, wert, _, ort = cv2.minMaxLoc(ergebnis)
        return wert / vorlage.sum(), (cx + ort[0], cy + ort[1])

    bester = (-1.0, 0, False)
    for spiegeln in (False, True):
        for grad in range(0, 360, 3):
            wert, _ = ausrichten(grad, spiegeln)
            if wert > bester[0]:
                bester = (wert, grad, spiegeln)
    _, grad0, spiegeln = bester
    for grad in np.arange(grad0 - 3, grad0 + 3.01, 0.5):
        wert, _ = ausrichten(grad, spiegeln)
        if wert >= bester[0]:
            bester = (wert, grad, spiegeln)
    _, grad, spiegeln = bester
    _, (qx, qy) = ausrichten(grad, spiegeln)

    # Aehnlichkeit: Anteil eigener Wandzellen hoechstens 0.2 m neben einer echten Wand
    aehnlichkeit = float(np.mean(ref_abstand[qy, qx] <= 2.0))
    # Abdeckung: Anteil echter Wandzellen hoechstens 0.2 m neben einer eigenen Wand
    eigene = np.full((hoehe, breite), 255, np.uint8)
    eigene[qy, qx] = 0
    eigen_abstand = cv2.distanceTransform(eigene, cv2.DIST_L2, 5)
    abdeckung = float(np.mean(eigen_abstand[ref_wand] <= 2.0))
    return aehnlichkeit, abdeckung, float(grad), spiegeln


def auswertung(logodds):
    print("=== AUSWERTUNG (Referenzkarten erst jetzt geladen) ===")
    for name, px_pro_m in REFERENZEN:
        try:
            ref = referenz_laden(REF_BASIS + name)
            if ref is None:
                raise ValueError("Bild nicht lesbar")
            erg = karte_vergleichen(logodds, ref, px_pro_m)
            if erg is None:
                print(name, ": eigene Karte hat zu wenig Waende")
                continue
            print(f"{name}: Aehnlichkeit {100 * erg[0]:.1f} %  Abdeckung {100 * erg[1]:.1f} %  "
                  f"(Drehung {erg[2]:.1f} Grad, gespiegelt={erg[3]})")
        except Exception as fehler:          # z.B. kein Internet: nicht abstuerzen
            print(name, ": Laden/Vergleich fehlgeschlagen:", fehler)


# =====================================================================
#  STUFE F: ANZEIGE UND DIAGNOSE
# =====================================================================
def gui_matrix():
    """Abbildung Kartenzelle (Spalte ix, Zeile iy) -> Pixel (u, v) im WebGUI-Bild.
    WebGUI.poseToMap rechnet Weltkoordinaten in Pixel um. Aus drei Aufrufen
    (Punkt (0,0), 1 m in x, 1 m in y) ergeben sich Richtung und Massstab der
    Weltachsen im Bild. Annahme: Der Roboter startet mit Blick in Welt-x-Richtung
    (Gierwinkel 0), dann sind Karten- und Weltachsen parallel. Die Startposition
    selbst kennt das Programm nicht (nur relative Odometrie) -> Start = Bildmitte.
    Gibt None zurueck, wenn poseToMap fehlt oder unplausible Werte liefert."""
    try:
        p0 = WebGUI.poseToMap(0.0, 0.0, 0.0)
        p1 = WebGUI.poseToMap(1.0, 0.0, 0.0)
        p2 = WebGUI.poseToMap(0.0, 1.0, 0.0)
        ex = (float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1]))   # Pixel pro Meter in x
        ey = (float(p2[0]) - float(p0[0]), float(p2[1]) - float(p0[1]))   # Pixel pro Meter in y
    except Exception:
        return None
    if not (5.0 < math.hypot(*ex) < 200.0 and 5.0 < math.hypot(*ey) < 200.0):
        return None
    u0, v0 = BILD_B / 2.0, BILD_H / 2.0                # Startposition = Bildmitte
    a = (0.5 - MITTE) * ZELLE                          # Zellmitte -> Meter relativ zum Start
    return np.array([[ex[0] * ZELLE, ey[0] * ZELLE, u0 + a * (ex[0] + ey[0])],
                     [ex[1] * ZELLE, ey[1] * ZELLE, v0 + a * (ex[1] + ey[1])]], np.float32)


def karte_anzeigen(logodds, pose):
    """Graustufenbild 970 x 1500: 255 frei, 0 belegt, 127 unbekannt.
    Mit poseToMap ist die Karte so ausgerichtet wie die Referenzkarte."""
    if not hasattr(WebGUI, "setUserMap"):
        return
    grau = np.full((N, N), 127, np.uint8)
    grau[logodds < SCHWELLE_FREI] = 255
    grau[logodds > SCHWELLE_BELEGT] = 0
    rx, ry = welt_zu_zelle(pose[0], pose[1])
    cv2.circle(grau, (int(rx), int(ry)), 2, 60, -1)       # Roboter (dunkelgrau)
    if GUI_M is not None:
        bild = cv2.warpAffine(grau, GUI_M, (BILD_B, BILD_H), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=127)
    else:                                                  # Ersatz: mittig, y nach oben
        grau = np.flipud(grau)
        groesse = int(N * ZELLE * 23.53)
        gross = cv2.resize(grau, (groesse, groesse), interpolation=cv2.INTER_NEAREST)
        bild = np.full((BILD_H, BILD_B), 127, np.uint8)
        oben, links = (BILD_H - groesse) // 2, (BILD_B - groesse) // 2
        bild[oben:oben + groesse, links:links + groesse] = gross
    WebGUI.setUserMap(bild)


# =====================================================================
#  HAUPTSCHLEIFE (Startwerte, dann 30 Mal pro Sekunde derselbe Ablauf)
# =====================================================================
# Kartenursprung = Startpose (0, 0, 0). Von HAL.getOdom() wird NUR die relative
# Bewegung zwischen zwei Zyklen benutzt (der absolute Wert nie).
odom_alt = odom_lesen()

logodds = np.zeros((N, N), np.float32)          # Karte: alles unbekannt (0)
P = np.zeros((NP, 3))                           # Partikel (x, y, theta) im Kartensystem
P[:, :2] = zufall.normal(0.0, 0.02, (NP, 2))
P[:, 2] = zufall.normal(0.0, 0.01, NP)
gew = np.full(NP, 1.0 / NP)                     # Gewichte der Partikel
pose_pf, streu_pos, streu_w = schaetzung(P, gew)
pose = (0.0, 0.0, 0.0)
bewegung = (0.0, 0.0, 0.0)                      # Bewegung seit dem letzten PF-Update

r_roh, winkel, rmax = laser_lesen()
r_med = median3(r_roh)
karte_eintragen(logodds, pose, r_med, winkel, rmax)
frei_zellen = freie_zellen_zaehlen(logodds)
eintrag_pose = pose                             # Pose beim letzten Karteneintrag

lo_pose = (0.0, 0.0, 0.0)                       # Laser-Odometrie-Pose
r_letzt = r_roh.copy()                          # zuletzt verarbeiteter Scan
rad_seit_scan = (0.0, 0.0, 0.0)                 # Rad-Bewegung seit dem letzten Scan
scans = 1                                       # Anzahl verarbeiteter Scans
key_pose = lo_pose
key_feld = schluesselscan_feld(*scanpunkte(r_med, winkel, KEY_MAX))

plan = None                                     # aktuelles Ziel (dict) oder None
pfad = None
sperre = np.zeros((N, N), bool)
n_front = -1
plan_zaehler = PLAN_TAKT                        # sofort planen
besuchte_ziele = []
kontakt_punkte = []                             # Stellen, an denen der Roboter festsass
fehlplanungen, fehl_weg, fehl_dreh = 0, 0.0, 0.0
weg_seit_eintrag = 0.0
erkundungsweg = 0.0
fahr_zustand = {"dreh": 0, "ausweich": 0}

ref_pos, ref_w = pose, pose[2]                  # Festsitz-Erkennung
rad_weg, rad_dreh = 0.0, 0.0
still_ref, still_scans = pose, 0
befreiung = None

v, w = 0.0, 0.0
wegpunkt = None
status = "erkunden"
zyklus = 0
rechen_ms, rechen_max = 0.0, 0.0
start_zeit = time.time()
GUI_M = gui_matrix()                            # Kartenzelle -> Pixel der Anzeige
print("Start: Erkundung beginnt. HAL.getPose3d() wird nicht verwendet.")
print(f"Laser: {len(r_roh)} Werte, minAngle={float(HAL.getLaserData().minAngle):.3f}, "
      f"maxAngle={float(HAL.getLaserData().maxAngle):.3f}, maxRange={rmax:.1f} m | "
      f"Anzeige: {'Ausrichtung per poseToMap' if GUI_M is not None else 'zentriert (poseToMap fehlt)'}")

while True:
    t0 = time.time()

    if status == "fertig":                      # Erkundung vorbei: stehen bleiben
        HAL.setV(0.0)
        HAL.setW(0.0)
        Frequency.tick(30)
        continue

    # ---------- Sensoren lesen ----------------------------------------
    odom_neu = odom_lesen()
    r_roh, winkel, rmax = laser_lesen()
    d_rad = relativ(odom_alt, odom_neu)         # Rad-Bewegung seit letztem Zyklus
    odom_alt = odom_neu
    rad_seit_scan = verknuepfen(rad_seit_scan, d_rad)   # Rad-Bewegung seit dem letzten Scan
    rad_schritt = math.hypot(d_rad[0], d_rad[1])
    erkundungsweg += rad_schritt
    weg_seit_eintrag += rad_schritt

    # Der Laser liefert nur etwa 5 neue Scans pro Sekunde (Simzeit), die Schleife
    # laeuft viel oefter. Ein alter Scan passt nicht mehr zur aktuellen Odometrie
    # (der Roboter ist schon weiter). Deshalb laufen Laser-Odometrie, Partikelfilter
    # und Karteneintrag NUR bei einem neuen Scan; dazwischen zaehlt die Rad-Odometrie.
    neuer_scan = not np.array_equal(r_roh, r_letzt, equal_nan=True)

    if neuer_scan:
        r_letzt = r_roh.copy()
        scans += 1
        r_med = median3(r_roh)

        # ---------- B1: Laser-Odometrie -------------------------------
        lo_vorher = verknuepfen(lo_pose, rad_seit_scan)   # Vorhersage mit der Rad-Odometrie
        rad_seit_scan = (0.0, 0.0, 0.0)
        rel = relativ(key_pose, lo_vorher)          # Lage relativ zum Schluesselscan
        px, py = scanpunkte(r_med, winkel, KEY_MAX)
        neuer_key = False
        if len(px) >= 20:
            w_best, guete = drehung_suchen(key_feld, px, py, rel[0], rel[1], rel[2])
            if guete > KEY_GUETE:
                lo_neu = (lo_vorher[0], lo_vorher[1], winkel_norm(key_pose[2] + w_best))
            else:
                lo_neu, neuer_key = lo_vorher, True
            if math.hypot(rel[0], rel[1]) > KEY_WECHSEL_WEG or abs(w_best) > KEY_WECHSEL_DREH:
                neuer_key = True
        else:
            lo_neu = lo_vorher
        if neuer_key and len(px) >= 20:
            key_pose, key_feld = lo_neu, schluesselscan_feld(px, py)
        d_lo = relativ(lo_pose, lo_neu)
        lo_pose = lo_neu
        bewegung = verknuepfen(bewegung, d_lo)      # aufsummieren bis zum naechsten PF-Update

        # ---------- B2: Partikelfilter + A: Karte ---------------------
        if math.hypot(bewegung[0], bewegung[1]) >= UPDATE_WEG or abs(bewegung[2]) >= UPDATE_DREH:
            feld_und_rand = log_feld_berechnen(logodds)
            r_l, a_l = lokalisierungsstrahlen(r_med, winkel)
            P, gew = pf_update(P, gew, bewegung, feld_und_rand, r_l, a_l)
            bewegung = (0.0, 0.0, 0.0)
            pose_pf, streu_pos, streu_w = schaetzung(P, gew)
            seit = relativ(eintrag_pose, pose_pf)      # Bewegung seit dem letzten Eintrag
            genug_bewegt = math.hypot(seit[0], seit[1]) >= EINTRAG_WEG or abs(seit[2]) >= EINTRAG_DREH
            sicher = streu_pos <= SICHER_POS and streu_w <= SICHER_W
            if genug_bewegt and (sicher or frei_zellen < MIN_FREI or weg_seit_eintrag >= NACHTRAG_WEG):
                karte_eintragen(logodds, pose_pf, r_med, winkel, rmax)
                frei_zellen = freie_zellen_zaehlen(logodds)
                weg_seit_eintrag = 0.0
                eintrag_pose = pose_pf

    # aktuelle Pose: Partikelfilter + Bewegung seit dem letzten Update + Rad-Odometrie
    # seit dem letzten Scan
    pose = verknuepfen(verknuepfen(pose_pf, bewegung), rad_seit_scan)

    # ---------- C: Planung --------------------------------------------
    plan_zaehler += 1
    if plan_zaehler >= PLAN_TAKT and befreiung is None:
        plan_zaehler = 0
        festes = plan["ziel"] if plan else None  # gewaehltes Ziel festhalten
        plan, pfad, n_front, sperre = planen(logodds, pose, besuchte_ziele, festes,
                                             ROBOTER_RADIUS, kontakt_punkte)
        if plan is None:                        # zweiter Versuch mit kleinerem Radius
            plan, pfad, n_front, sperre = planen(logodds, pose, besuchte_ziele, festes,
                                                 NOT_FAKTOR * ROBOTER_RADIUS, kontakt_punkte)
        if plan is None:
            fehlplanungen += 1
        else:
            fehlplanungen, fehl_weg, fehl_dreh = 0, 0.0, 0.0
        # Ende der Erkundung? (ohne weltspezifische Schwellwerte)
        if frei_zellen >= MIN_FREI and (
                n_front == 0
                or (fehlplanungen >= 3 and n_front < 0.03 * frei_zellen)
                or fehl_dreh >= 4 * math.pi or fehl_weg >= 3.0):
            status = "auswertung"
    if plan is None:
        fehl_weg += rad_schritt
        fehl_dreh += abs(d_rad[2])

    # ---------- D: Fahren ---------------------------------------------
    if status == "auswertung":
        v, w = 0.0, 0.0
    elif befreiung is not None:                 # Befreiungsmanoever laeuft
        if neuer_scan:
            befreiung["scans"] += 1
        if befreiung["phase"] == "rueck":
            v, w = -0.15, 0.0
            befreiung["weg"] += rad_schritt
            if befreiung["weg"] >= 0.25 or befreiung["scans"] > RUECK_MAX_SCANS:
                befreiung["phase"] = "dreh"
        else:
            v, w = 0.0, befreiung["richtung"] * 0.6
            befreiung["dreh"] += abs(d_rad[2])
            if befreiung["dreh"] >= 0.9 or befreiung["scans"] > DREH_MAX_SCANS:
                befreiung = None
                plan_zaehler = PLAN_TAKT
                ref_pos, ref_w, still_ref = pose, pose[2], pose
                rad_weg, rad_dreh, still_scans = 0.0, 0.0, 0
    elif plan is not None:
        wegpunkt, _ = wegpunkt_bestimmen(pfad, pose, sperre)
        v, w, blockiert = fahren(pose, wegpunkt, r_roh, winkel, rmax, fahr_zustand)
        if math.hypot(plan["ziel"][0] - pose[0], plan["ziel"][1] - pose[1]) < ZIEL_ERREICHT:
            besuchte_ziele.append(plan["ziel"])  # Ziel erreicht -> merken, sofort neues Ziel
            plan, plan_zaehler = None, PLAN_TAKT
        elif blockiert:
            plan_zaehler = max(plan_zaehler, PLAN_TAKT - 3)
    else:
        wegpunkt = None
        v, w = ohne_weg(r_roh, winkel, rmax, fahr_zustand)

    # ---------- D: Festsitz-Erkennung (Radweg und Scans statt Zyklen) --
    if befreiung is None and status == "erkunden":
        rad_weg += rad_schritt
        rad_dreh += abs(d_rad[2])
        if math.hypot(pose[0] - ref_pos[0], pose[1] - ref_pos[1]) >= 0.10:
            ref_pos, ref_w, rad_weg, rad_dreh = pose, pose[2], 0.0, 0.0
        if abs(winkel_norm(pose[2] - ref_w)) >= math.pi / 2:   # echte grosse Drehung
            ref_w, rad_dreh = pose[2], 0.0
        if abs(v) > 0.05 or abs(w) > 0.1:       # Bewegung befohlen ...
            if (math.hypot(pose[0] - still_ref[0], pose[1] - still_ref[1]) < 0.03
                    and abs(winkel_norm(pose[2] - still_ref[2])) < 0.05):
                if neuer_scan:
                    still_scans += 1            # ... aber Pose steht still (gezaehlt in Scans)
            else:
                still_ref, still_scans = pose, 0
        else:
            still_ref, still_scans = pose, 0
        drehung_blockiert = rad_dreh >= 2.0 and abs(winkel_norm(pose[2] - ref_w)) < 0.4
        if rad_weg >= 0.5 or drehung_blockiert or still_scans >= STILL_SCANS:
            grund = "Kontakt/Zittern" if rad_weg >= 0.5 else (
                "Drehung blockiert" if drehung_blockiert else "steht still")
            print("Festsitz erkannt (", grund, ") -> Befreiung")
            # Die Stelle fuer die Planung sperren: naechster Laserpunkt, wenn er nah
            # ist, sonst 0.4 m in Fahrtrichtung (Hindernis, das der Laser nicht sieht)
            i_nah = int(np.argmin(np.where(np.isfinite(r_roh), r_roh, np.inf)))
            if r_roh[i_nah] < 0.6:
                a_nah = pose[2] + winkel[i_nah]
                kontakt_punkte.append((pose[0] + r_roh[i_nah] * math.cos(a_nah),
                                       pose[1] + r_roh[i_nah] * math.sin(a_nah)))
            elif grund != "Drehung blockiert":
                vz = 1.0 if v >= 0 else -1.0
                kontakt_punkte.append((pose[0] + vz * 0.4 * math.cos(pose[2]),
                                       pose[1] + vz * 0.4 * math.sin(pose[2])))
            befreiung = {"phase": "rueck" if hinten_frei(logodds, pose) else "dreh",
                         "richtung": -naechstes_hindernis_seite(r_roh, winkel),
                         "weg": 0.0, "dreh": 0.0, "scans": 0}
            fahr_zustand = {"dreh": 0, "ausweich": 0}

    HAL.setV(v)
    HAL.setW(w)

    # ---------- F: Anzeige und Diagnose -------------------------------
    rechen_ms = 1000.0 * (time.time() - t0)
    rechen_max = max(rechen_max, rechen_ms)
    if zyklus % ANZEIGE_TAKT == 0:
        karte_anzeigen(logodds, pose)
        wp = "-" if wegpunkt is None else f"({wegpunkt[0]:.1f},{wegpunkt[1]:.1f})"
        zl = "-" if plan is None else f"({plan['ziel'][0]:.1f},{plan['ziel'][1]:.1f})"
        print(f"[{zyklus:6d}] pose=({pose[0]:6.2f},{pose[1]:6.2f},{math.degrees(pose[2]):5.0f}deg) "
              f"streu={streu_pos:.3f}m/{math.degrees(streu_w):.1f}deg wp={wp} ziel={zl} "
              f"v={v:.2f} w={w:.2f} frei={frei_zellen} front={n_front} "
              f"weg={erkundungsweg:.1f}m scans={scans} rechen={rechen_ms:.1f}/{rechen_max:.1f}ms "
              f"status={status}" + ("" if befreiung is None else " BEFREIUNG"))
        rechen_max = 0.0

    if status == "auswertung":                  # E: erst JETZT Referenzkarten laden
        HAL.setV(0.0)
        HAL.setW(0.0)
        print(f"Erkundung beendet nach {time.time() - start_zeit:.0f} s (Echtzeit), "
              f"Weg {erkundungsweg:.1f} m, {frei_zellen} freie Zellen, {n_front} Rest-Frontier-Zellen")
        karte_anzeigen(logodds, pose)
        auswertung(logodds)
        status = "fertig"

    zyklus += 1
    Frequency.tick(30)
