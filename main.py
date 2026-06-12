import cv2
import numpy as np
from alg import zakres_min, zakres_max, wytnij_tlo

tlo_bgr = cv2.imread("tlo.jpg")
wiersze_tla, kolumny_tla, _ = tlo_bgr.shape
tlo_hsv = cv2.cvtColor(tlo_bgr, cv2.COLOR_BGR2HSV)

film = cv2.VideoCapture("python.mp4")
sukces, klatka_bgr = film.read()
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
wys, szer, szybkosc = int(film.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(film.get(cv2.CAP_PROP_FRAME_WIDTH)), film.get(cv2.CAP_PROP_FPS)
zapis = cv2.VideoWriter('bez_tla.mp4', fourcc, szybkosc, (szer, wys))

# --- TUTAJ OBLICZAMY PROGI RAZ PRZED PĘTLĄ ---
k = 4  # Twoja stała czułości
h_min = zakres_min(tlo_hsv, wiersze_tla, kolumny_tla, 0, k)
h_max = zakres_max(tlo_hsv, wiersze_tla, kolumny_tla, 0, k)
s_min = zakres_min(tlo_hsv, wiersze_tla, kolumny_tla, 1, k)
s_max = zakres_max(tlo_hsv, wiersze_tla, kolumny_tla, 1, k)
v_min = zakres_min(tlo_hsv, wiersze_tla, kolumny_tla, 2, k)
v_max = zakres_max(tlo_hsv, wiersze_tla, kolumny_tla, 2, k)

while sukces:
    wiersze_klatki, kolumny_klatki, _ = klatka_bgr.shape
    klatka_hsv = cv2.cvtColor(klatka_bgr, cv2.COLOR_BGR2HSV)
    
    # Przekazujemy dokładnie 10 argumentów (w tym 6 wyliczonych progów)
    klatka_przetworzona = wytnij_tlo(
        klatka_bgr, klatka_hsv, wiersze_klatki, kolumny_klatki, 
        h_min, h_max, s_min, s_max, v_min, v_max
    )
    
    zapis.write(klatka_przetworzona)
    sukces, klatka_bgr = film.read()

film.release()
zapis.release()
print("Rendering zakończony sukcesem!")