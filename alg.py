import numpy as np
from numba import njit

@njit
def srednia(macierz, wiersze, kolumny, kanal):
    suma = 0.0
    for x in range(wiersze):
        for y in range(kolumny):
            suma += macierz[x, y, kanal]
    return suma / (wiersze * kolumny)

@njit
def odchylenie(macierz, wiersze, kolumny, kanal):
    srednia_wrt = srednia(macierz, wiersze, kolumny, kanal)
    suma_kwadratow_roznic = 0.0
    for x in range(wiersze):
        for y in range(kolumny):
            suma_kwadratow_roznic += (macierz[x, y, kanal] - srednia_wrt) ** 2
    return (suma_kwadratow_roznic / (wiersze * kolumny)) ** 0.5

@njit
def zakres_min(macierz, wiersze, kolumny, kanal, k):
    wynik = int(srednia(macierz, wiersze, kolumny, kanal) - k * odchylenie(macierz, wiersze, kolumny, kanal))
    if wynik < 0: return 0
    return wynik

@njit
def zakres_max(macierz, wiersze, kolumny, kanal, k):
    wynik = int(srednia(macierz, wiersze, kolumny, kanal) + k * odchylenie(macierz, wiersze, kolumny, kanal))
    if wynik > 255: return 255
    return wynik

@njit
def wytnij_tlo(macierz_zdjecia_bgr, macierz_zdjecia_hsv, wiersze_zdjecia, kolumny_zdjecia, h_min, h_max, s_min, s_max, v_min, v_max):
    wynik = np.zeros((wiersze_zdjecia, kolumny_zdjecia, 3), dtype=np.uint8)
    
    for x in range(wiersze_zdjecia):
        for y in range(kolumny_zdjecia):
            h = macierz_zdjecia_hsv[x, y, 0]
            s = macierz_zdjecia_hsv[x, y, 1]
            v = macierz_zdjecia_hsv[x, y, 2]
            
            if (h_min <= h <= h_max) and (s_min <= s <= s_max) and (v_min <= v <= v_max):
                continue
            else:
                wynik[x, y, 0] = macierz_zdjecia_bgr[x, y, 0]
                wynik[x, y, 1] = macierz_zdjecia_bgr[x, y, 1]
                wynik[x, y, 2] = macierz_zdjecia_bgr[x, y, 2]
                
    return wynik