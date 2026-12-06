"""
Características del agente 2 (duelo) para la red: features_duelo(obs, yo, paso) -> 31 valores float32.

Todo es relativo a mi serpiente (izquierda / recto / derecha). Es la MISMA información que usa B3
(analizar_acciones), pero aquí no hay reglas: la red aprende a combinarla.

  [0:17]   las 17 del agente 1, calculadas con el cuerpo del rival como pared
  [17:20]  riesgo de choque de cabeza por acción (el rival puede llegar y mide >= que yo)
  [20:23]  llego antes a la fruta por acción (o a la vez siendo más largo)
  [23:26]  territorio por acción: celdas a las que llego antes que el rival / celdas del tablero
  [26]     diferencia de longitud (yo − rival) / 10, recortada a [−1, 1]
  [27:31]  cabeza del rival delante / detrás / a la izquierda / a la derecha (como la fruta en el agente 1)

'paso' (número de paso de la partida) no se usa todavía: queda para el experimento de "pasos restantes".
"""

import os
import sys

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente2.agentes import analizar_acciones
from utils.features import extract_features
from utils.tablero import DIRS, desplazamiento

N_FEATURES_DUELO = 31


def features_duelo(obs, yo, paso=0):
    h, w = int(obs["height"]), int(obs["width"])
    acciones, ctx = analizar_acciones(obs, yo)
    p, tab, rival = ctx["p"], ctx["tab"], ctx["rival"]
    cabeza, d = tab["cuerpo"][0], tab["dir"]

    f = np.zeros(N_FEATURES_DUELO, dtype=np.float32)
    f[0:17] = extract_features(p, h, w, ("bfs", "cola"))    # p ya lleva al rival en board_map
    for a, x in enumerate(acciones):
        if x is None:                                         # choca: ya lo dice f[a] = 1
            continue
        f[17 + a] = x["riesgo"]
        f[20 + a] = x["llego_antes"]
        f[23 + a] = x["territorio"] / (h * w)
    f[26] = np.clip((len(tab["cuerpo"]) - len(rival)) / 10, -1, 1)

    if rival:                                                 # cabeza rival en coordenadas de mi serpiente
        dr, dc = desplazamiento(cabeza, rival[0], tab)
        fr, fc = DIRS[d]
        rr, rc = DIRS[(d + 1) % 4]
        delante = dr * fr + dc * fc
        derecha = dr * rr + dc * rc
        f[27], f[28] = delante > 0, delante < 0
        f[29], f[30] = derecha < 0, derecha > 0
    return f
