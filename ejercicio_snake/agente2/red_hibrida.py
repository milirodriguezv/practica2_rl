"""
Fase E (paso 4c, PLAN.md 6.5): red híbrida CNN + MLP para el agente 2.

  vista_egocentrica(obs, yo)        el tablero visto desde mi cabeza: (6, 15, 15) float32
  features_hibridas(obs, yo, paso)  vector plano = [31 características del duelo, vista aplanada] (1381)
  RedHibrida                        CNN pequeña sobre la vista + las 31 características -> MLP -> 3 valores Q

La observación es UN vector plano y la red lo separa dentro de forward: así dqn.py (buffer, train_step)
y DuelEnv no cambian.

Vista egocéntrica: ventana de 15x15 centrada en mi cabeza (celda (7, 7)) y GIRADA para que "delante"
quede siempre arriba. Como las acciones son relativas (izquierda / recto / derecha), lo que está a mi
izquierda aparece siempre a la izquierda de la imagen, mire hacia donde mire. En un 8x8 la ventana cubre
el tablero entero desde cualquier posición (la mayor distancia a otra celda es 7).

Canales:
  0  fuera del tablero                                            1
  1  mi cuerpo        pasos que faltan para que la celda se libere / mi longitud
                      (al lado de la cabeza ~1, la cola 1/L: la red "ve" que la cola se va)
  2  cuerpo del rival lo mismo, con su longitud
  3  cabeza del rival                                             1
  4  fruta                                                        1
  5  celdas a las que puede ir la cabeza del rival en un paso     1
Mi cabeza no tiene canal: está siempre en el centro.

Ejemplo: mi cabeza en (4,3) mirando a la derecha y la fruta en (2,3), dos filas más arriba en el
tablero. Mirando a la derecha, "arriba en el tablero" es "mi izquierda": la fruta sale en la vista en
(7, 5), dos columnas a la izquierda del centro.
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

import utils.rutas  # noqa: F401  (añade ejercicio_dqn/ al path)
from dqn import QNetwork
from agente2.features_duelo import N_FEATURES_DUELO, features_duelo
from utils.tablero import DIRS

VISTA, CANALES = 15, 6
CENTRO = VISTA // 2                                   # mi cabeza queda en (7, 7)
N_FEATURES_HIBRIDAS = N_FEATURES_DUELO + CANALES * VISTA * VISTA   # 31 + 1350 = 1381


def vista_egocentrica(obs, yo):
    """(CANALES, 15, 15) float32. Fila 0 = lo más lejano por delante; columna 14 = lo más a mi derecha."""
    v = np.zeros((CANALES, VISTA, VISTA), dtype=np.float32)
    h, w, periodic = int(obs["height"]), int(obs["width"]), int(obs["periodic"])
    rival = 1 - yo
    hr, hc = (int(x) for x in obs[f"head_{yo}"])
    d = int(obs[f"direction_{yo}"])
    fr, fc = DIRS[d]                  # "delante" en coordenadas del tablero
    rr, rc = DIRS[(d + 1) % 4]        # "derecha" en coordenadas del tablero

    def a_vista(r, c):
        """Celda del tablero (r, c) -> (fila, columna) en la vista, o None si queda fuera de la ventana."""
        dr, dc = r - hr, c - hc
        if periodic:                  # en un tablero periódico, el camino más corto dando la vuelta
            dr = (dr + h // 2) % h - h // 2
            dc = (dc + w // 2) % w - w // 2
        delante = dr * fr + dc * fc   # cuántas celdas por delante de mi cabeza (negativo: por detrás)
        derecha = dr * rr + dc * rc   # cuántas a mi derecha (negativo: a mi izquierda)
        i, j = CENTRO - delante, CENTRO + derecha
        return (i, j) if 0 <= i < VISTA and 0 <= j < VISTA else None

    # Canal 0: fuera del tablero. Para cada celda de la vista se calcula a qué celda del tablero
    # corresponde (el giro al revés) y se marca si cae fuera. En un tablero periódico no hay "fuera".
    if not periodic:
        i, j = np.mgrid[0:VISTA, 0:VISTA]
        delante, derecha = CENTRO - i, j - CENTRO
        r = hr + delante * fr + derecha * rr
        c = hc + delante * fc + derecha * rc
        v[0] = ~((0 <= r) & (r < h) & (0 <= c) & (c < w))

    # Canales 1 y 2: cuerpos. El segmento k (0 = cabeza) de una serpiente de longitud L se libera
    # dentro de L − k pasos (si no come): valor (L − k) / L.
    for canal, serpiente in ((1, yo), (2, rival)):
        largo = int(obs[f"length_{serpiente}"])
        for k, (r, c) in enumerate(obs[f"snake_body_{serpiente}"][:largo]):
            pos = a_vista(int(r), int(c))
            if pos:
                v[canal][pos] = (largo - k) / largo

    # Canales 3 y 5: cabeza del rival y celdas a las que puede ir en un paso (sus 3 acciones)
    if int(obs[f"length_{rival}"]) > 0:
        rh, rcol = (int(x) for x in obs[f"head_{rival}"])
        pos = a_vista(rh, rcol)
        if pos:
            v[3][pos] = 1
        d_rival = int(obs[f"direction_{rival}"])
        for a in range(3):
            dd = DIRS[(d_rival + a - 1) % 4]
            r, c = rh + dd[0], rcol + dd[1]
            if periodic:
                r, c = r % h, c % w
            if 0 <= r < h and 0 <= c < w:
                pos = a_vista(r, c)
                if pos:
                    v[5][pos] = 1

    # Canal 4: fruta (fila −1 = no hay fruta)
    if int(obs["fruit"][0]) >= 0:
        pos = a_vista(int(obs["fruit"][0]), int(obs["fruit"][1]))
        if pos:
            v[4][pos] = 1
    return v


def features_hibridas(obs, yo, paso=0):
    """Entrada de la red híbrida: [31 características del duelo, vista aplanada] = 1381 valores float32."""
    return np.concatenate([features_duelo(obs, yo, paso), vista_egocentrica(obs, yo).ravel()])


class RedHibrida(nn.Module):
    """conv 6→16 3x3 (15→13) → ReLU → conv 16→32 3x3 stride 2 (13→6) → ReLU → aplanar (1152)
    → concatenar con las 31 características → QNetwork(1183, 3, 128): 128 → 128 → 3.

    Mismo patrón que NatureCNN (atari_utils.py: convoluciones → aplanar → densas), pero a escala de un
    8x8: kernels de 3 en vez de 8 (un kernel de 8 con stride 4 dejaría la vista de 15x15 en 2x2).
    La entrada ya está entre 0 y 1: no hay que dividir entre 255."""

    def __init__(self, hidden=128):
        super().__init__()
        self.conv1 = nn.Conv2d(CANALES, 16, kernel_size=3, stride=1)    # (6, 15, 15) -> (16, 13, 13)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2)         # -> (32, 6, 6) = 1152
        self.mlp = QNetwork(32 * 6 * 6 + N_FEATURES_DUELO, 3, hidden)

    def forward(self, x):
        # x: (B, 1381) -> las 31 características y la vista (B, 6, 15, 15)
        vector = x[:, :N_FEATURES_DUELO]
        vista = x[:, N_FEATURES_DUELO:].reshape(-1, CANALES, VISTA, VISTA)
        z = F.relu(self.conv2(F.relu(self.conv1(vista))))
        return self.mlp(torch.cat([vector, z.flatten(1)], dim=1))


def desde_mlp(hibrida, mlp):
    """Warm start (E2): copia una MLP entrenada (QNetwork de 31 entradas, p. ej. d2_fruta) en la parte MLP
    de la red híbrida, de modo que al empezar la híbrida dé EXACTAMENTE las mismas Q:
      1.ª capa densa: columnas de las 31 características = pesos de la MLP; columnas de la CNN (1152) = 0
                      (la salida de la CNN se multiplica por 0: no cuenta);
      sesgo de la 1.ª capa y capas 2.ª y 3.ª: copia exacta.
    Las convoluciones se quedan con sus pesos aleatorios. Las conexiones a 0 SÍ reciben gradiente
    (gradiente de un peso = error × su entrada, y la salida de la CNN no es 0), así que en cuanto se
    actualizan, el gradiente llega también a las convoluciones."""
    origen = mlp.state_dict()
    destino = hibrida.mlp.state_dict()
    with torch.no_grad():
        w0 = torch.zeros_like(destino["net.0.weight"])             # (128, 1183)
        w0[:, :N_FEATURES_DUELO] = origen["net.0.weight"]          # (128, 31)
        destino["net.0.weight"] = w0
        for clave in ("net.0.bias", "net.2.weight", "net.2.bias", "net.4.weight", "net.4.bias"):
            destino[clave] = origen[clave].clone()
    hibrida.mlp.load_state_dict(destino)
    return hibrida
