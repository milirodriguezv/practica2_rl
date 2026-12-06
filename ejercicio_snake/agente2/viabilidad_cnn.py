"""
Prueba de viabilidad de la fase E (CNN espacial) ANTES de decidir si se hace: cuánto cuesta, no si gana.

Mide en este ordenador (CPU, 1 hilo, como los entrenamientos):
  1. construir la vista egocéntrica del tablero (NumPy) a partir de la observación del duelo;
  2. elegir una acción (pasada hacia delante, lote de 1) y un paso de entrenamiento (lote de 64:
     red principal + red objetivo + backward + Adam) con la MLP actual y con la red híbrida;
  3. la pasada hacia delante de la híbrida en NumPy (lo que haría la entrega), para 3 redes (ensamble);
  4. la memoria del replay buffer.
Con eso estima cuánto tardaría un entrenamiento de 200k pasos con cada red.

Vista egocéntrica (fase E del plan): ventana de 15x15 centrada en mi cabeza y girada para que "delante"
quede siempre arriba (las acciones son relativas: izquierda / recto / derecha). En un 8x8 cubre todo el
tablero desde cualquier posición. Canales: fuera del tablero, mi cuerpo, cuerpo del rival, cabeza del
rival, fruta, celdas a las que la cabeza del rival puede ir en un paso.

Uso:
    python3 ejercicio_snake/agente2/viabilidad_cnn.py
"""

import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente2.agentes import AGENTES
from agente2.features_duelo import N_FEATURES_DUELO, features_duelo
import utils.rutas  # noqa: F401  (añade ejercicio_dqn/ al path)
from dqn import QNetwork
from entornos.double_snake import TwoSnakeGymEnv
from utils.tablero import DIRS

VISTA, CANALES = 15, 6
C = VISTA // 2                       # mi cabeza queda en el centro (7, 7)


def vista_egocentrica(obs, yo):
    """(CANALES, 15, 15) float32. Fila 0 = lo más lejano por delante; columna 14 = lo más a mi derecha."""
    v = np.zeros((CANALES, VISTA, VISTA), dtype=np.float32)
    h, w, periodic = int(obs["height"]), int(obs["width"]), int(obs["periodic"])
    rival = 1 - yo
    hr, hc = (int(x) for x in obs[f"head_{yo}"])
    d = int(obs[f"direction_{yo}"])
    fr, fc = DIRS[d]                 # "delante" en coordenadas del tablero
    rr, rc = DIRS[(d + 1) % 4]       # "derecha"

    def a_vista(r, c):
        """Celda del tablero -> (fila, columna) de la vista, o None si queda fuera de la ventana."""
        dr, dc = r - hr, c - hc
        if periodic:                 # camino más corto dando la vuelta
            dr = (dr + h // 2) % h - h // 2
            dc = (dc + w // 2) % w - w // 2
        i, j = C - (dr * fr + dc * fc), C + (dr * rr + dc * rc)
        return (i, j) if 0 <= i < VISTA and 0 <= j < VISTA else None

    # Canal 0: fuera del tablero (de la vista al tablero, con el giro inverso)
    if not periodic:
        i, j = np.mgrid[0:VISTA, 0:VISTA]
        delante, derecha = C - i, j - C
        r = hr + delante * fr + derecha * rr
        c = hc + delante * fc + derecha * rc
        v[0] = ~((0 <= r) & (r < h) & (0 <= c) & (c < w))
    # Canales 1 y 2: cuerpos; 3: cabeza del rival; 4: fruta
    for canal, j_serp in ((1, yo), (2, rival)):
        n = int(obs[f"length_{j_serp}"])
        for r, c in obs[f"snake_body_{j_serp}"][:n]:
            pos = a_vista(int(r), int(c))
            if pos:
                v[canal][pos] = 1
    if int(obs[f"length_{rival}"]) > 0:
        pos = a_vista(*(int(x) for x in obs[f"head_{rival}"]))
        if pos:
            v[3][pos] = 1
            d_r = int(obs[f"direction_{rival}"])
            for a in range(3):       # Canal 5: adonde puede ir la cabeza del rival
                dd = DIRS[(d_r + a - 1) % 4]
                p = a_vista(int(obs[f"head_{rival}"][0]) + dd[0], int(obs[f"head_{rival}"][1]) + dd[1])
                if p:
                    v[5][p] = 1
    if int(obs["fruit"][0]) >= 0:
        pos = a_vista(int(obs["fruit"][0]), int(obs["fruit"][1]))
        if pos:
            v[4][pos] = 1
    return v


class RedHibrida(nn.Module):
    """CNN pequeña sobre la vista + las 31 características -> MLP -> 3 Q. La entrada es UN vector plano
    (31 + 6·15·15) que se separa dentro de forward, para que dqn.py (buffer, train_step) no cambie."""

    def __init__(self, hidden=128):
        super().__init__()
        self.conv1 = nn.Conv2d(CANALES, 16, 3)              # 15x15 -> 13x13
        self.conv2 = nn.Conv2d(16, 32, 3, stride=2)         # 13x13 -> 6x6
        self.mlp = QNetwork(32 * 6 * 6 + N_FEATURES_DUELO, 3, hidden)

    def forward(self, x):
        vector, vista = x[:, :N_FEATURES_DUELO], x[:, N_FEATURES_DUELO:].view(-1, CANALES, VISTA, VISTA)
        z = F.relu(self.conv2(F.relu(self.conv1(vista))))
        return self.mlp(torch.cat([vector, z.flatten(1)], dim=1))


def cronometrar(f, n):
    t = time.perf_counter()
    for _ in range(n):
        f()
    return (time.perf_counter() - t) / n * 1000            # ms por llamada


def coste_red(red, dim):
    """(ms por acción, ms por paso de entrenamiento con lote de 64)."""
    objetivo = type(red)() if isinstance(red, RedHibrida) else QNetwork(dim, 3)
    opt = torch.optim.Adam(red.parameters(), lr=5e-4)
    x1 = torch.randn(1, dim)
    xb, xb2 = torch.randn(64, dim), torch.randn(64, dim)
    a = torch.randint(0, 3, (64,))

    def actuar():
        with torch.no_grad():
            red(x1).argmax()

    def entrenar():
        with torch.no_grad():
            y = objetivo(xb2).max(1).values
        q = red(xb).gather(1, a[:, None]).squeeze(1)
        loss = F.smooth_l1_loss(q, y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    return cronometrar(actuar, 300), cronometrar(entrenar, 300)


def conv_numpy(x, W, b, stride):
    """Convolución 2D sin relleno en NumPy (como la haría la entrega). x: (Cin, H, W)."""
    cin, h, w = x.shape
    cout, _, k, _ = W.shape
    ho, wo = (h - k) // stride + 1, (w - k) // stride + 1
    cols = np.empty((cin * k * k, ho * wo), dtype=np.float32)
    idx = 0
    for ci in range(cin):
        for di in range(k):
            for dj in range(k):
                cols[idx] = x[ci, di:di + stride * ho:stride, dj:dj + stride * wo:stride].ravel()
                idx += 1
    return (W.reshape(cout, -1) @ cols + b[:, None]).reshape(cout, ho, wo)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(0)
    dim_hib = N_FEATURES_DUELO + CANALES * VISTA * VISTA

    # Observaciones reales de duelos B3 contra B3
    env = TwoSnakeGymEnv(rows=8, cols=8, max_steps=200)
    obs, _ = env.reset(seed=0)
    lista = []
    while len(lista) < 300:
        lista.append(obs)
        obs, _, term, trunc, _ = env.step(np.array([AGENTES["b3"](obs, 0), AGENTES["b3"](obs, 1)]))
        if term or trunc:
            obs, _ = env.reset(seed=len(lista))

    it = iter(range(10**9))
    t_feat = cronometrar(lambda: features_duelo(lista[next(it) % 300], 0), 300)
    it = iter(range(10**9))
    t_vista = cronometrar(lambda: vista_egocentrica(lista[next(it) % 300], 0), 300)
    print(f"1. Por paso: 31 características {t_feat:.2f} ms | vista egocéntrica {t_vista:.2f} ms")

    mlp, hib = QNetwork(N_FEATURES_DUELO, 3), RedHibrida()
    n_mlp = sum(p.numel() for p in mlp.parameters())
    n_hib = sum(p.numel() for p in hib.parameters())
    a_mlp, e_mlp = coste_red(mlp, N_FEATURES_DUELO)
    a_hib, e_hib = coste_red(hib, dim_hib)
    print(f"2. MLP:     {n_mlp:7d} parámetros | acción {a_mlp:.3f} ms | paso de entrenamiento {e_mlp:.2f} ms")
    print(f"   Híbrida: {n_hib:7d} parámetros | acción {a_hib:.3f} ms | paso de entrenamiento {e_hib:.2f} ms")

    # Pasada en NumPy de la híbrida (3 redes, como el ensamble de la entrega)
    capas = [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in (hib.conv1, hib.conv2)]
    lineales = [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in hib.mlp.net if isinstance(m, nn.Linear)]
    vista, vec = vista_egocentrica(lista[0], 0), features_duelo(lista[0], 0)

    def numpy_3_redes():
        for _ in range(3):
            z = np.maximum(0, conv_numpy(vista, *capas[0], 1))
            z = np.maximum(0, conv_numpy(z, *capas[1], 2))
            x = np.concatenate([vec, z.ravel()])
            for k, (W, b) in enumerate(lineales):
                x = x @ W.T + b
                if k < len(lineales) - 1:
                    x = np.maximum(0, x)

    with torch.no_grad():                                  # comprobación: NumPy = PyTorch
        q_torch = hib(torch.as_tensor(np.concatenate([vec, vista.ravel()]))[None]).numpy()[0]
    z = np.maximum(0, conv_numpy(np.maximum(0, conv_numpy(vista, *capas[0], 1)), *capas[1], 2))
    x = np.concatenate([vec, z.ravel()])
    for k, (W, b) in enumerate(lineales):
        x = x @ W.T + b
        x = np.maximum(0, x) if k < len(lineales) - 1 else x
    print(f"3. Entrega en NumPy (3 redes híbridas): {cronometrar(numpy_3_redes, 200):.2f} ms por acción "
          f"(+ vista y características); diferencia con PyTorch {np.abs(x - q_torch).max():.1e}")

    for n_buf in (100_000, 50_000):
        print(f"4. Buffer de {n_buf // 1000}k transiciones (s y s'): MLP {n_buf * 2 * N_FEATURES_DUELO * 4 / 1e6:.0f} MB | "
              f"híbrida en float32 {n_buf * 2 * dim_hib * 4 / 1e9:.2f} GB")

    # Estimación de 200k pasos. Lo medido de verdad: d2_fruta tardó 7,3 min (2,2 ms por paso, todo incluido)
    base = 7.3 * 60 * 1000 / 200_000
    extra = t_vista * 2 + (a_hib - a_mlp) + (e_hib - e_mlp)  # vista (yo y, en s', la siguiente) + red más cara
    print(f"5. 200k pasos: MLP medido 7,3 min ({base:.1f} ms/paso) | híbrida estimada "
          f"{(base + extra) * 200_000 / 60_000:.0f} min ({base + extra:.1f} ms/paso)")
