"""
Comprueba la vista egocéntrica (agente2/red_hibrida.py) ANTES de entrenar con ella (paso 4c, PLAN.md 6.5).

  1. Casos a mano: la fruta del ejemplo del docstring, una pared delante, el rival detrás, la codificación
     de los cuerpos (pasos hasta liberarse / longitud).
  2. Invariancia al giro: si se gira el tablero entero 90° (posiciones y direcciones), la vista tiene que
     ser EXACTAMENTE la misma (porque la vista ya está girada según mi dirección). 4 giros × 300
     observaciones reales × las 2 serpientes.
  3. En un 8x8 la ventana de 15x15 cubre todo el tablero: siempre 64 celdas "dentro" (canal 0 = 0),
     y cada cuerpo aparece entero.
  4. La red: entrada de 1381 valores, salida (lote, 3).
  5. Dibujo en texto de 2 situaciones reales (tablero y vista) para mirarlas a ojo.
  6. Warm start (E2): la híbrida con la MLP de d2_fruta copiada (desde_mlp) da las MISMAS Q que d2_fruta
     en 300 observaciones reales × 2 serpientes, para cada semilla (diferencia < 1e-5).

Uso:
    python3 ejercicio_snake/agente2/test_vista.py
Termina con código 1 si algo falla.
"""

import os
import sys

import numpy as np
import torch

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente2.agentes import AGENTES
from agente2.features_duelo import features_duelo
from agente2.red_hibrida import CENTRO, N_FEATURES_HIBRIDAS, RedHibrida, desde_mlp, features_hibridas, vista_egocentrica
from agente2.train import cargar_redes
from entornos.double_snake import TwoSnakeGymEnv


def obs_a_mano(cuerpo0, dir0, cuerpo1, dir1, fruta, h=8, w=8):
    """Observación del duelo construida a mano (cuerpos como listas de (fila, columna), cabeza primero)."""
    obs = {"fruit": np.array(fruta), "height": h, "width": w, "periodic": 0}
    for j, (cuerpo, d) in enumerate(((cuerpo0, dir0), (cuerpo1, dir1))):
        body = -np.ones((h * w, 2), dtype=np.int32)
        body[:len(cuerpo)] = cuerpo
        obs.update({f"head_{j}": np.array(cuerpo[0]), f"snake_body_{j}": body,
                    f"length_{j}": len(cuerpo), f"direction_{j}": d})
    return obs


def girar(obs):
    """El mismo estado girado 90° en el sentido de las agujas del reloj (tablero cuadrado):
    la celda (r, c) pasa a (c, h − 1 − r) y cada dirección d pasa a d + 1 (arriba -> derecha...)."""
    h = int(obs["height"])
    g = dict(obs)

    def celda(rc):
        return (int(rc[1]), h - 1 - int(rc[0]))

    for j in (0, 1):
        largo = int(obs[f"length_{j}"])
        body = -np.ones_like(obs[f"snake_body_{j}"])
        body[:largo] = [celda(rc) for rc in obs[f"snake_body_{j}"][:largo]]
        g[f"snake_body_{j}"] = body
        g[f"head_{j}"] = np.array(celda(obs[f"head_{j}"])) if largo else obs[f"head_{j}"]
        g[f"direction_{j}"] = (int(obs[f"direction_{j}"]) + 1) % 4
    if int(obs["fruit"][0]) >= 0:
        g["fruit"] = np.array(celda(obs["fruit"]))
    return g


def dibujar(obs, yo):
    """Tablero (Y = mi cabeza, y = mi cuerpo, R/r = rival, F = fruta) y vista (^ = yo, mirando arriba;
    # = fuera; y/r = cuerpos; R = cabeza rival; F = fruta; · = adonde puede ir el rival)."""
    h, w = int(obs["height"]), int(obs["width"])
    t = [["."] * w for _ in range(h)]
    for j, (cab, cue) in ((yo, ("Y", "y")), (1 - yo, ("R", "r"))):
        for k, (r, c) in enumerate(obs[f"snake_body_{j}"][:int(obs[f"length_{j}"])]):
            t[r][c] = cab if k == 0 else cue
    if int(obs["fruit"][0]) >= 0:
        t[obs["fruit"][0]][obs["fruit"][1]] = "F"
    v = vista_egocentrica(obs, yo)
    vis = [["."] * 15 for _ in range(15)]
    for i in range(15):
        for j in range(15):
            if v[0, i, j]:
                vis[i][j] = "#"
            elif v[5, i, j]:
                vis[i][j] = "·"
            if v[1, i, j]:
                vis[i][j] = "y"
            if v[2, i, j]:
                vis[i][j] = "r"
            if v[3, i, j]:
                vis[i][j] = "R"
            if v[4, i, j]:
                vis[i][j] = "F"
    vis[CENTRO][CENTRO] = "^"
    flechas = "↑→↓←"
    print(f"   tablero (yo miro {flechas[int(obs[f'direction_{yo}'])]})        vista (yo miro ↑)")
    for i in range(15):
        izq = " ".join(t[i]) if i < h else " " * (2 * w - 1)
        print(f"   {izq}     {' '.join(vis[i])}")


def observaciones_reales(n=300):
    env = TwoSnakeGymEnv(rows=8, cols=8, max_steps=200)
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=0)
    lista = []
    while len(lista) < n:
        lista.append(obs)
        acciones = [AGENTES["b3"](obs, 0) if rng.random() < 0.8 else int(rng.integers(3)),
                    AGENTES["b3"](obs, 1) if rng.random() < 0.8 else int(rng.integers(3))]
        obs, _, term, trunc, _ = env.step(np.array(acciones))
        if term or trunc:
            obs, _ = env.reset(seed=len(lista))
    return lista


if __name__ == "__main__":
    ok = True

    # 1. Casos a mano. Yo: cabeza (4,3) mirando a la derecha, cuerpo (4,2), (4,1). Fruta en (2,3).
    #    Rival: cabeza (3,6) mirando a la izquierda, cuerpo (3,7).
    o = obs_a_mano([(4, 3), (4, 2), (4, 1)], 1, [(3, 6), (3, 7)], 3, (2, 3))
    v = vista_egocentrica(o, 0)
    casos = {
        "fruta (2,3) -> vista (7,5): dos a mi izquierda": v[4, 7, 5] == 1 and v[4].sum() == 1,
        "mi cuerpo: cabeza 1, (4,2) detrás 2/3, (4,1) 1/3": np.allclose([v[1, 7, 7], v[1, 8, 7], v[1, 9, 7]], [1, 2 / 3, 1 / 3]),
        "cabeza del rival (3,6): 3 delante y 1 a la izquierda -> (4,6)": v[3, 4, 6] == 1,
        "rival puede ir a (2,6), (3,5), (4,6): 3 celdas": v[5].sum() == 3 and v[5, 4, 5] == 1,
        "cola del rival (3,7) -> (3,6), valor 1/2": v[2, 3, 6] == 0.5,
    }
    # Pared: cabeza en (4,7) mirando a la derecha -> la celda de delante (vista (6,7)) está fuera
    o2 = obs_a_mano([(4, 7), (4, 6), (4, 5)], 1, [(0, 0), (0, 1)], 3, (7, 7))
    v2 = vista_egocentrica(o2, 0)
    casos["pared delante: (6,7) fuera, (7,6) dentro (arriba en el tablero)"] = v2[0, 6, 7] == 1 and v2[0, 7, 6] == 0
    # Rival detrás: yo (4,3) → derecha, cabeza del rival en (4,0) -> 3 detrás -> vista (10,7)
    o3 = obs_a_mano([(4, 3), (3, 3), (2, 3)], 1, [(4, 0), (5, 0)], 0, (7, 7))
    casos["rival 3 celdas detrás -> (10,7)"] = vista_egocentrica(o3, 0)[3, 10, 7] == 1
    for nombre, bien in casos.items():
        print(f"1. {nombre}: {'OK' if bien else 'FALLO'}")
        ok &= bool(bien)

    # 2 y 3. Observaciones reales
    lista = observaciones_reales()
    iguales, total, dentro_ok, cuerpos_ok = 0, 0, 0, 0
    for obs in lista:
        for yo in (0, 1):
            v = vista_egocentrica(obs, yo)
            g = obs
            for _ in range(4):
                g = girar(g)
                total += 1
                iguales += np.array_equal(v, vista_egocentrica(g, yo))
            dentro_ok += int((v[0] == 0).sum()) == 64
            cuerpos_ok += (np.count_nonzero(v[1]) == int(obs[f"length_{yo}"])
                           and np.count_nonzero(v[2]) == int(obs[f"length_{1 - yo}"]))
    n = 2 * len(lista)
    print(f"2. Invariancia al giro: {iguales}/{total} vistas idénticas")
    print(f"3. 64 celdas dentro: {dentro_ok}/{n} | cuerpos completos: {cuerpos_ok}/{n}")
    ok &= iguales == total and dentro_ok == n and cuerpos_ok == n

    # 4. La red
    x = torch.as_tensor(np.stack([features_hibridas(o, 0) for o in lista[:8]]))
    q = RedHibrida()(x)
    forma_ok = x.shape == (8, N_FEATURES_HIBRIDAS) and q.shape == (8, 3)
    print(f"4. Entrada {tuple(x.shape)}, salida {tuple(q.shape)}: {'OK' if forma_ok else 'FALLO'}")
    ok &= forma_ok

    # 5. Dibujos
    for k in (0, 40):
        print(f"5. Situación real {k}, serpiente 0:")
        dibujar(lista[k], 0)

    # 6. Warm start
    pares = [(o, yo) for o in lista for yo in (0, 1)]
    x_mlp = torch.as_tensor(np.stack([features_duelo(o, yo) for o, yo in pares]))
    x_hib = torch.as_tensor(np.stack([features_hibridas(o, yo) for o, yo in pares]))
    for semilla in range(3):
        mlp = cargar_redes([f"d2_fruta_{semilla}"])[0].cpu().eval()
        hib = desde_mlp(RedHibrida(), mlp).eval()
        with torch.no_grad():
            dif = (hib(x_hib) - mlp(x_mlp)).abs().max().item()
        print(f"6. Warm start desde d2_fruta_{semilla}: diferencia máxima de Q en {len(pares)} casos = {dif:.1e}: "
              f"{'OK' if dif < 1e-5 else 'FALLO'}")
        ok &= dif < 1e-5

    print("TODO OK" if ok else "HAY FALLOS")
    sys.exit(0 if ok else 1)
