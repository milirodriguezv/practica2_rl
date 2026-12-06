"""
Comprueba que la entrega (snake_agents.py + snake_agents_pesos.npz) coincide con el código de entrenamiento.
Lanzarlo SIEMPRE antes de entregar y después de cada exportación.

  1. Características: snake_agents.extract_features es una COPIA de utils/tablero.py + utils/features.py
     (la entrega tiene que ser autocontenida). Se comparan en N observaciones de tableros aleatorios
     (tamaños variados, periódicos, con paredes): tienen que ser idénticas.
  2. Pesos: cada red del .npz, ejecutada en NumPy, tiene que dar la misma Q(s, ·) que el checkpoint
     .pt del que salió (a{agente}_origen). Detecta errores al exportar.

Uso:
    python3 ejercicio_snake/utils/test_coherencia.py [--n 2000]
Termina con código 1 si algo no coincide.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from utils.rutas import ARCHIVO_PESOS, checkpoints, resultados   # también añade ejercicio_dqn/ al path
from dqn import QNetwork
from agente1.wrappers import VariableSnakeEnv
from utils.baselines import agente_heuristico
from utils.features import extract_features
import snake_agents

EXTRAS_ENTREGA = ("bfs", "cola")


def observaciones(n, seed=0):
    """n observaciones de partidas en tableros aleatorios. Juega sobre todo la heurística (para que la
    serpiente crezca y haya cuerpos largos) con un 20 % de acciones al azar (para ver de todo)."""
    env = VariableSnakeEnv(cfg_tableros={"p_periodico": 0.5, "p_obstaculos": 0.5, "max_largo_frac": 0.85})
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    lista = []
    while len(lista) < n:
        h, w = int(obs["height"]), int(obs["width"])
        lista.append((obs, h, w))
        a = agente_heuristico(obs, h, w) if rng.random() < 0.8 else int(rng.integers(3))
        obs, _, terminated, truncated, _ = env.step(a)
        if terminated or truncated:
            obs, _ = env.reset(seed=int(rng.integers(2**31)))
    return lista


def test_caracteristicas(lista):
    fallos = 0
    for obs, h, w in lista:
        f_utils = extract_features(obs, h, w, EXTRAS_ENTREGA)
        f_entrega = snake_agents.extract_features(obs, h, w)
        if not np.array_equal(f_utils, f_entrega):
            if fallos == 0:
                print(f"  primer fallo (tablero {h}x{w}, periódico={obs.get('periodic')}):")
                print(f"    utils:   {f_utils}\n    entrega: {f_entrega}")
            fallos += 1
    print(f"1. Características: {len(lista) - fallos}/{len(lista)} idénticas")
    return fallos == 0


def test_pesos(lista, agente=1):
    with np.load(ARCHIVO_PESOS) as datos:
        if f"a{agente}_origen" not in datos:
            print(f"2. Pesos del agente {agente}: no hay redes en el .npz (se omite)")
            return True
        origen = [str(x) for x in datos[f"a{agente}_origen"]]
    redes_npz = snake_agents.cargar_redes(agente)
    x = np.stack([snake_agents.extract_features(o, h, w) for o, h, w in lista])
    ok = True
    for r, nombre in enumerate(origen):
        with open(os.path.join(resultados(agente), f"{nombre}.json")) as f:
            config = json.load(f)
        red = QNetwork(x.shape[1], 3, config["hidden"])
        red.load_state_dict(torch.load(os.path.join(checkpoints(agente), f"{nombre}.pt"), map_location="cpu"))
        red.eval()
        with torch.no_grad():
            q_torch = red(torch.as_tensor(x)).numpy()
        q_npz = snake_agents.valores_q(redes_npz[r], x)
        dif = float(np.abs(q_torch - q_npz).max())
        mismas = bool((q_torch.argmax(1) == q_npz.argmax(1)).all())
        print(f"2. Pesos a{agente}_r{r} <- {nombre}.pt: diferencia máx. de Q = {dif:.1e}, "
              f"misma acción en todas: {mismas}")
        ok &= dif < 1e-4 and mismas
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=2000, help="número de observaciones")
    a = p.parse_args()
    lista = observaciones(a.n)
    ok = test_caracteristicas(lista)
    ok &= test_pesos(lista, agente=1)
    ok &= test_pesos(lista, agente=2)
    print("TODO COINCIDE" if ok else "HAY DIFERENCIAS: no entregar así")
    sys.exit(0 if ok else 1)
