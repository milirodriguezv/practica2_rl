"""
Comprueba que la entrega (snake_agents.py + snake_agents_pesos.npz) coincide con el código de entrenamiento.
Lanzarlo SIEMPRE antes de entregar y después de cada exportación.

  1. Características: snake_agents.extract_features es una COPIA de utils/tablero.py + utils/features.py
     (la entrega tiene que ser autocontenida). Se comparan en N observaciones de tableros aleatorios
     (tamaños variados, periódicos, con paredes): tienen que ser idénticas.
  2. Pesos: cada red del .npz, ejecutada en NumPy, tiene que dar la misma Q(s, ·) que el checkpoint
     .pt del que salió (a{agente}_origen). Detecta errores al exportar.
  3. Agente 2, en observaciones de duelos reales en 8x8 y para las dos serpientes: las 31 características
     de la entrega = las de agente2/features_duelo.py; los pesos a2_* = sus checkpoints (como en 2); y
     snake_agent_2(obs, yo) elige la misma acción que AGENTE_2_ENTREGA en PyTorch. La llamada con dos
     argumentos es la del ejemplo del notebook. Se borra la memoria antes de cada llamada: así se compara la
     política sin memoria (el anti-bucle solo cambia la acción cuando una situación se repite en una partida).
  4. Protección: con la observación FINAL de un duelo (una serpiente muerta, longitud 0) snake_agent_2
     devuelve un int sin pasar por el try/except; y al terminar todas las pruebas snake_agents.ERRORES = 0
     (la protección no ha tenido que actuar en ningún caso normal).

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
from agente2.agentes import AGENTES
from agente2.features_duelo import features_duelo
from agente2.train import agente_por_nombre
from entornos.double_snake import TwoSnakeGymEnv

EXTRAS_ENTREGA = ("bfs", "cola")
AGENTE_2_ENTREGA = "g3k7:mix:" + "+".join([f"d5_fruta005_{s}" for s in range(6)] + [f"d7_hambre_{s}" for s in range(6)])   # el agente 2 que se entrega (v9): 12 redes + G3 (K = 7)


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


def test_pesos(x, agente=1):
    """x = matriz de características (una fila por estado) con la que se comparan las Q."""
    with np.load(ARCHIVO_PESOS) as datos:
        if f"a{agente}_origen" not in datos:
            print(f"2. Pesos del agente {agente}: no hay redes en el .npz (se omite)")
            return True
        origen = [str(x) for x in datos[f"a{agente}_origen"]]
    redes_npz = snake_agents.cargar_redes(agente)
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


def observaciones_duelo(n, seed=0):
    """n observaciones de duelos en 8x8 entre B2 y B3, con un 20 % de acciones al azar."""
    rng = np.random.default_rng(seed)
    env = TwoSnakeGymEnv(rows=8, cols=8, max_steps=200)
    obs, _ = env.reset(seed=seed)
    lista = []
    while len(lista) < n:
        lista.append(obs)
        acciones = [AGENTES["b2"](obs, 0) if rng.random() < 0.8 else int(rng.integers(3)),
                    AGENTES["b3"](obs, 1) if rng.random() < 0.8 else int(rng.integers(3))]
        obs, _, terminated, truncated, _ = env.step(np.array(acciones))
        if terminated or truncated:
            obs, _ = env.reset(seed=int(rng.integers(2**31)))
    return lista


def test_agente_2(lista):
    pares = [(o, yo) for o in lista for yo in (0, 1)]
    # Características
    iguales_f = sum(np.array_equal(features_duelo(o, yo), snake_agents.features_duelo(o, yo)) for o, yo in pares)
    print(f"3. Características del duelo: {iguales_f}/{len(pares)} idénticas")
    # Pesos
    ok = iguales_f == len(pares)
    ok &= test_pesos(np.stack([snake_agents.features_duelo(o, yo) for o, yo in pares]), agente=2)
    # Acciones
    # La referencia es G3 sin la victoria forzada (paso 10) ni la comprobación a K + 2 (paso 11): se
    # apagan las dos solo para esta comparación (esas mejoras cambian ≈ 0,25 % de las acciones a propósito)
    referencia = agente_por_nombre(AGENTE_2_ENTREGA)
    extra, ganadoras = snake_agents.JUGADAS_EXTRA, snake_agents.acciones_ganadoras
    def sin_memoria(o, yo):
        snake_agents.reiniciar_memoria()      # la política sin memoria (sin anti-bucle) = la referencia
        return snake_agents.snake_agent_2(o, yo)

    snake_agents.JUGADAS_EXTRA, snake_agents.acciones_ganadoras = 0, lambda *a, **k: []
    try:
        iguales = sum(sin_memoria(o, yo) == referencia(o, yo) for o, yo in pares)
    finally:
        snake_agents.JUGADAS_EXTRA, snake_agents.acciones_ganadoras = extra, ganadoras
    tipos_ok = all(type(snake_agents.snake_agent_2(o, yo)) is int for o, yo in pares[:100])
    print(f"3. Agente 2 ({AGENTE_2_ENTREGA}): {iguales}/{len(pares)} acciones idénticas, siempre int: {tipos_ok}")
    return ok and iguales == len(pares) and tipos_ok


def test_proteccion():
    """Juega duelos B2 contra B3 hasta que una serpiente muere y llama a la entrega con la obs final."""
    env = TwoSnakeGymEnv(rows=8, cols=8, max_steps=200)
    finales = []
    for seed in range(20):
        obs, _ = env.reset(seed=seed)
        while True:
            obs, _, terminated, truncated, info = env.step(np.array([AGENTES["b2"](obs, 0), AGENTES["b3"](obs, 1)]))
            if terminated or truncated:
                break
        if not all(info["alive"]):
            finales.append(obs)
    tipos_ok = all(type(snake_agents.snake_agent_2(o, y)) is int for o in finales for y in (0, 1, 8))
    print(f"4. Observación final ({len(finales)} partidas con una serpiente muerta): devuelve int: {tipos_ok}; "
          f"errores capturados por la protección: {snake_agents.ERRORES}")
    return tipos_ok and len(finales) > 0 and snake_agents.ERRORES == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=2000, help="número de observaciones")
    a = p.parse_args()
    lista = observaciones(a.n)
    ok = test_caracteristicas(lista)
    ok &= test_pesos(np.stack([snake_agents.extract_features(o, h, w) for o, h, w in lista]), agente=1)
    ok &= test_agente_2(observaciones_duelo(a.n // 2))
    ok &= test_proteccion()
    print("TODO COINCIDE" if ok else "HAY DIFERENCIAS: no entregar así")
    sys.exit(0 if ok else 1)
