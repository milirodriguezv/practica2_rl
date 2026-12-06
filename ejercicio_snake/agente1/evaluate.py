"""
Banco de evaluación fijo para Snake (imita las pruebas del profesor, PLAN.md 5.1).

Sirve para CUALQUIER agente con la firma de la entrega: agente(obs, height, width) -> 0, 1 o 2.
Usa SnakeEnv tal cual (sin wrappers), igual que el profesor.

Uso desde la terminal (evalúa los agentes de referencia):
    python3 ejercicio_snake/agente1/evaluate.py
"""

import json
import os
import sys
import time

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from entornos.snake import SnakeEnv
from utils.rutas import resultados

RESULTADOS = resultados(1)

# Semillas del banco: partida i -> env.reset(seed=SEMILLA_BANCO + i). Nunca se usan para entrenar.
SEMILLA_BANCO = 10_000


# Mapas con obstáculos (1 = pared)
def mapa_enunciado():
    """El del notebook del profesor: 15x15 con una pared vertical y otra horizontal."""
    mapa = np.zeros((15, 15), dtype=np.int32)
    mapa[2:5, 4] = 1
    mapa[7, 2:8] = 1
    return mapa


def mapa_extra():
    """12x12 con paredes distintas de las del enunciado (para medir la generalización)."""
    mapa = np.zeros((12, 12), dtype=np.int32)
    mapa[3, 2:9] = 1
    mapa[6:10, 8] = 1
    mapa[8, 1:5] = 1
    return mapa


# nombre -> (argumentos de SnakeEnv, ¿es una prueba oficial?)
TABLEROS = {
    "8x12":           (dict(rows=8, cols=12, max_steps=1000), True),
    "6x6":            (dict(rows=6, cols=6, max_steps=500), True),
    "15x15":          (dict(rows=15, cols=15, max_steps=1000), True),
    "15x15 obst.":    (dict(board_map=mapa_enunciado(), max_steps=1000), True),
    "10x10 periód.":  (dict(rows=10, cols=10, max_steps=1000, periodic=True), False),
    "12x12 obst. 2":  (dict(board_map=mapa_extra(), max_steps=1000), False),
}


def jugar_partida(agente, env, seed):
    """Juega una partida completa. Devuelve frutas, pasos y cómo acabó."""
    obs, _ = env.reset(seed=seed)
    h, w = int(obs["height"]), int(obs["width"])
    pasos, terminated, truncated = 0, False, False
    while not (terminated or truncated):
        accion = agente(obs, h, w)
        obs, _, terminated, truncated, info = env.step(accion)
        pasos += 1
    lleno = terminated and int(obs["length"]) == env.free_cells_count   # ha ganado (tablero lleno)
    return {"frutas": info["score"], "pasos": pasos,
            "choca": terminated and not lleno, "lleno": lleno, "max_steps": not terminated}


def evaluar_tablero(agente, nombre, n_partidas=100):
    """n_partidas en el tablero 'nombre' con las semillas fijas del banco. Devuelve un resumen."""
    kwargs, _ = TABLEROS[nombre]
    env = SnakeEnv(**kwargs)
    partidas = [jugar_partida(agente, env, SEMILLA_BANCO + i) for i in range(n_partidas)]
    frutas = np.array([p["frutas"] for p in partidas])
    pasos = np.array([p["pasos"] for p in partidas])
    return {
        "frutas_media": float(frutas.mean()),
        "frutas_std": float(frutas.std()),
        "pct_choca": 100 * float(np.mean([p["choca"] for p in partidas])),
        "pct_max_steps": 100 * float(np.mean([p["max_steps"] for p in partidas])),   # ¿bucles?
        "pct_lleno": 100 * float(np.mean([p["lleno"] for p in partidas])),
        "pasos_por_fruta": float(pasos.sum() / max(frutas.sum(), 1)),
        "frutas": frutas.tolist(),
    }


def evaluar_banco(agente, nombre_agente="agente", n_partidas=100, tableros=None, guardar=True):
    """Evalúa en todos los tableros (o en los indicados), imprime una tabla y guarda un JSON.

    total_oficial = suma de las frutas medias en los 4 tableros oficiales: es el número con el
    que se comparan las configuraciones (PLAN.md 5.1)."""
    tableros = tableros or list(TABLEROS)
    resultados = {}
    print(f"\n{nombre_agente} ({n_partidas} partidas por tablero)")
    print(f"{'tablero':>14} | {'frutas':>13} | {'choca':>6} | {'max_steps':>9} | {'pasos/fruta':>11} | tiempo")
    for nombre in tableros:
        t = time.time()
        res = evaluar_tablero(agente, nombre, n_partidas)
        resultados[nombre] = res
        print(f"{nombre:>14} | {res['frutas_media']:6.1f} ± {res['frutas_std']:4.1f} | "
              f"{res['pct_choca']:5.0f}% | {res['pct_max_steps']:8.0f}% | "
              f"{res['pasos_por_fruta']:11.1f} | {time.time() - t:5.1f} s")
    oficiales = [n for n in tableros if TABLEROS[n][1]]
    resultados["total_oficial"] = float(sum(resultados[n]["frutas_media"] for n in oficiales))
    print(f"{'total oficial':>14} | {resultados['total_oficial']:6.1f}  (suma de {len(oficiales)} tableros oficiales)")

    if guardar:
        os.makedirs(RESULTADOS, exist_ok=True)
        ruta = os.path.join(RESULTADOS, f"banco_{nombre_agente}.json")
        with open(ruta, "w") as f:
            json.dump({"agente": nombre_agente, "n_partidas": n_partidas, "resultados": resultados}, f, indent=1)
    return resultados


if __name__ == "__main__":
    from utils.baselines import agent_v0, agente_heuristico
    evaluar_banco(agent_v0, "agent_v0")
    evaluar_banco(agente_heuristico, "heuristico")
