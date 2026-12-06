"""
Chequeos finales del agente 1 (antes de pasar al agente 2). Tres preguntas:

  1. Validación: ¿el resultado del banco se mantiene con partidas NUEVAS (semillas 20 000–20 099)?
     La entrega se eligió mirando el banco (semillas 10 000–10 099): su número puede ser optimista.
  2. Robustez: ¿funciona en tableros que no están en el banco (tamaños raros, periódico con
     obstáculos, otros mapas)? El profesor no ha dicho qué mapa usará.
  3. Ensamble: ¿promediar la Q de varias redes es mejor y más estable que una sola?

Uso (un proceso por agente, en paralelo; después el resumen):
    python3 ejercicio_snake/agente1/chequeos.py --agente v3
    python3 ejercicio_snake/agente1/chequeos.py --resumen
Guarda results/agente1/chequeo_{agente}.json.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from utils.rutas import checkpoints   # también añade ejercicio_dqn/ al path
from dqn import QNetwork, device
from agente1.evaluate import RESULTADOS, TABLEROS, jugar_partida, mapa_enunciado
from entornos.snake import SnakeEnv
from utils.baselines import agente_heuristico
from utils.features import extract_features, n_features

SEMILLA_VALIDACION = 20_000
OFICIALES = [n for n, (_, oficial) in TABLEROS.items() if oficial]


# Tableros nuevos (no están en el banco ni se han usado para elegir nada)
def mapa_laberinto():
    """15x15 con dos paredes largas en zigzag: obliga a rodear mucho."""
    mapa = np.zeros((15, 15), dtype=np.int32)
    mapa[0:11, 4] = 1
    mapa[4:15, 10] = 1
    return mapa


def mapa_columnas():
    """12x12 con 9 bloques sueltos de 2x2 (obstáculos, no paredes)."""
    mapa = np.zeros((12, 12), dtype=np.int32)
    for r in (2, 5, 8):
        for c in (2, 5, 8):
            mapa[r:r + 2, c:c + 2] = 1
    return mapa


TABLEROS_NUEVOS = {
    "5x5":                (dict(rows=5, cols=5, max_steps=500)),
    "4x15":               (dict(rows=4, cols=15, max_steps=500)),
    "20x20":              (dict(rows=20, cols=20, max_steps=1000)),
    "15x15 obst. periód.": (dict(board_map=mapa_enunciado(), max_steps=1000, periodic=True)),
    "15x15 laberinto":    (dict(board_map=mapa_laberinto(), max_steps=1000)),
    "12x12 columnas":     (dict(board_map=mapa_columnas(), max_steps=1000)),
}


# Agentes
def cargar_redes(nombres):
    """Lista de QNetwork entrenadas (checkpoints/agente1/{nombre}.pt), con sus características extra."""
    redes = []
    for nombre in nombres:
        with open(os.path.join(RESULTADOS, f"{nombre}.json")) as f:
            config = json.load(f)
        extras = tuple(config.get("extras", []))
        red = QNetwork(n_features(extras), 3, config["hidden"]).to(device)
        red.load_state_dict(torch.load(os.path.join(checkpoints(1), f"{nombre}.pt"), map_location=device))
        red.eval()
        redes.append((red, extras))
    return redes


def agente_ensamble(nombres):
    """Media de Q(s, ·) de varias redes y la acción con mayor media. Con una sola red es el
    agente greedy normal. Promediar reduce los errores de cada red por separado."""
    redes = cargar_redes(nombres)

    def agente(obs, height, width):
        q = np.zeros(3)
        for red, extras in redes:
            f = extract_features(obs, height, width, extras)
            with torch.no_grad():
                q += red(torch.as_tensor(f, device=device).unsqueeze(0))[0].cpu().numpy()
        return int(np.argmax(q / len(redes)))

    return agente


def crear_agente(nombre):
    if nombre == "v3":                       # la entrega tal cual (NumPy, pesos dentro del archivo)
        from snake_agents import snake_agent_1
        return snake_agent_1
    if nombre == "heuristico":
        return agente_heuristico
    if nombre == "ens_ddqn":
        return agente_ensamble([f"f3_ddqn_{s}" for s in range(3)])
    if nombre == "ens_6":
        return agente_ensamble([f"f3_{e}_{s}" for e in ("ambas", "ddqn") for s in range(3)])
    if nombre.startswith("ens_"):            # ens_{exp}: las 3 semillas de un experimento
        return agente_ensamble([f"{nombre[4:]}_{s}" for s in range(3)])
    return agente_ensamble([nombre])         # una red, p. ej. f3_ddqn_0


# Evaluación
def evaluar(agente, kwargs, semilla_base, n_partidas=100):
    env = SnakeEnv(**kwargs)
    partidas = [jugar_partida(agente, env, semilla_base + i) for i in range(n_partidas)]
    frutas = np.array([p["frutas"] for p in partidas])
    return {"frutas_media": float(frutas.mean()), "frutas_std": float(frutas.std()),
            "pct_choca": 100 * float(np.mean([p["choca"] for p in partidas]))}


def chequear(nombre, n_partidas=100):
    torch.set_num_threads(1)
    agente = crear_agente(nombre)
    res = {"validacion": {}, "banco": {}, "nuevos": {}}
    for t in OFICIALES:                      # 1. mismos tableros, partidas nuevas
        res["validacion"][t] = evaluar(agente, TABLEROS[t][0], SEMILLA_VALIDACION, n_partidas)
    if nombre.startswith("ens_"):            # el banco original, para los ensambles (nunca vistos)
        for t in OFICIALES:
            res["banco"][t] = evaluar(agente, TABLEROS[t][0], 10_000, n_partidas)
    if nombre in ("v3", "heuristico") or nombre.startswith("ens_"):
        for t, kwargs in TABLEROS_NUEVOS.items():   # 2. tableros nuevos
            res["nuevos"][t] = evaluar(agente, kwargs, SEMILLA_VALIDACION, n_partidas)
    with open(os.path.join(RESULTADOS, f"chequeo_{nombre}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"[{nombre}] hecho")


def resumen():
    filas = {os.path.basename(r)[8:-5]: json.load(open(r))
             for r in sorted(glob.glob(os.path.join(RESULTADOS, "chequeo_*.json")))}
    banco_original = {}                      # total oficial en el banco (semillas 10 000)
    for nombre in filas:
        ruta = os.path.join(RESULTADOS, f"banco_{nombre}.json")
        if os.path.exists(ruta):
            banco_original[nombre] = json.load(open(ruta))["resultados"]["total_oficial"]
    banco_original["v3"] = json.load(open(os.path.join(RESULTADOS, "banco_entrega_v3_f3_ddqn_1.json")))["resultados"]["total_oficial"]

    print("1. VALIDACIÓN: tableros oficiales con partidas nuevas (semillas 20 000–20 099)")
    print(f"{'agente':>12} | " + " | ".join(f"{t:>11}" for t in OFICIALES) + " | total valid. | total banco")
    for nombre, r in filas.items():
        tot = sum(r["validacion"][t]["frutas_media"] for t in OFICIALES)
        banco = sum(r["banco"][t]["frutas_media"] for t in OFICIALES) if r["banco"] else banco_original.get(nombre)
        celdas = " | ".join(f"{r['validacion'][t]['frutas_media']:11.1f}" for t in OFICIALES)
        print(f"{nombre:>12} | {celdas} | {tot:12.1f} | {banco if banco is None else round(banco, 1)}")

    print("\n2. ROBUSTEZ: tableros nuevos, frutas medias (% de partidas que acaban chocando)")
    print(f"{'agente':>12} | " + " | ".join(f"{t:>19}" for t in TABLEROS_NUEVOS))
    for nombre, r in filas.items():
        if r["nuevos"]:
            celdas = " | ".join(f"{r['nuevos'][t]['frutas_media']:9.1f} ({r['nuevos'][t]['pct_choca']:3.0f} %)"
                                for t in TABLEROS_NUEVOS)
            print(f"{nombre:>12} | {celdas}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agente", help="v3, heuristico, ens_ddqn, ens_6, ens_{exp} o el nombre de un checkpoint")
    p.add_argument("--resumen", action="store_true")
    a = p.parse_args()
    resumen() if a.resumen else chequear(a.agente)
