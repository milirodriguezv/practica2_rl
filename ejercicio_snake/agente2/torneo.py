"""
Torneo propio del agente 2: todos contra todos con las reglas de la competición (árbitro de duelo.py).

Protocolo (PLAN.md 6.1): 200 partidas por pareja, 100 con cada lado, semillas fijas 30 000–30 099
(las mismas en los dos lados). La competición real son 20 partidas por pareja: con tan pocas, el
error estándar de un % de victorias es de hasta ±11 puntos, así que aquí se usan 200 para decidir.

Uso:
    python3 ejercicio_snake/agente2/torneo.py --agentes aleatorio,b0 [--n 200] [--max-steps 200] [--nombre prueba]
Guarda results/agente2/torneo_{nombre}.json.
"""

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente2.duelo import EMPATE, arbitro
from entornos.double_snake import TwoSnakeGymEnv
from utils.rutas import resultados

SEMILLA_TORNEO = 30_000


def jugar_duelo(agente_0, agente_1, seed, rows=8, cols=8, max_steps=200):
    """Una partida: agente_0 controla la serpiente 0 y agente_1 la 1. Devuelve el resultado."""
    env = TwoSnakeGymEnv(rows=rows, cols=cols, max_steps=max_steps)
    obs, _ = env.reset(seed=seed)
    while True:
        acciones = np.array([agente_0(obs, 0), agente_1(obs, 1)])
        obs, _, terminated, truncated, info = env.step(acciones)
        resultado = arbitro(info, terminated, truncated)
        if resultado is not None:
            ganador, causa = resultado
            return {"ganador": ganador, "causa": causa, "pasos": env.nsteps, "frutas": list(info["scores"])}


def enfrentar(agente_a, agente_b, n=200, max_steps=200):
    """n partidas entre a y b: la mitad con a como serpiente 0 y la otra mitad como serpiente 1,
    con las mismas semillas. Resultados desde el punto de vista de a."""
    cuenta = {"gana": 0, "pierde": 0, "empate": 0}
    causas = {}
    frutas_a, frutas_b, pasos = [], [], []
    for i in range(n):
        lado_a = 0 if i < n // 2 else 1
        seed = SEMILLA_TORNEO + i % (n // 2)
        if lado_a == 0:
            r = jugar_duelo(agente_a, agente_b, seed, max_steps=max_steps)
        else:
            r = jugar_duelo(agente_b, agente_a, seed, max_steps=max_steps)
        if r["ganador"] == EMPATE:
            clave = "empate"
        else:
            clave = "gana" if r["ganador"] == lado_a else "pierde"
        cuenta[clave] += 1
        causas[f"{clave} por {r['causa']}"] = causas.get(f"{clave} por {r['causa']}", 0) + 1
        frutas_a.append(r["frutas"][lado_a])
        frutas_b.append(r["frutas"][1 - lado_a])
        pasos.append(r["pasos"])
    return {"n": n, **{f"pct_{k}": 100 * v / n for k, v in cuenta.items()},
            "causas": dict(sorted(causas.items())), "frutas_a": float(np.mean(frutas_a)),
            "frutas_b": float(np.mean(frutas_b)), "pasos_medios": float(np.mean(pasos))}


def torneo(agentes, n=200, max_steps=200, nombre=None):
    """Todos contra todos. agentes = {nombre: función}. Imprime la tabla y el ranking por victorias."""
    nombres = list(agentes)
    parejas = {}
    for a, b in itertools.combinations(nombres, 2):
        t = time.time()
        r = enfrentar(agentes[a], agentes[b], n, max_steps)
        parejas[f"{a} vs {b}"] = r
        print(f"{a:>12} vs {b:<12} | gana {r['pct_gana']:5.1f} % | empate {r['pct_empate']:5.1f} % | "
              f"pierde {r['pct_pierde']:5.1f} % | frutas {r['frutas_a']:4.1f} / {r['frutas_b']:4.1f} | "
              f"pasos {r['pasos_medios']:5.1f} | {time.time() - t:5.1f} s")
        print(f"{'':>12}    causas: {r['causas']}")

    # Ranking: victorias totales (como en la competición; empatar cuenta como perder)
    victorias = {x: 0 for x in nombres}
    for clave, r in parejas.items():
        a, b = clave.split(" vs ")
        victorias[a] += round(r["pct_gana"] * n / 100)
        victorias[b] += round(r["pct_pierde"] * n / 100)
    print("\nRanking (victorias):")
    for x in sorted(nombres, key=lambda x: -victorias[x]):
        print(f"  {x:>12}: {victorias[x]}")

    if nombre:
        os.makedirs(resultados(2), exist_ok=True)
        with open(os.path.join(resultados(2), f"torneo_{nombre}.json"), "w") as f:
            json.dump({"n": n, "max_steps": max_steps, "parejas": parejas, "victorias": victorias}, f, indent=1)
    return parejas, victorias


if __name__ == "__main__":
    from agente2.agentes import AGENTES
    from agente2.train import agente_por_nombre
    p = argparse.ArgumentParser()
    p.add_argument("--agentes", default="aleatorio,b0",
                   help=f"separados por comas: {list(AGENTES)}, red:{{exp}}_{{seed}} o ens:{{exp}}")
    p.add_argument("--n", type=int, default=200, help="partidas por pareja (la mitad con cada lado)")
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--nombre", default=None, help="si se da, guarda results/agente2/torneo_{nombre}.json")
    a = p.parse_args()
    torneo({x: agente_por_nombre(x) for x in a.agentes.split(",")}, a.n, a.max_steps, a.nombre)
