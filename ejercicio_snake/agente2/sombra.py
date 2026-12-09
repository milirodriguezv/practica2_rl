"""
Prueba "en sombra" de una candidata del paso 10 (PLAN.md, Paso 10) frente a la entrega actual (v9 + presupuesto).

La candidata juega de verdad contra varios rivales; la entrega recibe EXACTAMENTE las mismas observaciones
(con la firma oficial) y se anota qué habría hecho. Así se ve en qué situaciones cambia la decisión, sin que
las partidas se separen. Mide:
  - acciones distintas (cuántas y con qué horizontes),
  - errores (ERRORES de las dos), cortes por tiempo y tiempo por acción de la candidata (media, p99, máx.),
  - I1: decisiones con victoria forzada (horizonte > K) y si el rival muere de verdad en ≤ K pasos
    (si no, la candidata está aplazando la victoria: ver PLAN.md 10.1, riesgo 2).

Uso (las variables de entorno son las de medir_candidata.py):
    CODIGO=p10 IDEA1=1 python3 ejercicio_snake/agente2/sombra.py [--n 10] [--max-steps 200] [--rivales b4,cazador,...]
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente2.duelo import EMPATE, arbitro
from agente2.medir_candidata import IDEAS, cargar_modulo, candidata
from agente2.torneo import SEMILLA_TORNEO
from agente2.train import agente_por_nombre
from entornos.double_snake import TwoSnakeGymEnv

RIVALES = "b4,cazador,g3k7:ens:d10_liga"


def partida(cand, ref, rival, seed, lado, max_steps, reg):
    """Una partida: la candidata en el lado 'lado', el rival en el otro y la referencia en sombra."""
    env = TwoSnakeGymEnv(rows=8, cols=8, max_steps=max_steps)
    obs, _ = env.reset(seed=seed)
    victorias_vistas = []                   # (paso, K) de cada decisión con victoria forzada
    while True:
        cand.ULTIMOS_HORIZONTES = []            # que no se muestren los de la acción anterior
        t0 = time.perf_counter()
        a_cand = cand.snake_agent_2(obs, lado)          # firma oficial (enunciado v04)
        reg["tiempos"].append(time.perf_counter() - t0)
        a_ref = ref.snake_agent_2(obs, lado)
        reg["acciones"] += 1
        hor = list(getattr(cand, "ULTIMOS_HORIZONTES", []))
        K = getattr(cand, "ULTIMO_K", 0)
        if a_cand != a_ref:
            reg["distintas"].append({"paso": env.nsteps, "cand": a_cand, "ref": a_ref, "horizontes": hor, "K": K})
        d = getattr(cand, "D_VICTORIA", 0)
        if d:                                  # I1b: victoria forzada en ≤ d jugadas
            victorias_vistas.append((env.nsteps, d))
        elif hor and max(hor) > K:             # I1: victoria forzada en ≤ K jugadas
            victorias_vistas.append((env.nsteps, K))
        a_rival = rival(obs, 1 - lado)
        acciones = np.array([a_cand, a_rival] if lado == 0 else [a_rival, a_cand])
        obs, _, terminated, truncated, info = env.step(acciones)
        resultado = arbitro(info, terminated, truncated)
        if resultado is not None:
            ganador, causa = resultado
            fin = env.nsteps
            gano = ganador == lado
            reg["resultados"][("gana" if gano else "empate" if ganador == EMPATE else "pierde")] += 1
            for paso, k in victorias_vistas:
                reg["victorias"] += 1
                # Victoria forzada desde 'paso': el rival tiene que morir (o morir las dos siendo yo
                # más larga) como muy tarde en el paso 'paso + k'
                if gano and causa in ("choque", "choque simultáneo") and fin <= paso + k:
                    reg["victorias_cumplidas"] += 1
            reg["partidas_con_victoria"] += bool(victorias_vistas)
            reg["partidas_con_victoria_ganadas"] += bool(victorias_vistas) and gano
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10, help="partidas por rival (la mitad con cada lado)")
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--rivales", default=RIVALES)
    p.add_argument("--K", type=int, default=7)
    a = p.parse_args()
    torch.set_num_threads(1)

    cand = candidata("v9", a.K)              # código según CODIGO (p10) e interruptores IDEA*
    ref = cargar_modulo("referencia", RAIZ)  # la entrega actual: v9 + presupuesto de 50 ms
    if "PRESUPUESTO" in os.environ:          # mismo presupuesto en los dos lados (p. ej. 10 s = sin reloj)
        ref.PRESUPUESTO_S = cand.PRESUPUESTO_S
    ideas = " ".join(f"{i}={getattr(cand, i)}" for i in IDEAS if hasattr(cand, i))
    print(f"sombra: candidata [{os.environ.get('CODIGO', 'v9')} {ideas}] frente a la entrega | "
          f"{a.n} partidas por rival, max_steps = {a.max_steps}", flush=True)

    t_inicio = time.time()
    total = {"tiempos": [], "acciones": 0, "distintas": [], "victorias": 0, "victorias_cumplidas": 0,
             "partidas_con_victoria": 0, "partidas_con_victoria_ganadas": 0}
    for nombre in a.rivales.split(","):
        rival = agente_por_nombre(nombre)
        reg = {"tiempos": [], "acciones": 0, "distintas": [], "victorias": 0, "victorias_cumplidas": 0,
               "partidas_con_victoria": 0, "partidas_con_victoria_ganadas": 0,
               "resultados": {"gana": 0, "empate": 0, "pierde": 0}}
        for i in range(a.n):
            lado = 0 if i < a.n // 2 else 1
            partida(cand, ref, rival, SEMILLA_TORNEO + i % max(1, a.n // 2), lado, a.max_steps, reg)
        print(f"  contra {nombre:>22}: {reg['resultados']} | acciones {reg['acciones']}, distintas "
              f"{len(reg['distintas'])} | victorias forzadas vistas {reg['victorias']} "
              f"(cumplidas a tiempo: {reg['victorias_cumplidas']}) | partidas con victoria vista "
              f"{reg['partidas_con_victoria']} (ganadas {reg['partidas_con_victoria_ganadas']})", flush=True)
        for clave in total:
            total[clave] += reg[clave]

    t = np.array(total["tiempos"]) * 1000
    n_dist = len(total["distintas"])
    print(f"\nTOTAL: {total['acciones']} acciones, distintas {n_dist} ({100 * n_dist / max(1, total['acciones']):.2f} %)")
    print(f"  victorias forzadas vistas {total['victorias']}, cumplidas a tiempo (≤ d o ≤ K pasos) {total['victorias_cumplidas']}; "
          f"partidas con alguna {total['partidas_con_victoria']} (ganadas {total['partidas_con_victoria_ganadas']})")
    print(f"  tiempo por acción de la candidata: media {t.mean():.1f} ms, p99 {np.percentile(t, 99):.1f}, "
          f"máx. {t.max():.1f}; por encima de {1000 * cand.PRESUPUESTO_S:.0f} ms: {int((t > 1000 * cand.PRESUPUESTO_S).sum())}")
    print(f"  cortes por tiempo: candidata {cand.CORTES}, entrega {ref.CORTES} | errores: candidata {cand.ERRORES}, "
          f"entrega {ref.ERRORES}" + (f" | cortes en la búsqueda de la victoria (I1b): {cand.CORTES_VICTORIA}"
                                     if hasattr(cand, "CORTES_VICTORIA") else "")
          + (f" | decisiones en las que actuó I2: {cand.USOS_I2}" if getattr(cand, "IDEA2", 0) else ""))
    for d in total["distintas"][:15]:
        print(f"    distinta: paso {d['paso']}, candidata {d['cand']} / entrega {d['ref']}, horizontes {d['horizontes']} (K = {d['K']})")
    print(f"  {time.time() - t_inicio:.0f} s")
