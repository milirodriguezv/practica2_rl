"""
Prueba rápida del paso 11, M1 (desempate por territorio; PLAN.md, Paso 11).

  1. Con DELTA_TERRITORIO = 0, la entrega decide EXACTAMENTE igual que la de referencia (presupuesto 10 s en
     las dos, para que el reloj no introduzca diferencias).
  2. Con DELTA_TERRITORIO > 0 y el presupuesto real (50 ms): tiempo por acción (media, p99, máx.), en
     cuántas decisiones cambia la acción frente a δ = 0 (en sombra) y ERRORES.
  3. Caso a mano: territorio de cada acción en la apertura de la semilla 4056 contra 'agresivo'.

Uso: python3 ejercicio_snake/agente2/test_m1.py --ref CARPETA_REFERENCIA [--n 20]
"""

import argparse
import os
import sys
import time

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente2.medir_candidata import cargar_modulo
from agente2.train import agente_por_nombre
from entornos.double_snake import TwoSnakeGymEnv

RIVALES = ("b4", "cazador", "g3k7:ens:d10_liga")


def sombra(cand, ref, n, max_steps=200):
    """cand juega contra los RIVALES; ref recibe las mismas observaciones. Devuelve tiempos y diferencias."""
    tiempos, acciones, distintas = [], 0, 0
    for nombre in RIVALES:
        rival = agente_por_nombre(nombre)
        for i in range(n):
            lado = i % 2
            cand.reiniciar_memoria()
            ref.reiniciar_memoria()
            env = TwoSnakeGymEnv(rows=8, cols=8, max_steps=max_steps)
            obs, _ = env.reset(seed=70_000 + i)
            while True:
                t0 = time.perf_counter()
                a = cand.snake_agent_2(obs, lado)
                tiempos.append(time.perf_counter() - t0)
                acciones += 1
                distintas += a != ref.snake_agent_2(obs, lado)
                b = rival(obs, 1 - lado)
                obs, _, term, trunc, _ = env.step(np.array([a, b] if lado == 0 else [b, a]))
                if term or trunc:
                    break
    t = 1000 * np.array(tiempos)
    return acciones, distintas, t.mean(), np.percentile(t, 99), t.max()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--n", type=int, default=20, help="partidas por rival")
    a = p.parse_args()

    print("1. δ = 0 frente a la entrega de referencia (presupuesto 10 s en las dos)")
    nueva, ref = cargar_modulo("nueva", RAIZ), cargar_modulo("ref", a.ref)
    nueva.PRESUPUESTO_S = ref.PRESUPUESTO_S = 10.0
    acc, dist, *_ = sombra(nueva, ref, a.n // 3 + 1)
    print(f"   acciones {acc}, distintas {dist}, ERRORES {nueva.ERRORES} / {ref.ERRORES}")

    print("2. δ > 0 con el presupuesto real (50 ms), frente a δ = 0 en sombra")
    for delta in (0.0, 0.05, 0.10):
        cand, base = cargar_modulo(f"c{delta}", RAIZ), cargar_modulo(f"b{delta}", RAIZ)
        cand.DELTA_TERRITORIO = delta
        acc, dist, media, p99, maximo = sombra(cand, base, a.n)
        print(f"   δ = {delta:.2f}: acciones {acc}, distintas {dist} ({100 * dist / acc:.1f} %) | tiempo media "
              f"{media:.1f} ms, p99 {p99:.1f}, máx. {maximo:.1f} | ERRORES {cand.ERRORES}", flush=True)

    print("3. Territorio en la apertura (semilla 4056, lado 0), primeros pasos de la partida")
    env = TwoSnakeGymEnv(rows=8, cols=8, max_steps=200)
    obs, _ = env.reset(seed=4056)
    e = nueva.estado_desde_obs(obs, 0)
    print(f"   paso 0: territorio por acción {[nueva.territorio(e, x) for x in range(3)]}")
