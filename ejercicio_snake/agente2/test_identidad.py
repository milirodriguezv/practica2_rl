"""
Prueba de la fase H: snake_agent_2 llamado con la firma oficial (obs, height, width), sin id, tiene que
deducir qué serpiente controla (sección 4 de snake_agents.py).

  1. Acierto: en cada paso, los candidatos de la memoria tienen que incluir la serpiente real.
     Se cuentan los pasos con la identidad resuelta (bien), con duda (las dos) y erróneos (debe ser 0).
     También el agente contra sí mismo, con las dos serpientes sin id (dos jugadores en el mismo módulo).
  2. Victorias: la misma entrega sin id frente a con id, contra los mismos rivales y semillas
     (torneo.enfrentar, la mitad de las partidas con cada lado).

Uso:
    python3 ejercicio_snake/agente2/test_identidad.py [--n 1000] [--rivales b3,b4,b2r,red:c_base_0]
"""

import argparse
import os
import sys

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

import snake_agents
from agente2.duelo import arbitro
from agente2.torneo import SEMILLA_TORNEO, enfrentar
from agente2.train import agente_por_nombre
from entornos.double_snake import TwoSnakeGymEnv


def sin_id(obs, yo):
    """Firma oficial: el 2.º argumento es la altura (8), no el id."""
    return snake_agents.snake_agent_2(obs, 8, 8)


def con_id(obs, yo):
    return snake_agents.snake_agent_2(obs, yo)


def medir_acierto(agente_0, agente_1, nuestros, n):
    """Juega n partidas y, tras cada llamada sin id, mira los candidatos de la memoria.
    nuestros = lados que juegan sin id (su orden de llamada coincide con n_llamada: 0, 1...)."""
    cuenta = {"bien": 0, "duda": 0, "mal": 0}
    pasos_duda = []                          # pasos hasta resolver la duda, por partida y lado
    for i in range(n):
        env = TwoSnakeGymEnv(rows=8, cols=8, max_steps=200)
        obs, _ = env.reset(seed=SEMILLA_TORNEO + i)
        paso, resuelto = 0, {}
        while True:
            acciones = [agente_0(obs, 0), agente_1(obs, 1)]
            for k, lado in enumerate(nuestros):
                cand = snake_agents._memoria[k]["candidatos"]
                if lado not in cand:
                    cuenta["mal"] += 1
                elif len(cand) == 2:
                    cuenta["duda"] += 1
                else:
                    cuenta["bien"] += 1
                    resuelto.setdefault(lado, paso)
            obs, _, terminated, truncated, info = env.step(np.array(acciones))
            paso += 1
            if arbitro(info, terminated, truncated) is not None:
                break
        for lado in nuestros:
            pasos_duda.append(resuelto.get(lado, paso))
    total = sum(cuenta.values())
    print(f"   pasos: {total} | identidad resuelta y correcta {100 * cuenta['bien'] / total:5.1f} % | "
          f"duda {100 * cuenta['duda'] / total:4.1f} % | ERRÓNEA {cuenta['mal']}")
    print(f"   pasos hasta resolver: media {np.mean(pasos_duda):.1f}, mediana {np.median(pasos_duda):.0f}, "
          f"máximo {np.max(pasos_duda)}")
    return cuenta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1000, help="partidas por rival (la mitad con cada lado)")
    p.add_argument("--rivales", default="b3,b4,b2r,red:c_base_0")
    a = p.parse_args()
    rivales = {r: agente_por_nombre(r) for r in a.rivales.split(",")}
    errores = 0

    print("1. Acierto de la identidad (firma oficial, sin id)")
    for nombre, rival in rivales.items():
        print(f" contra {nombre}, lado 0 y lado 1:")
        errores += medir_acierto(sin_id, rival, [0], a.n // 2)["mal"]
        errores += medir_acierto(rival, sin_id, [1], a.n // 2)["mal"]
    print(" contra sí misma (las dos serpientes sin id, mismo módulo):")
    errores += medir_acierto(sin_id, sin_id, [0, 1], a.n // 2)["mal"]

    print("\n2. Victorias: sin id frente a con id (mismas semillas)")
    for nombre, rival in rivales.items():
        r_sin, r_con = enfrentar(sin_id, rival, a.n), enfrentar(con_id, rival, a.n)
        print(f"   contra {nombre:>12}: sin id gana {r_sin['pct_gana']:5.1f} % (empate {r_sin['pct_empate']:4.1f} %) | "
              f"con id gana {r_con['pct_gana']:5.1f} % (empate {r_con['pct_empate']:4.1f} %)")

    print(f"\nErrores capturados por la protección de la entrega: {snake_agents.ERRORES}")
    errores += snake_agents.ERRORES
    print("OK: ninguna identidad errónea" if errores == 0 else f"FALLO: {errores} errores")
