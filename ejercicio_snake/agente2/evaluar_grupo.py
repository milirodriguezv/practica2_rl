"""
Mide un agente contra el GRUPO DE DECISIÓN (paso 1 de la hoja de ruta, PLAN.md 6.5): rivales que imitan
lo que pueden traer los otros grupos. Es la regla con la que se decide si un cambio entra en la entrega.

  v0            agent_v0 del profesor (lo más simple)
  codicioso     heurístico del agente 1 con el rival como pared (va a la fruta sin pensar en el rival)
  aleat_seguro  al azar entre las acciones que no chocan
  b1            un agente 1 entrenado, viendo al rival como pared (lo que haría un grupo que reutiliza su agente 1)
  b4            agresivo: busca el choque de cabezas cuando es más largo
  red:c_base_0  red pasiva: sobrevive y espera a que el otro choque

Métrica: % de victorias medio (empatar = perder). También se guardan empates y causas.

Uso:
    python3 ejercicio_snake/agente2/evaluar_grupo.py --agente entrega --n 1000 --nombre linea_base
Guarda results/agente2/grupo_{nombre}.json.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente2.torneo import enfrentar
from agente2.train import agente_por_nombre
from utils.rutas import resultados

GRUPO_DECISION = ["v0", "codicioso", "aleat_seguro", "b1", "b4", "red:c_base_0"]


def evaluar_grupo(agente, n=1000, max_steps=200):
    """Resultados de 'agente' contra cada rival del grupo (n partidas, la mitad con cada lado)."""
    res = {}
    for r in GRUPO_DECISION:
        t = time.time()
        x = enfrentar(agente, agente_por_nombre(r), n, max_steps)
        res[r] = x
        print(f"   contra {r:>13}: gana {x['pct_gana']:5.1f} % | empate {x['pct_empate']:4.1f} % | "
              f"pierde {x['pct_pierde']:5.1f} % | frutas {x['frutas_a']:4.1f} / {x['frutas_b']:4.1f} | "
              f"{time.time() - t:4.0f} s", flush=True)
        print(f"   {'':>20} causas: {x['causas']}", flush=True)
    res["pct_gana_medio"] = float(np.mean([res[r]["pct_gana"] for r in GRUPO_DECISION]))
    res["pct_empate_medio"] = float(np.mean([res[r]["pct_empate"] for r in GRUPO_DECISION]))
    print(f"   MEDIA: gana {res['pct_gana_medio']:.1f} % | empate {res['pct_empate_medio']:.1f} %")
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agente", default="entrega", help="nombre de AGENTES, red:{exp}_{seed} o ens:{exp}")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--nombre", default=None, help="si se da, guarda results/agente2/grupo_{nombre}.json")
    a = p.parse_args()
    torch.set_num_threads(1)
    print(f"{a.agente} contra el grupo de decisión ({a.n} partidas por rival, max_steps = {a.max_steps}):")
    res = evaluar_grupo(agente_por_nombre(a.agente), a.n, a.max_steps)
    if a.nombre:
        res.update(agente=a.agente, n=a.n, max_steps=a.max_steps)
        with open(os.path.join(resultados(2), f"grupo_{a.nombre}.json"), "w") as f:
            json.dump(res, f, indent=1)
