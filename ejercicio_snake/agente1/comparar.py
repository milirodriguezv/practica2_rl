"""
Compara experimentos en el banco: media ± desviación ENTRE SEMILLAS de las frutas medias por tablero.

Uso:
    python3 ejercicio_snake/agente1/comparar.py base r1_fruta r2_espacio
Lee results/agente1/banco_{exp}_{seed}.json (todas las semillas que haya) y results/agente1/banco_heuristico.json.
"""

import glob
import json
import os
import sys

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente1.evaluate import RESULTADOS, TABLEROS


def cargar(exp):
    """Lista con los resultados del banco de cada semilla del experimento."""
    rutas = sorted(glob.glob(os.path.join(RESULTADOS, f"banco_{exp}_[0-9]*.json")))
    return [json.load(open(r))["resultados"] for r in rutas]


def comparar(exps):
    filas = {"heuristico": [json.load(open(os.path.join(RESULTADOS, "banco_heuristico.json")))["resultados"]]}
    filas.update({exp: cargar(exp) for exp in exps})
    cabecera = f"{'experimento':>12} | sem. | " + " | ".join(f"{n:>13}" for n in TABLEROS) + " | total oficial"
    print(cabecera)
    print("-" * len(cabecera))
    for exp, res in filas.items():
        if not res:
            print(f"{exp:>12} | sin resultados")
            continue
        celdas = []
        for nombre in TABLEROS:
            m = [r[nombre]["frutas_media"] for r in res]
            celdas.append(f"{np.mean(m):6.1f} ± {np.std(m):4.1f}")
        tot = [r["total_oficial"] for r in res]
        print(f"{exp:>12} | {len(res):>4} | " + " | ".join(celdas) + f" | {np.mean(tot):6.1f} ± {np.std(tot):4.1f}")
    # Bucles y choques: dónde falla cada uno
    print("\n% de partidas que llegan a max_steps (bucles) / que acaban chocando, media entre semillas")
    for exp, res in filas.items():
        if res:
            celdas = [f"{np.mean([r[n]['pct_max_steps'] for r in res]):3.0f} / {np.mean([r[n]['pct_choca'] for r in res]):3.0f}"
                      for n in TABLEROS]
            print(f"{exp:>12} |      | " + " | ".join(f"{c:>13}" for c in celdas))


if __name__ == "__main__":
    comparar(sys.argv[1:] or ["base"])
