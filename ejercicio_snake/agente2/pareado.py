"""
Comparación PAREADA de dos versiones del agente 2 (paso 10, PLAN.md): la misma partida (rival, semilla y
lado) se juega una vez con la BASE y otra con la CANDIDATA, y se compara partida a partida.

Por qué: si las dos versiones deciden igual casi siempre, la mayoría de partidas acaban igual y no dicen
nada. Todo el efecto está en las partidas DISCORDANTES (una gana y la otra no). Comparar así es mucho
más preciso que comparar dos porcentajes medidos por separado.
  Ejemplo: 1200 partidas, 30 discordantes a favor y 15 en contra -> diferencia (30 − 15) / 1200 = +1,25
  puntos, con un error de ±0,6 (comparando porcentajes sueltos, ±2). Si la idea no hiciera nada, las 45
  discordantes se repartirían como una moneda: sacar 30 o más (o 15 o menos) tiene p ≈ 0,04.

Las dos versiones salen de agente2/candidata_p10/snake_agents.py (con todo apagado = la entrega v9 +
presupuesto, comprobado en sombra) con los interruptores indicados. Ganar = ganar (empatar cuenta como
perder, como en la competición).

Para que la MISMA versión dé siempre la misma partida (comprobado: base = cand -> 0 discordantes):
  - los rivales con azar (b2r, b3r) se crean de nuevo en cada partida con la semilla de la partida
    (en agentes.py son un único objeto, cuyo generador avanza de una partida a otra);
  - el presupuesto de tiempo es de 10 s por defecto (--presupuesto): sin cortes por reloj, que dependen
    de la carga de la máquina. Así se mide solo la LÓGICA de decisión; el tiempo real se mide en sombra.

Uso:
    python3 ejercicio_snake/agente2/pareado.py --base "" --cand "IDEA1B=1" --rivales b4,cazador --n 300 \
        --max-steps 200 --nombre i1b_ms200_a
    python3 ejercicio_snake/agente2/pareado.py --resumir i1b_ms200_a i1b_ms200_b ...   (junta varios)
Guarda results/agente2/pareado/{nombre}.json con el resultado de cada partida.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente2.agentes import AGENTES, con_ruido
from agente2.duelo import EMPATE
from agente2.medir_candidata import DIR_P10, cargar_modulo
from agente2.torneo import SEMILLA_TORNEO, jugar_duelo
from agente2.train import agente_por_nombre
from utils.rutas import resultados

CARPETA = os.path.join(resultados(2), "pareado")
RUIDOSOS = {"b2r": ("b2", 0.05), "b3r": ("b3", 0.05)}     # como en agentes.py, pero con semilla por partida


def crear_rival(nombre, seed):
    if nombre in RUIDOSOS:
        base, epsilon = RUIDOSOS[nombre]
        return con_ruido(AGENTES[base], epsilon, seed=seed)
    return agente_por_nombre(nombre)


def version(nombre, interruptores, presupuesto, carpeta=DIR_P10):
    """Copia del snake_agents.py de 'carpeta' (por defecto la candidata del paso 10) con los interruptores
    'IDEA1B=1,IDEA2=...' o 'DELTA_TERRITORIO=0.05' ('' = todo apagado). Valor con punto = decimal."""
    mod = cargar_modulo(nombre, carpeta)
    mod.PRESUPUESTO_S = presupuesto
    for par in filter(None, interruptores.split(",")):
        clave, valor = par.split("=")
        assert hasattr(mod, clave), f"la candidata no tiene el interruptor {clave}"
        setattr(mod, clave, float(valor) if "." in valor else int(valor))
    return mod


def jugar(mod, rival_nombre, seed, lado, max_steps):
    """Una partida de 'mod' (firma oficial) en el lado 'lado' contra un rival recién creado."""
    mod.reiniciar_memoria()
    rival = crear_rival(rival_nombre, seed)
    yo = lambda obs, j: mod.snake_agent_2(obs, j)        # firma oficial (enunciado v04)
    r = jugar_duelo(yo, rival, seed, max_steps=max_steps) if lado == 0 else \
        jugar_duelo(rival, yo, seed, max_steps=max_steps)
    return {"gana": r["ganador"] == lado, "empate": r["ganador"] == EMPATE, "causa": r["causa"],
            "pasos": r["pasos"], "frutas": r["frutas"][lado], "frutas_rival": r["frutas"][1 - lado]}


def p_moneda(a, b):
    """Prueba del signo (bilateral): probabilidad de un reparto tan desigual como a / b o más si cada
    partida discordante fuera una moneda al aire."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def resumen(partidas, titulo):
    """Imprime la comparación pareada de una lista de partidas [{base: ..., cand: ...}]."""
    n = len(partidas)
    d = np.array([int(p["cand"]["gana"]) - int(p["base"]["gana"]) for p in partidas])
    a, b = int((d == 1).sum()), int((d == -1).sum())
    media, error = 100 * d.mean(), 100 * d.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
    pct = lambda v: 100 * np.mean([p[v]["gana"] for p in partidas])
    frutas = lambda v: np.mean([p[v]["frutas"] for p in partidas])
    print(f"{titulo:>26}: {n} partidas | base {pct('base'):5.1f} % -> cand {pct('cand'):5.1f} % | "
          f"discordantes {a} a favor / {b} en contra | diferencia {media:+.2f} ± {1.96 * error:.2f} "
          f"(IC 95 %) | p = {p_moneda(a, b):.3f} | frutas {frutas('base'):.1f} -> {frutas('cand'):.1f}")
    return {"n": n, "a_favor": a, "en_contra": b, "diferencia": media, "ic95": 1.96 * error}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="", help="interruptores de la base ('' = la entrega)")
    p.add_argument("--cand", default="", help="interruptores de la candidata")
    p.add_argument("--rivales", default="")
    p.add_argument("--n", type=int, default=100, help="partidas por rival (la mitad con cada lado)")
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--semilla", type=int, default=SEMILLA_TORNEO, help="primera semilla")
    p.add_argument("--presupuesto", type=float, default=10.0, help="segundos por acción (10 = sin cortes)")
    p.add_argument("--nombre", default=None)
    p.add_argument("--entrega", action="store_true",
                   help="base y candidata salen del snake_agents.py de la entrega (paso 11), no de candidata_p10")
    p.add_argument("--resumir", nargs="*", help="nombres de resultados guardados que juntar")
    a = p.parse_args()

    if a.resumir:
        todas = []
        for nombre in a.resumir:
            with open(os.path.join(CARPETA, f"{nombre}.json")) as f:
                datos = json.load(f)
            print(f"{nombre}: base [{datos['base']}] / cand [{datos['cand']}], max_steps = {datos['max_steps']}")
            for rival in sorted({x["rival"] for x in datos["partidas"]}):
                resumen([x for x in datos["partidas"] if x["rival"] == rival], rival)
            todas += datos["partidas"]
        resumen(todas, "TOTAL")
        sys.exit(0)

    torch.set_num_threads(1)
    carpeta = RAIZ if a.entrega else DIR_P10
    base, cand = version("base", a.base, a.presupuesto, carpeta), version("cand", a.cand, a.presupuesto, carpeta)
    print(f"pareado ({carpeta}): base [{a.base or 'todo apagado'}] / cand [{a.cand}] | {a.n} partidas por rival, "
          f"max_steps = {a.max_steps}, semillas desde {a.semilla}, presupuesto {a.presupuesto} s", flush=True)
    t0 = time.time()
    partidas = []
    for rival in a.rivales.split(","):
        propias = []
        for i in range(a.n):
            lado, seed = (0 if i < a.n // 2 else 1), a.semilla + i % max(1, a.n // 2)
            propias.append({"rival": rival, "seed": seed, "lado": lado,
                            "base": jugar(base, rival, seed, lado, a.max_steps),
                            "cand": jugar(cand, rival, seed, lado, a.max_steps)})
        resumen(propias, rival)
        partidas += propias
    if len(a.rivales.split(",")) > 1:
        resumen(partidas, "TOTAL")
    print(f"   errores: base {base.ERRORES}, cand {cand.ERRORES} | cortes: base {base.CORTES}, cand {cand.CORTES} "
          f"| {time.time() - t0:.0f} s", flush=True)
    if a.nombre:
        os.makedirs(CARPETA, exist_ok=True)
        with open(os.path.join(CARPETA, f"{a.nombre}.json"), "w") as f:
            json.dump({"base": a.base, "cand": a.cand, "max_steps": a.max_steps, "partidas": partidas}, f)
