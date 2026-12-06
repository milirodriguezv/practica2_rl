"""
Fase I (paso 3 de la hoja de ruta, PLAN.md 6.5): diagnóstico de las partidas que NO ganamos.

Juega un agente (por defecto la entrega con la firma oficial) contra cada rival y, para cada partida
que no gana, apunta:

  Si muere chocando (sola o a la vez que el rival):
    contra qué   borde / mi cuerpo / cuerpo del rival / cabeza contra cabeza (misma celda) /
                 intercambio (cada cabeza entra donde estaba la otra)
    situación    en el paso anterior a morir, según analizar_acciones (estático: no sabe qué hará el rival):
                   "evitable"     había una acción que no chocaba y sin riesgo de choque de cabeza;
                   "solo riesgo"  todas las que no chocaban tenían riesgo;
                   "sin salida"   todas chocaban.
    trampa       cuántos pasos antes de morir tuvo por última vez una acción con espacio libre >= su
                 longitud (sin encerrarse). 1-2 pasos: la trampa se ve de cerca; muchos: se formó despacio
                 (información espacial a varios pasos: lo que podría aportar una CNN).
  Si acaba por tiempo (empate o derrota):
    frutas mías y del rival, y pasos desde mi última fruta (¿dejé de comer y di vueltas?).

Uso:
    python3 ejercicio_snake/agente2/diagnostico.py [--agente entrega] [--n 1000] [--rivales b4,red:c_base_0]
Guarda results/agente2/diagnostico_{nombre o agente}.json.
"""

import argparse
import copy
import json
import os
import sys
from collections import Counter

import numpy as np
import torch

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente2.agentes import analizar_acciones
from agente2.duelo import EMPATE, arbitro, perspectiva
from agente2.evaluar_grupo import GRUPO_DECISION
from agente2.torneo import SEMILLA_TORNEO
from agente2.train import agente_por_nombre
from entornos.double_snake import TwoSnakeGymEnv
from utils.tablero import DIRS


def cuerpo(obs, j):
    n = int(obs[f"length_{j}"])
    return [tuple(int(v) for v in seg) for seg in obs[f"snake_body_{j}"][:n]]


def nueva_cabeza(obs, j, accion):
    """Celda a la que va la cabeza de la serpiente j con esa acción (sin recortar: puede salir del tablero)."""
    d = (int(obs[f"direction_{j}"]) + accion - 1) % 4
    r, c = cuerpo(obs, j)[0]
    r, c = r + DIRS[d][0], c + DIRS[d][1]
    if int(obs["periodic"]):
        r, c = r % int(obs["height"]), c % int(obs["width"])
    return (r, c)


def contra_que(obs, yo, acciones):
    """Contra qué choca mi serpiente en el paso que va de obs al final (acciones = [a0, a1])."""
    rival = 1 - yo
    h, w = int(obs["height"]), int(obs["width"])
    mia, suya = nueva_cabeza(obs, yo, acciones[yo]), nueva_cabeza(obs, rival, acciones[rival])
    yo_c, rival_c = cuerpo(obs, yo), cuerpo(obs, rival)
    fruta = tuple(int(v) for v in obs["fruit"])
    if not (0 <= mia[0] < h and 0 <= mia[1] < w):
        return "borde"
    if mia == suya:
        return "cabeza contra cabeza"
    if mia == rival_c[0] and suya == yo_c[0]:
        return "intercambio"
    # La cola de cada una se libera salvo que esa serpiente coma en este paso
    mi_cuerpo = yo_c if mia == fruta else yo_c[:-1]
    su_cuerpo = rival_c if suya == fruta else rival_c[:-1]
    if mia in mi_cuerpo:
        return "mi cuerpo"
    if mia in su_cuerpo:
        return "cuerpo del rival"
    return "otro"


def situacion(obs, yo):
    """'evitable', 'solo riesgo' o 'sin salida' (ver el docstring del módulo)."""
    acciones, _ = analizar_acciones(obs, yo)
    if any(x is not None and not x["riesgo"] for x in acciones):
        return "evitable"
    if any(x is not None for x in acciones):
        return "solo riesgo"
    return "sin salida"


def pasos_desde_espacio(historia, yo):
    """Pasos hacia atrás desde el último estado hasta el último en que alguna acción dejaba espacio libre
    >= mi longitud. Si nunca lo tuvo, el número de pasos jugados."""
    for k, obs in enumerate(reversed(historia)):
        acciones, ctx = analizar_acciones(obs, yo)
        largo = len(ctx["tab"]["cuerpo"])
        if any(x is not None and x["espacio"] >= largo for x in acciones):
            return k
    return len(historia)


def jugar_y_diagnosticar(agente, rival, lado, seed, max_steps=200):
    """Una partida con mi agente en 'lado'. Devuelve None si gano; si no, un diccionario con el diagnóstico."""
    env = TwoSnakeGymEnv(rows=8, cols=8, max_steps=max_steps)
    obs, _ = env.reset(seed=seed)
    historia, ultima_fruta, frutas_antes = [], 0, 0
    while True:
        historia.append(copy.deepcopy(obs))
        acciones = [agente(obs, 0), rival(obs, 1)] if lado == 0 else [rival(obs, 0), agente(obs, 1)]
        obs_antes = historia[-1]
        obs, _, terminated, truncated, info = env.step(np.array(acciones))
        if info["scores"][lado] > frutas_antes:
            frutas_antes, ultima_fruta = info["scores"][lado], env.nsteps
        resultado = arbitro(info, terminated, truncated)
        if resultado is None:
            continue
        ganador, causa = resultado
        if ganador == lado:
            return None
        d = {"resultado": "empate" if ganador == EMPATE else "pierde", "causa": causa, "pasos": env.nsteps,
             "frutas": int(info["scores"][lado]), "frutas_rival": int(info["scores"][1 - lado])}
        if not info["alive"][lado]:                       # he muerto chocando
            d["contra"] = contra_que(obs_antes, lado, acciones)
            d["situacion"] = situacion(obs_antes, lado)
            d["pasos_trampa"] = pasos_desde_espacio(historia, lado)
        else:                                              # por tiempo (o muere el rival y gano: no llega aquí)
            d["sin_comer"] = env.nsteps - ultima_fruta
        return d


def resumen(diags, n):
    """Imprime las tablas de causas de un rival."""
    choques = [d for d in diags if "contra" in d]
    tiempo = [d for d in diags if "sin_comer" in d]
    print(f"   no gana {len(diags)}/{n}: {len(choques)} por choque, {len(tiempo)} por tiempo")
    if choques:
        for clave in ("contra", "situacion"):
            c = Counter(d[clave] for d in choques)
            print(f"     {clave:>10}: " + ", ".join(f"{k} {v} ({100 * v / len(choques):.0f} %)" for k, v in c.most_common()))
        t = np.array([d["pasos_trampa"] for d in choques])
        print(f"     trampa (pasos desde la última vez con espacio >= longitud): 0 {np.mean(t == 0) * 100:.0f} % | "
              f"1-2 {np.mean((t >= 1) & (t <= 2)) * 100:.0f} % | 3-5 {np.mean((t >= 3) & (t <= 5)) * 100:.0f} % | "
              f"> 5 {np.mean(t > 5) * 100:.0f} % | mediana {np.median(t):.0f}")
    if tiempo:
        sc = np.array([d["sin_comer"] for d in tiempo])
        fr = np.array([d["frutas"] for d in tiempo])
        fr_r = np.array([d["frutas_rival"] for d in tiempo])
        print(f"     tiempo: mis frutas {fr.mean():.1f} vs rival {fr_r.mean():.1f}; pasos sin comer al final: "
              f"mediana {np.median(sc):.0f}, > 100 en el {np.mean(sc > 100) * 100:.0f} %")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agente", default="entrega")
    p.add_argument("--n", type=int, default=1000, help="partidas por rival (la mitad con cada lado)")
    p.add_argument("--rivales", default=",".join(GRUPO_DECISION + ["b3"]))
    p.add_argument("--nombre", default=None, help="sufijo del archivo de salida (por defecto, el agente)")
    a = p.parse_args()
    torch.set_num_threads(1)
    agente = agente_por_nombre(a.agente)
    todo = {}
    for nombre in a.rivales.split(","):
        rival = agente_por_nombre(nombre)
        diags = []
        for i in range(a.n):
            lado = 0 if i < a.n // 2 else 1
            d = jugar_y_diagnosticar(agente, rival, lado, SEMILLA_TORNEO + i % (a.n // 2))
            if d is not None:
                diags.append({**d, "lado": lado, "partida": i})
        print(f" {a.agente} contra {nombre}:", flush=True)
        resumen(diags, a.n)
        todo[nombre] = diags
    with open(os.path.join(RAIZ, "results", "agente2", f"diagnostico_{a.nombre or a.agente}.json"), "w") as f:
        json.dump(todo, f, indent=1)
