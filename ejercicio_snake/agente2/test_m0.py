"""
Prueba del paso 11, M0 (respuesta de emergencia segura; PLAN.md, Paso 11).

  1. Con un error forzado dentro de _accion_1 / _accion_2 (solo en una copia del módulo cargada aquí; el
     archivo de la entrega no se toca), la emergencia sobrevive bastante más que devolver siempre 1.
  2. Sin errores, la entrega nueva decide EXACTAMENTE igual que la del commit de referencia: mismas acciones
     paso a paso (la referencia juega en sombra con las mismas observaciones), y ERRORES = 0.

Uso: python3 ejercicio_snake/agente2/test_m0.py [--ref carpeta_con_la_entrega_de_referencia]
"""

import argparse
import os
import sys

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente2.duelo import EMPATE, arbitro
from agente2.medir_candidata import cargar_modulo
from agente2.train import agente_por_nombre
from entornos.double_snake import TwoSnakeGymEnv
from entornos.snake import SnakeEnv

MAPA = np.zeros((15, 15), dtype=np.int32)
MAPA[2:5, 4] = 1
MAPA[7, 2:8] = 1
TABLEROS_1 = [dict(rows=8, cols=12, max_steps=1000), dict(rows=6, cols=6, max_steps=500),
              dict(rows=15, cols=15, max_steps=1000), dict(rows=15, cols=15, board_map=MAPA, max_steps=1000),
              dict(rows=10, cols=10, periodic=True, max_steps=1000)]


def falla(*args, **kwargs):
    raise RuntimeError("error forzado (prueba M0)")


def modulo_roto(nombre, fijo):
    """Copia de la entrega con _accion_1 y _accion_2 rotas; con fijo=True, la emergencia devuelve siempre 1
    (= la entrega anterior a M0)."""
    mod = cargar_modulo(nombre, RAIZ)
    mod._accion_1 = falla
    mod._accion_2 = falla
    if fijo:
        mod._accion_emergencia_1 = lambda obs: 1
        mod._accion_emergencia_2 = lambda obs, yo=None: 1
    return mod


def duelo(agente, rival, seed, lado, max_steps=200, ref=None, reg=None):
    """Una partida 8x8. agente(obs) -> acción de la serpiente 'lado'. Devuelve (pasos, resultado)."""
    env = TwoSnakeGymEnv(rows=8, cols=8, max_steps=max_steps)
    obs, _ = env.reset(seed=seed)
    while True:
        a = agente(obs)
        assert isinstance(a, int) and a in (0, 1, 2), a
        if ref is not None:
            reg["acciones"] += 1
            reg["distintas"] += a != ref(obs)
        b = rival(obs, 1 - lado)
        obs, _, terminated, truncated, info = env.step(np.array([a, b] if lado == 0 else [b, a]))
        resultado = arbitro(info, terminated, truncated)
        if resultado is not None:
            ganador = resultado[0]
            return env.nsteps, "gana" if ganador == lado else "empate" if ganador == EMPATE else "pierde"


def una(agente, kw, seed, ref=None, reg=None):
    """Una partida de una serpiente. Devuelve (pasos, frutas, choca)."""
    env = SnakeEnv(**kw)
    obs, _ = env.reset(seed=seed)
    pasos = frutas = 0
    while True:
        a = agente(obs)
        assert isinstance(a, int) and a in (0, 1, 2), a
        if ref is not None:
            reg["acciones"] += 1
            reg["distintas"] += a != ref(obs)
        obs, r, term, trunc, _ = env.step(a)
        pasos += 1
        frutas += r > 5
        if term or trunc:
            return pasos, frutas, term


def prueba_1(n):
    print("1. Error forzado: emergencia (M0) frente a devolver siempre 1")
    rivales = {"aleatorio": agente_por_nombre("aleatorio"), "b4": agente_por_nombre("b4")}
    for etiqueta, fijo in (("emergencia", False), ("siempre 1 ", True)):
        for forma in ("con id", "sin id"):
            mod = modulo_roto(f"roto_{fijo}_{forma[:3]}", fijo)
            for nombre, rival in rivales.items():
                pasos, res = [], {"gana": 0, "empate": 0, "pierde": 0}
                for i in range(n):
                    lado = i % 2
                    ag = (lambda o, l=lado: mod.snake_agent_2(o, l)) if forma == "con id" else mod.snake_agent_2
                    p, r = duelo(ag, rival, 50_000 + i, lado)
                    pasos.append(p)
                    res[r] += 1
                print(f"   duelo {etiqueta} {forma} contra {nombre:9s}: pasos medios {np.mean(pasos):6.1f} | {res}")
        mod = modulo_roto(f"roto1_{fijo}", fijo)
        pasos, choques = [], 0
        for kw in TABLEROS_1:
            for i in range(n // 5 or 1):
                p, _, choca = una(mod.snake_agent_1, kw, 50_000 + i)
                pasos.append(p)
                choques += choca
        print(f"   agente 1 {etiqueta} (5 tableros): pasos medios {np.mean(pasos):6.1f} | choca en {choques} de {len(pasos)}")
        print(f"   ERRORES contados: {mod.ERRORES} (esperado: uno por llamada)")


def prueba_2(n, carpeta_ref):
    print(f"2. Sin errores: entrega nueva frente a la de referencia ({carpeta_ref}), mismas observaciones")
    nueva = cargar_modulo("nueva", RAIZ)
    ref = cargar_modulo("referencia", carpeta_ref)
    reg = {"acciones": 0, "distintas": 0}
    for nombre in ("b4", "aleatorio"):
        rival = agente_por_nombre(nombre)
        for i in range(n // 2):
            lado = i % 2
            duelo(lambda o, l=lado: nueva.snake_agent_2(o, l), rival, 60_000 + i, lado,
                  ref=lambda o, l=lado: ref.snake_agent_2(o, l), reg=reg)
    print(f"   agente 2: {n} partidas, acciones {reg['acciones']}, distintas {reg['distintas']}")
    reg1 = {"acciones": 0, "distintas": 0}
    for j in range(n):
        una(nueva.snake_agent_1, TABLEROS_1[j % 4], 60_000 + j, ref=ref.snake_agent_1, reg=reg1)
    print(f"   agente 1: {n} partidas, acciones {reg1['acciones']}, distintas {reg1['distintas']}")
    print(f"   ERRORES: nueva {nueva.ERRORES}, referencia {ref.ERRORES}")
    ok = reg["distintas"] == 0 and reg1["distintas"] == 0 and nueva.ERRORES == 0
    print("   RESULTADO:", "IDÉNTICAS" if ok else "HAY DIFERENCIAS")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--ref", required=True, help="carpeta con snake_agents.py y el .npz de referencia")
    a = p.parse_args()
    prueba_1(a.n)
    prueba_2(a.n, a.ref)
