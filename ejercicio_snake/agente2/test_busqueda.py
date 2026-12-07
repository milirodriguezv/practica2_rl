"""
Comprueba la búsqueda de la fase G3 (agente2/busqueda.py) ANTES de usarla (paso 4b, PLAN.md 6.5).

  1. Simulador = entorno: en N transiciones reales (duelos B3 contra B3 con un 20 % de acciones al azar),
     simular_paso da los mismos vivos/muertos que env.step y, si siguen las dos, los mismos cuerpos,
     direcciones y (si nadie come) la misma fruta. Desde los dos puntos de vista (yo = 0 y yo = 1).
  2. Casos a mano: choque de cabezas con igual longitud (mueren las dos), siendo más largo (gana el largo),
     intercambio de celdas (mueren las dos), perseguir la propia cola (se puede), cola que NO se libera
     porque esa serpiente come (choca).
  3. K = 1 frente a G1: horizonte(a) = 0 si y solo si la acción choca o tiene riesgo de choque de cabeza
     (analizar_acciones). Se cuenta en cuántas acciones coinciden (y se enseñan las que no).
  4. Tiempo por acción (las 3 acciones) con K = 1, 2 y 3: medio y máximo.

Uso:
    python3 ejercicio_snake/agente2/test_busqueda.py [--n 20000]
Termina con código 1 si falla la prueba 1 o la 2.
"""

import argparse
import os
import sys
import time

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente2.agentes import AGENTES, analizar_acciones
from agente2.busqueda import estado_desde_obs, horizontes, simular_paso
from entornos.double_snake import TwoSnakeGymEnv


def transiciones(n, seed=0):
    """Lista de (obs, acciones, obs_siguiente, info) de duelos reales."""
    env = TwoSnakeGymEnv(rows=8, cols=8, max_steps=200)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    lista = []
    while len(lista) < n:
        acciones = [AGENTES["b3"](obs, 0) if rng.random() < 0.8 else int(rng.integers(3)),
                    AGENTES["b3"](obs, 1) if rng.random() < 0.8 else int(rng.integers(3))]
        sig, _, term, trunc, info = env.step(np.array(acciones))
        lista.append((obs, acciones, sig, info))
        obs = sig
        if term or trunc:
            obs, _ = env.reset(seed=int(rng.integers(2**31)))
    return lista


def estado_a_mano(cuerpo_yo, dir_yo, cuerpo_rival, dir_rival, fruta=(-1, -1)):
    return {"cuerpos": (list(cuerpo_yo), list(cuerpo_rival)), "dirs": (dir_yo, dir_rival),
            "fruta": fruta, "h": 8, "w": 8, "periodic": False}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20000)
    a = p.parse_args()
    ok = True

    # 1. Simulador = entorno
    lista = transiciones(a.n)
    bien, total = 0, 0
    for obs, acciones, sig, info in lista:
        for yo in (0, 1):
            e = estado_desde_obs(obs, yo)
            nuevo, muero, muere_rival = simular_paso(e, acciones[yo], acciones[1 - yo])
            vivos_ok = (not muero) == info["alive"][yo] and (not muere_rival) == info["alive"][1 - yo]
            if vivos_ok and nuevo is not None:
                real = estado_desde_obs(sig, yo)
                comio = sum(info["scores"]) > 0 and real["fruta"] != e["fruta"]
                vivos_ok = (nuevo["cuerpos"] == real["cuerpos"] and nuevo["dirs"] == real["dirs"]
                            and (comio or nuevo["fruta"] == real["fruta"]))
            bien += vivos_ok
            total += 1
    print(f"1. Simulador = entorno: {bien}/{total} transiciones idénticas")
    ok &= bien == total

    # 2. Casos a mano (8x8; dirección 0 arriba, 1 derecha, 2 abajo, 3 izquierda; acción 1 = recto)
    casos = {}
    # Las dos van hacia (3,4) con la misma longitud -> mueren las dos
    e = estado_a_mano([(3, 3), (3, 2), (3, 1)], 1, [(3, 5), (3, 6), (3, 7)], 3)
    casos["choque de cabezas, igual longitud: mueren las dos"] = simular_paso(e, 1, 1)[1:] == (True, True)
    # Yo más largo -> muere solo el rival
    e = estado_a_mano([(3, 3), (3, 2), (3, 1), (3, 0)], 1, [(3, 5), (3, 6), (3, 7)], 3)
    casos["choque de cabezas, yo más largo: muere el rival"] = simular_paso(e, 1, 1)[1:] == (False, True)
    # Cabezas pegadas que se cruzan (intercambio) -> mueren las dos
    e = estado_a_mano([(3, 3), (3, 2), (3, 1)], 1, [(3, 4), (3, 5), (3, 6)], 3)
    casos["intercambio de celdas: mueren las dos"] = simular_paso(e, 1, 1)[1:] == (True, True)
    # Cuadrado 2x2: la cabeza entra donde estaba la cola, que se libera -> sigue viva
    e = estado_a_mano([(3, 3), (4, 3), (4, 4), (3, 4)], 0, [(7, 7), (7, 6), (7, 5)], 3)
    casos["perseguir la propia cola: sigue viva"] = simular_paso(e, 2, 1)[1] is False
    # El rival (cabeza (3,5) mirando arriba, cola en (2,4)) sigue recto a (2,5), donde está la fruta: come,
    # y su cola NO se libera. Yo entro en (2,4), su cola -> muero
    e = estado_a_mano([(2, 3), (2, 2), (2, 1)], 1, [(3, 5), (3, 4), (2, 4)], 0, fruta=(2, 5))
    casos["la cola del rival no se libera si come: muero"] = simular_paso(e, 1, 1)[1] is True
    e2 = dict(e, fruta=(-1, -1))
    casos["...y si no come, sí se libera: sigo vivo"] = simular_paso(e2, 1, 1)[1] is False
    for nombre, bien_caso in casos.items():
        print(f"2. {nombre}: {'OK' if bien_caso else 'FALLO'}")
        ok &= bool(bien_caso)

    # 3. K = 1 frente a G1
    coinciden, n_acc, distintos = 0, 0, []
    for obs, *_ in lista[:5000]:
        for yo in (0, 1):
            hor = horizontes(obs, yo, 1)
            acc, _ = analizar_acciones(obs, yo)
            for k in range(3):
                g1_malo = acc[k] is None or acc[k]["riesgo"]
                n_acc += 1
                if (hor[k] == 0) == g1_malo:
                    coinciden += 1
                elif len(distintos) < 3:
                    distintos.append((k, hor[k], "choca" if acc[k] is None else f"riesgo={acc[k]['riesgo']}"))
    print(f"3. K = 1 frente a G1: {coinciden}/{n_acc} acciones con la misma valoración"
          + (f" (ejemplos distintos: {distintos})" if distintos else ""))

    # 4. Tiempo por acción
    muestras = [obs for obs, *_ in lista[:500]]
    for K in (1, 2, 3):
        tiempos = []
        for obs in muestras:
            t = time.perf_counter()
            horizontes(obs, 0, K)
            tiempos.append((time.perf_counter() - t) * 1000)
        print(f"4. K = {K}: {np.mean(tiempos):.2f} ms de media, {np.max(tiempos):.1f} ms como máximo (las 3 acciones)")

    print("TODO OK" if ok else "HAY FALLOS")
    sys.exit(0 if ok else 1)
