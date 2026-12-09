"""
Pruebas a mano de I2 (paso 10, "comer cuando es seguro") sobre la candidata del paso 10.

  1. Casos a mano: (a) fruta arriba y rival lejos: las dos variantes giran hacia la fruta;
     (b) fruta pegada al rival: "siempre" va hacia ella, "prudente" no actúa (decide Q, como sin I2).
  2. Invariantes en transiciones reales (presupuesto de 10 s, sin cortes), con IDEA1B = 1 en todas:
     - IDEA2 = 0 decide igual que la base (v9 + I1b);
     - con IDEA2 = 1 y 2, la acción elegida tiene SIEMPRE el horizonte máximo (I2 nunca baja la seguridad)
       y, si I2 actuó, deja la fruta a la distancia mínima entre las acciones posibles (en la prudente,
       entre las que llegan antes que el rival y mantienen el camino a la cola).

Uso:
    python3 ejercicio_snake/agente2/test_i2.py [--n 2000]
"""

import argparse
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente2.medir_candidata import DIR_P10, cargar_modulo
from agente2.test_busqueda import transiciones
from agente2.test_paso10 import obs_a_mano

cand = cargar_modulo("cand_i2", DIR_P10)
cand.PRESUPUESTO_S = 10.0
cand.IDEA1B = 1


def decide(obs, idea2):
    cand.IDEA2 = idea2
    cand.reiniciar_memoria()
    usos = cand.USOS_I2
    a = cand.snake_agent_2(obs, 0)
    return a, list(cand.ULTIMOS_HORIZONTES), cand.USOS_I2 > usos


def casos():
    ok = True
    # Mi serpiente en la fila 4 mirando a la derecha; rival abajo a la derecha, mirando a la izquierda
    yo = [(4, 2), (4, 1), (4, 0)]
    rival = [(7, 5), (7, 6), (7, 7)]
    # (a) fruta arriba (1, 2): girar a la izquierda (acción 0 = arriba) la deja a 3 pasos
    obs = obs_a_mano(yo, 1, rival, 3, fruta=(1, 2))
    r = {i: decide(obs, i) for i in (0, 1, 2)}
    print(f"(a) fruta arriba, rival lejos: sin I2 {r[0][0]}, siempre {r[1][0]}, prudente {r[2][0]} "
          f"(esperado 0 en las dos variantes) | horizontes {r[0][1]}")
    ok &= r[1][0] == 0 and r[2][0] == 0
    # (b) fruta pegada al rival (6, 5): llega él antes
    obs = obs_a_mano(yo, 1, rival, 3, fruta=(6, 5))
    r = {i: decide(obs, i) for i in (0, 1, 2)}
    info = cand.info_fruta(obs, 0)
    print(f"(b) fruta junto al rival: sin I2 {r[0][0]}, siempre {r[1][0]}, prudente {r[2][0]} "
          f"(esperado: prudente = sin I2) | info {info}")
    ok &= r[2][0] == r[0][0]
    return ok


def invariantes(n):
    lista = transiciones(n, seed=7)
    distintas = {1: 0, 2: 0}
    usos = {1: 0, 2: 0}
    fallos = 0
    for obs, _, _, _ in lista:
        if int(obs["length_0"]) == 0 or int(obs["length_1"]) == 0:
            continue
        a0, h0, _ = decide(obs, 0)
        for i in (1, 2):
            a, h, uso = decide(obs, i)
            distintas[i] += a != a0
            usos[i] += uso
            if h[a] != max(h):                       # nunca baja la seguridad
                fallos += 1
            if uso:
                info = cand.info_fruta(obs, 0)
                posibles = [b for b in range(3) if h[b] == max(h) and info[b] is not None]
                if i == 2:                           # prudente: solo las que llegan antes y alcanzan la cola
                    posibles = [b for b in posibles if info[b][1] and info[b][2]]
                if info[a][0] != min(info[b][0] for b in posibles):
                    fallos += 1
    print(f"invariantes en {len(lista)} transiciones: fallos {fallos} | I2 actúa: siempre {usos[1]}, prudente {usos[2]} "
          f"| acción distinta de la base: siempre {distintas[1]}, prudente {distintas[2]} | errores {cand.ERRORES}")
    return fallos == 0 and cand.ERRORES == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=2000)
    args = p.parse_args()
    ok = casos()
    ok &= invariantes(args.n)
    print("TODO OK" if ok else "HAY FALLOS")
