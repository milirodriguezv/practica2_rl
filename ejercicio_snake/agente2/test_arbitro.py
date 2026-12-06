"""
Pruebas hechas a mano del árbitro y de perspectiva, en situaciones montadas sobre TwoSnakeGymEnv.

Para montar una situación se asignan los atributos de una instancia (snake_0, dir_0, fruit_pos...)
después de reset: la clase no se modifica. En cada caso se comprueba (1) qué serpientes siguen vivas
según el entorno, (2) el resultado de arbitro y (3) que la recompensa del entorno es coherente con
él cuando el entorno da una (solo en choques).

Uso:
    python3 ejercicio_snake/agente2/test_arbitro.py
"""

import os
import sys

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente2.duelo import EMPATE, arbitro, perspectiva
from entornos.double_snake import TwoSnakeGymEnv
from utils.tablero import crear_tablero

# Direcciones: 0 = arriba, 1 = derecha, 2 = abajo, 3 = izquierda. Acciones: 0 izq., 1 recto, 2 der.
RECTO = 1


def montar(cuerpo_0, dir_0, cuerpo_1, dir_1, fruta=(0, 0), paso=0, max_steps=200):
    """Tablero 8x8 con las serpientes y la fruta indicadas. scores = frutas comidas = longitud − 3."""
    env = TwoSnakeGymEnv(rows=8, cols=8, max_steps=max_steps)
    env.reset(seed=0)
    env.snake_0 = [np.array(p, dtype=np.int32) for p in cuerpo_0]
    env.snake_1 = [np.array(p, dtype=np.int32) for p in cuerpo_1]
    env.dir_0, env.dir_1 = dir_0, dir_1
    env.fruit_pos = np.array(fruta, dtype=np.int32)
    env.scores = [len(cuerpo_0) - 3, len(cuerpo_1) - 3]
    env.nsteps = paso
    return env


def caso(nombre, env, acciones, vivas, esperado):
    _, _, terminated, truncated, info = env.step(np.array(acciones))
    res = arbitro(info, terminated, truncated)
    ok = info["alive"] == vivas and res == esperado
    # Coherencia con la recompensa del entorno (solo la da si alguna choca)
    r0, r1 = info["rewards"]
    if res is not None and res[1] in ("choque", "choque simultáneo"):
        ganador = res[0]
        ok &= (r0, r1) == ((100, -100) if ganador == 0 else (-100, 100) if ganador == 1 else (-100, -100))
    print(f"{'OK  ' if ok else 'FALLO'} {nombre:<58} vivas={info['alive']} árbitro={res} "
          f"recompensas entorno={info['rewards']}")
    return ok


def test_arbitro():
    ok = True
    # 1. Choque de cabezas en la misma celda (4,3), igual longitud: mueren las dos, pierden las dos
    env = montar([(4, 2), (4, 1), (4, 0)], 1, [(4, 4), (4, 5), (4, 6)], 3)
    ok &= caso("1. misma celda, igual longitud", env, [RECTO, RECTO], [False, False], (EMPATE, "choque simultáneo"))
    # 2. Igual, pero la 0 mide 4: solo muere la 1 (el entorno decide por longitud) -> gana 0
    env = montar([(4, 2), (4, 1), (4, 0), (5, 0)], 1, [(4, 4), (4, 5), (4, 6)], 3)
    ok &= caso("2. misma celda, la 0 más larga", env, [RECTO, RECTO], [True, False], (0, "choque"))
    # 3. Intercambio de celdas: cada cabeza entra en la otra -> mueren las dos
    env = montar([(4, 2), (4, 1), (4, 0)], 1, [(4, 3), (4, 4), (4, 5)], 3)
    ok &= caso("3. intercambio de celdas, igual longitud", env, [RECTO, RECTO], [False, False], (EMPATE, "choque simultáneo"))
    # 3b. Intercambio con la 1 más larga: mueren las dos, gana la de más puntos (1)
    env = montar([(4, 2), (4, 1), (4, 0)], 1, [(4, 3), (4, 4), (4, 5), (4, 6)], 3)
    ok &= caso("3b. intercambio de celdas, la 1 más larga", env, [RECTO, RECTO], [False, False], (1, "choque simultáneo"))
    # 4. La 0 entra en la cola de la 1, que NO come: la cola se libera -> sigue la partida
    env = montar([(3, 3), (3, 2), (3, 1)], 1, [(1, 4), (2, 4), (3, 4)], 0, fruta=(7, 7))
    ok &= caso("4. entrar en la cola del rival cuando no come", env, [RECTO, RECTO], [True, True], None)
    # 5. Igual, pero la 1 come (fruta en (0,4)): su cola no se mueve -> la 0 choca, gana 1
    env = montar([(3, 3), (3, 2), (3, 1)], 1, [(1, 4), (2, 4), (3, 4)], 0, fruta=(0, 4))
    ok &= caso("5. entrar en la cola del rival cuando come", env, [RECTO, RECTO], [False, True], (1, "choque"))
    # 6. La 0 sale por el borde derecho -> gana 1
    env = montar([(4, 7), (4, 6), (4, 5)], 1, [(1, 1), (1, 2), (1, 3)], 3)
    ok &= caso("6. chocar con el borde", env, [RECTO, RECTO], [False, True], (1, "choque"))
    # 7. Tiempo agotado, la 0 mide 5 y la 1 mide 3: el entorno da 0, el árbitro da la victoria a 0
    env = montar([(4, 4), (4, 3), (4, 2), (4, 1), (4, 0)], 1, [(1, 3), (1, 4), (1, 5)], 3, paso=199)
    ok &= caso("7. tiempo agotado, la 0 más larga (entorno: 0)", env, [RECTO, RECTO], [True, True], (0, "tiempo"))
    # 7b. Tiempo agotado con igual longitud: pierden las dos
    env = montar([(4, 4), (4, 3), (4, 2)], 1, [(1, 3), (1, 4), (1, 5)], 3, paso=199)
    ok &= caso("7b. tiempo agotado, igual longitud", env, [RECTO, RECTO], [True, True], (EMPATE, "tiempo"))
    # 8. Choque en el último paso (terminated y truncated a la vez): manda el choque
    env = montar([(4, 7), (4, 6), (4, 5), (4, 4)], 1, [(1, 3), (1, 4), (1, 5)], 3, paso=199)
    ok &= caso("8. choque en el último paso, aunque fuera más larga", env, [RECTO, RECTO], [False, True], (1, "choque"))
    return ok


def test_perspectiva():
    """Con yo = 1, 'mi' serpiente es la 1 y el rival la 0; la geometría de utils/tablero funciona."""
    env = TwoSnakeGymEnv(rows=8, cols=8, max_steps=200)
    obs, _ = env.reset(seed=0)
    ok = True
    for yo in (0, 1):
        p = perspectiva(obs, yo)
        ok &= np.array_equal(p["head"], obs[f"head_{yo}"]) and np.array_equal(p["rival_head"], obs[f"head_{1 - yo}"])
        ok &= p["direction"] == obs[f"direction_{yo}"] and p["rival_length"] == obs[f"length_{1 - yo}"]
        tab = crear_tablero(p, 8, 8)
        ok &= tab["cuerpo"][0] == tuple(int(v) for v in obs[f"head_{yo}"]) and tab["dir"] == obs[f"direction_{yo}"]
        print(f"perspectiva(obs, {yo}): cabeza {tab['cuerpo'][0]}, dirección {tab['dir']}, "
              f"cabeza rival {tuple(int(v) for v in p['rival_head'])}")
    print(f"{'OK  ' if ok else 'FALLO'} perspectiva")
    return ok


if __name__ == "__main__":
    ok = test_arbitro()
    ok &= test_perspectiva()
    print("TODO OK" if ok else "HAY FALLOS")
    sys.exit(0 if ok else 1)
