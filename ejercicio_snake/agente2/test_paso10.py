"""
Pruebas a mano del paso 10 (PLAN.md, Paso 10) sobre la candidata agente2/candidata_p10/snake_agents.py.

I1 (victoria forzada = K + 1):
  1. Fuerza bruta en estados de partidas reales: un minimax SIN podas, escrito aparte, dice si cada acción
     lleva a una victoria forzada en ≤ K jugadas. Con IDEA1 = 1 el horizonte tiene que valer K + 1 si y solo
     si la hay, y si no, lo mismo que con IDEA1 = 0 (las decisiones sin victoria no cambian).
  2. Casos a mano en 8x8: (a) rival contra la pared, (b) choque de cabezas forzado siendo yo más larga,
     (c) posición inicial, sin victoria forzada (misma acción que la v9).
  3. Entorno real: en (a) y (b), la candidata juega en double_snake.py y el rival prueba TODAS sus
     respuestas en cada paso (árbol completo). En todas las ramas el rival tiene que morir en ≤ K pasos.
I1b (búsqueda aparte de la victoria, IDEA1B = 1, IDEA1 = 0): lo mismo, más
  1. _gano(e, a, K) de la candidata = fuerza bruta = (horizonte con IDEA1 = 1) == K + 1: tres programas
     distintos que tienen que coincidir.
  2. Con I1b elige una acción ganadora, con el d más pequeño; en (c), la misma acción que la v9.
  3. En el entorno real gana en ≤ d pasos (d = las jugadas que dijo la búsqueda) en todas las ramas.

Uso:
    python3 ejercicio_snake/agente2/test_paso10.py [--n 1500]
Termina con código 1 si algo falla.
"""

import argparse
import copy
import os
import sys

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente2.medir_candidata import DIR_P10, cargar_modulo
from agente2.test_busqueda import transiciones
from entornos.double_snake import TwoSnakeGymEnv

cand = cargar_modulo("candidata_p10", DIR_P10)


# Minimax de referencia, sin podas (independiente de _f, _peor_respuesta y _V)
def gano_seguro(e, a, k):
    """True si, jugando 'a' ahora, gano seguro en ≤ k jugadas haga lo que haga el rival.
    Ganar = el rival muere y yo no, o morimos los dos siendo yo más larga."""
    for b in range(3):
        sig, muero, muere_rival = cand.simular_paso(e, a, b)
        if muere_rival and (not muero or len(e["cuerpos"][0]) > len(e["cuerpos"][1])):
            continue                                     # esta respuesta del rival pierde
        if muero or muere_rival or k == 1:
            return False                                 # muero, empate, o se acaban las jugadas
        if not any(gano_seguro(sig, a2, k - 1) for a2 in range(3)):
            return False
    return True


def horizontes_con(idea, obs, yo, K):
    poner(idea, 0)
    return cand.horizontes(obs, yo, K)


def obs_a_mano(cuerpo_0, dir_0, cuerpo_1, dir_1, fruta=(-1, -1)):
    """Observación de double_snake.py (8x8, sin periodicidad) con estos cuerpos (cabeza primero)."""
    def cuerpo(c):
        arr = np.full((64, 2), -1, dtype=np.int32)
        arr[:len(c)] = c
        return arr
    return {"head_0": np.array(cuerpo_0[0]), "snake_body_0": cuerpo(cuerpo_0), "length_0": len(cuerpo_0),
            "direction_0": dir_0, "head_1": np.array(cuerpo_1[0]), "snake_body_1": cuerpo(cuerpo_1),
            "length_1": len(cuerpo_1), "direction_1": dir_1, "fruit": np.array(fruta, dtype=np.int32),
            "height": 8, "width": 8, "periodic": 0}


def env_desde(obs):
    """Entorno real colocado en la situación de 'obs'."""
    env = TwoSnakeGymEnv(rows=8, cols=8, max_steps=1000)
    env.reset(seed=0)
    for j in (0, 1):
        n = int(obs[f"length_{j}"])
        setattr(env, f"snake_{j}", [np.array(s, dtype=np.int32) for s in obs[f"snake_body_{j}"][:n]])
        setattr(env, f"dir_{j}", int(obs[f"direction_{j}"]))
    env.fruit_pos = np.array(obs["fruit"], dtype=np.int32)
    env.scores = [int(obs["length_0"]) - 3, int(obs["length_1"]) - 3]   # puntos = longitud − 3
    return env


def poner(idea1, idea1b):
    cand.IDEA1, cand.IDEA1B = idea1, idea1b


def arbol_real(env, obs, K, paso=0):
    """Juega la candidata (serpiente 0, con los interruptores puestos) contra TODAS las respuestas del rival
    (serpiente 1) en el entorno real. Devuelve (ramas, ramas en las que el rival muere y yo gano en ≤ K pasos)."""
    cand.reiniciar_memoria()
    a = cand.snake_agent_2(obs, 0)               # identidad dada: soy la 0
    ramas, ganadas = 0, 0
    for b in range(3):
        e = copy.deepcopy(env)
        sig, _, terminated, truncated, info = e.step(np.array([a, b]))
        vivo_yo, vivo_rival = info["alive"] if "alive" in info else (e.alive_0, e.alive_1)
        if not vivo_rival and (vivo_yo or e.scores[0] > e.scores[1]):
            ramas, ganadas = ramas + 1, ganadas + 1
        elif terminated or truncated or paso + 1 >= K:
            ramas += 1                                # muero, empate o el rival sigue vivo tras K pasos
        else:
            r, g = arbol_real(e, sig, K, paso + 1)
            ramas, ganadas = ramas + r, ganadas + g
    return ramas, ganadas


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1500, help="transiciones reales para la prueba 1")
    p.add_argument("--K", type=int, default=5, help="K de la prueba 1 (la fuerza bruta no tiene podas)")
    a = p.parse_args()
    ok = True

    # 1. Fuerza bruta en estados reales
    n_acc, n_vict, malos, malos_b = 0, 0, [], []
    for obs, *_ in transiciones(a.n, seed=1):
        for yo in (0, 1):
            h0 = horizontes_con(0, obs, yo, a.K)
            h1 = horizontes_con(1, obs, yo, a.K)
            e = cand.estado_desde_obs(obs, yo)
            for acc in range(3):
                vict = gano_seguro(e, acc, a.K)
                n_acc += 1
                n_vict += vict
                esperado = a.K + 1 if vict else h0[acc]
                if h1[acc] != esperado and len(malos) < 5:
                    malos.append((yo, acc, h0[acc], h1[acc], vict))
                if cand._gano(e, acc, a.K) != vict and len(malos_b) < 5:
                    malos_b.append((yo, acc, vict))
    print(f"1. Fuerza bruta (K = {a.K}): {n_acc} acciones, {n_vict} con victoria forzada; "
          f"horizontes distintos de lo esperado: {len(malos)}" + (f" {malos}" if malos else ""))
    print(f"1. I1b: _gano = fuerza bruta en {n_acc - len(malos_b)}/{n_acc} acciones" + (f" {malos_b}" if malos_b else ""))
    ok &= not malos and not malos_b

    # 2. Casos a mano (dirección 0 arriba, 1 derecha, 2 abajo, 3 izquierda; acción 0 izq., 1 recto, 2 der.)
    K = 7
    casos = {
        # (a) El rival (0) va por la fila de arriba hacia la esquina; mi cuerpo le tapa la fila 1. Si sigo a
        #     (2,0), su única salida es (0,0), y desde ahí solo puede bajar a (1,0), que es mi cuerpo.
        "a. rival contra la pared": obs_a_mano([(1, 0), (1, 1), (1, 2)], 3, [(0, 1), (0, 2), (0, 3)], 3),
        # (b) Rival en la esquina; yo más larga y debajo. Si bajo a (1,1) o él va a (0,0) y luego a (1,0),
        #     el choque de cabezas lo gano yo.
        "b. choque de cabezas, yo más larga": obs_a_mano([(2, 1), (3, 1), (4, 1), (5, 1)], 0,
                                                         [(0, 1), (0, 2), (0, 3)], 3),
    }
    env0 = TwoSnakeGymEnv(rows=8, cols=8, max_steps=200)
    obs_ini, _ = env0.reset(seed=30_000)
    casos["c. posición inicial (sin victoria)"] = obs_ini
    for nombre, obs in casos.items():
        h0, h1 = horizontes_con(0, obs, 0, K), horizontes_con(1, obs, 0, K)
        e = cand.estado_desde_obs(obs, 0)
        vict = [gano_seguro(e, acc, K) for acc in range(3)]
        acciones = []
        for idea1, idea1b in ((0, 0), (1, 0), (0, 1)):
            poner(idea1, idea1b)
            cand.reiniciar_memoria()
            acciones.append(cand.snake_agent_2(obs, 0))
        d_b = cand.D_VICTORIA
        d_min = next((d for d in range(1, K + 1) if any(gano_seguro(e, x, d) for x in range(3))), 0)
        bien = all(h1[acc] == (K + 1 if vict[acc] else h0[acc]) for acc in range(3))
        if nombre.startswith("c"):
            bien &= not any(vict) and acciones[0] == acciones[1] == acciones[2] and d_b == 0
        else:
            bien &= any(vict) and h1[acciones[1]] == K + 1     # con I1 elige una acción ganadora
            bien &= d_b == d_min and gano_seguro(e, acciones[2], d_min)   # I1b: la victoria más rápida
        print(f"2. {nombre}: horizontes v9 {h0} / I1 {h1} | victoria forzada {vict} | acción v9 {acciones[0]}, "
              f"I1 {acciones[1]}, I1b {acciones[2]} (gana en ≤ {d_b}; mínimo {d_min}) -> {'OK' if bien else 'FALLO'}")
        ok &= bien

    # 3. Entorno real: árbol completo de respuestas del rival
    for nombre in ("a. rival contra la pared", "b. choque de cabezas, yo más larga"):
        obs = casos[nombre]
        for etiqueta, idea1, idea1b in (("I1", 1, 0), ("I1b", 0, 1)):
            poner(idea1, idea1b)
            cand.reiniciar_memoria()
            cand.snake_agent_2(obs, 0)
            limite = cand.D_VICTORIA if idea1b else K          # I1b promete ganar en ≤ d pasos
            ramas, ganadas = arbol_real(env_desde(obs), obs, limite)
            print(f"3. {nombre}, {etiqueta}, entorno real: gano en ≤ {limite} pasos en {ganadas}/{ramas} ramas -> "
                  f"{'OK' if ganadas == ramas else 'FALLO'}")
            ok &= ganadas == ramas

    poner(0, 0)
    print("TODO OK" if ok else "HAY FALLOS")
    sys.exit(0 if ok else 1)
