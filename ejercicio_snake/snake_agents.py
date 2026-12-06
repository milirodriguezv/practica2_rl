"""
ENTREGA de Snake: snake_agent_1(obs, height, width) y snake_agent_2(obs, height, width).

Devuelven un entero: 0 = girar a la izquierda, 1 = seguir recto, 2 = girar a la derecha.

Solo necesita NumPy y el archivo de pesos snake_agents_pesos.npz, que tiene que estar en la
MISMA carpeta que este archivo (lo escribe utils/exportar_agente.py). Contiene
  1. la extracción de características (copia de utils/tablero.py y utils/features.py),
  2. la red Q (MLP entrenada con DQN) programada en NumPy, sin PyTorch,
  3. los agentes de la entrega.
"""

import os
from collections import deque

import numpy as np

# Se busca junto a este .py (no en la carpeta desde la que se ejecuta Python)
ARCHIVO_PESOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snake_agents_pesos.npz")

# 1. Características (copia de utils/tablero.py y utils/features.py con extras=("bfs", "cola"):
#    si se cambia allí, hay que cambiarla aquí; utils/test_coherencia.py comprueba que coinciden)

# Direcciones absolutas [fila, columna]: 0 = arriba, 1 = derecha, 2 = abajo, 3 = izquierda
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
N_FEATURES = 17


def crear_tablero(obs, height, width):
    """Resume la observación en un diccionario."""
    length = int(obs["length"])
    cuerpo = [tuple(int(v) for v in seg) for seg in obs["snake_body"][:length]]
    board_map = obs.get("board_map")
    return {
        "h": int(height),
        "w": int(width),
        "periodic": bool(obs.get("periodic", 0)),
        "board_map": None if board_map is None else np.asarray(board_map),
        "cuerpo": cuerpo,                  # cuerpo[0] = cabeza, cuerpo[-1] = cola
        "ocupadas": set(cuerpo[:-1]),      # la cola NO bloquea: se mueve en este mismo paso
        "fruta": tuple(int(v) for v in obs["fruit"]),
        "dir": int(obs["direction"]),
    }


def mover(pos, d, tab):
    """Celda a la que se llega desde pos yendo en la dirección absoluta d."""
    r, c = pos[0] + DIRS[d][0], pos[1] + DIRS[d][1]
    if tab["periodic"]:
        r, c = r % tab["h"], c % tab["w"]
    return (r, c)


def celda_bloqueada(pos, tab, ocupadas=None):
    """True si entrar en pos mata a la serpiente: fuera del tablero, pared u ocupada."""
    r, c = pos
    if not (0 <= r < tab["h"] and 0 <= c < tab["w"]):
        return True
    if tab["board_map"] is not None and tab["board_map"][r, c] == 1:
        return True
    ocupadas = tab["ocupadas"] if ocupadas is None else ocupadas
    return pos in ocupadas


def distancias(inicio, tab, ocupadas):
    """BFS desde inicio: {celda libre alcanzable: número de pasos}. Rodea paredes y cuerpo."""
    if celda_bloqueada(inicio, tab, ocupadas):
        return {}
    dist = {inicio: 0}
    cola = deque([inicio])
    while cola:
        pos = cola.popleft()
        for d in range(4):
            sig = mover(pos, d, tab)
            if sig not in dist and not celda_bloqueada(sig, tab, ocupadas):
                dist[sig] = dist[pos] + 1
                cola.append(sig)
    return dist


def alcanza_cola(nueva, tab):
    """True si, tras mover la cabeza a 'nueva', la serpiente puede llegar a su cola
    (si come, la cola no se mueve)."""
    cuerpo = tab["cuerpo"]
    if len(cuerpo) == 1:
        return True
    if nueva == tab["fruta"]:
        resto, cola = cuerpo[:-1], cuerpo[-1]
    else:
        resto, cola = cuerpo[:-2], cuerpo[-2]
    return cola in distancias(nueva, tab, set(resto))


def desplazamiento(desde, hasta, tab):
    """(dfila, dcol) de desde a hasta. En periódico, el camino más corto."""
    dr, dc = hasta[0] - desde[0], hasta[1] - desde[1]
    if tab["periodic"]:
        h, w = tab["h"], tab["w"]
        dr = (dr + h // 2) % h - h // 2
        dc = (dc + w // 2) % w - w // 2
    return dr, dc


def extract_features(obs, height, width):
    """Vector de 17 características: peligro (3), fruta en línea recta (4), espacio libre (3),
    longitud (1), camino más corto a la fruta (3) y cola alcanzable (3)."""
    tab = crear_tablero(obs, height, width)
    cabeza, d = tab["cuerpo"][0], tab["dir"]
    n_libres = tab["h"] * tab["w"]
    if tab["board_map"] is not None:
        n_libres -= int(tab["board_map"].sum())

    f = np.zeros(N_FEATURES, dtype=np.float32)
    nuevas = [mover(cabeza, (d + a - 1) % 4, tab) for a in range(3)]
    for a in range(3):
        f[a] = celda_bloqueada(nuevas[a], tab)
        if f[a]:
            continue
        ocupadas_despues = tab["ocupadas"] | {cabeza}
        f[7 + a] = len(distancias(nuevas[a], tab, ocupadas_despues)) / n_libres

    if tab["fruta"][0] >= 0:
        dr, dc = desplazamiento(cabeza, tab["fruta"], tab)
        fr, fc = DIRS[d]
        rr, rc = DIRS[(d + 1) % 4]
        delante = dr * fr + dc * fc
        derecha = dr * rr + dc * rc
        f[3], f[4] = delante > 0, delante < 0
        f[5], f[6] = derecha < 0, derecha > 0

    f[10] = len(tab["cuerpo"]) / n_libres

    # Camino más corto real a la fruta (un BFS desde la fruta)
    if tab["fruta"][0] >= 0:
        dist = distancias(tab["fruta"], tab, tab["ocupadas"] | {cabeza})
        d_acc = [dist.get(n) if not f[a] else None for a, n in enumerate(nuevas)]
        validas = [x for x in d_acc if x is not None]
        if validas:
            mejor = min(validas)
            for a in range(3):
                f[11 + a] = d_acc[a] == mejor

    # Cola alcanzable tras cada acción (si se alcanza, no está encerrada)
    for a in range(3):
        f[14 + a] = (not f[a]) and alcanza_cola(nuevas[a], tab)
    return f


# 2. Red Q en NumPy (equivale a QNetwork de dqn.py: Linear -> ReLU -> Linear -> ReLU -> Linear)

def cargar_redes(agente):
    """Redes del agente (1 o 2) guardadas en snake_agents_pesos.npz.

    Claves del archivo: a{agente}_r{red}_W{capa} y a{agente}_r{red}_b{capa}, con W de forma
    (salidas, entradas) como en PyTorch. Devuelve [red_0, red_1, ...], cada red = [(W, b), ...].
    Si hay varias redes, el agente promedia sus Q (ensamble)."""
    with np.load(ARCHIVO_PESOS) as datos:
        redes, r = [], 0
        while f"a{agente}_r{r}_W0" in datos:
            capas, c = [], 0
            while f"a{agente}_r{r}_W{c}" in datos:
                capas.append((datos[f"a{agente}_r{r}_W{c}"], datos[f"a{agente}_r{r}_b{c}"]))
                c += 1
            redes.append(capas)
            r += 1
    if not redes:
        raise ValueError(f"no hay pesos del agente {agente} en {ARCHIVO_PESOS}")
    return redes


def valores_q(capas, x):
    """Pasada hacia delante: ReLU en todas las capas menos la última. Devuelve Q(s, ·) (3 valores)."""
    for W, b in capas[:-1]:
        x = np.maximum(0.0, x @ W.T + b)
    W, b = capas[-1]
    return x @ W.T + b


# 3. Agentes de la entrega

def snake_agent_1(obs, height, width):
    """Agente para una serpiente: acción con mayor Q (greedy, determinista).
    Con varias redes, Q es la media de todas."""
    f = extract_features(obs, height, width)
    q = np.mean([valores_q(red, f) for red in REDES_1], axis=0)
    return int(np.argmax(q))


def snake_agent_2(obs, height, width):
    """Agente para dos serpientes. PROVISIONAL: el mismo que el agente 1 hasta tener la
    variante del entorno con dos serpientes (PLAN.md, apartado 6)."""
    return snake_agent_1(obs, height, width)


REDES_1 = cargar_redes(1)
