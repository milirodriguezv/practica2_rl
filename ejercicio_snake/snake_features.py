"""
Representación del estado de Snake independiente del tamaño del tablero.

extract_features(obs, height, width) -> vector float32 de N_FEATURES valores.
Todo es RELATIVO a la serpiente (izquierda / delante / derecha), así que la misma
red sirve para un tablero 6x6, 8x12 o 15x15.

Bordes periódicos y obstáculos se tratan en un solo lugar:
  - mover(pos, d, tab)        aplica la dirección d y, si el tablero es periódico, da la vuelta.
  - celda_bloqueada(pos, tab) fuera del tablero, pared/obstáculo (board_map) o cuerpo.
"""

from collections import deque

import numpy as np

# Direcciones absolutas [fila, columna]: 0 = arriba, 1 = derecha, 2 = abajo, 3 = izquierda
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
N_FEATURES = 11                  # características base

# Bloques opcionales (fase 4), 3 valores cada uno (izquierda, recto, derecha).
# Siempre se añaden en este orden, se pidan como se pidan.
EXTRAS = ("bfs", "cola")


def ordenar_extras(extras):
    """Valida los extras y los devuelve en el orden canónico de EXTRAS."""
    extras = tuple(extras or ())
    for e in extras:
        if e not in EXTRAS:
            raise ValueError(f"característica desconocida: {e} (válidas: {EXTRAS})")
    return tuple(e for e in EXTRAS if e in extras)


def n_features(extras=()):
    """Longitud del vector de características."""
    return N_FEATURES + 3 * len(ordenar_extras(extras))



# Tablero: lo que hace falta saber para decidir si una celda está libre
def crear_tablero(obs, height, width):
    """Resume la observación en un diccionario. Si el entorno no trae periodic o
    board_map (p. ej., una variante futura), se supone tablero normal sin obstáculos."""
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
        return True                          # solo puede pasar si no es periódico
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


def espacio_libre(inicio, tab, ocupadas):
    """Flood fill: número de celdas libres alcanzables desde inicio."""
    return len(distancias(inicio, tab, ocupadas))


def alcanza_cola(nueva, tab):
    """True si, tras mover la cabeza a 'nueva', la serpiente puede llegar a su cola.

    Cuerpo después del paso: [nueva] + cuerpo[:-1] (la cola vieja se libera) y la cola
    nueva es cuerpo[-2]. Si come, la cola no se mueve: el cuerpo es [nueva] + cuerpo y la
    cola sigue en cuerpo[-1]. La cola es el objetivo, así que no cuenta como obstáculo."""
    cuerpo = tab["cuerpo"]
    if len(cuerpo) == 1:
        return True                          # solo cabeza: no hay cola que perseguir
    if nueva == tab["fruta"]:
        resto, cola = cuerpo[:-1], cuerpo[-1]
    else:
        resto, cola = cuerpo[:-2], cuerpo[-2]
    return cola in distancias(nueva, tab, set(resto))


def desplazamiento(desde, hasta, tab):
    """(dfila, dcol) de desde a hasta. En periódico, el camino más corto (puede dar la vuelta)."""
    dr, dc = hasta[0] - desde[0], hasta[1] - desde[1]
    if tab["periodic"]:
        h, w = tab["h"], tab["w"]
        dr = (dr + h // 2) % h - h // 2
        dc = (dc + w // 2) % w - w // 2
    return dr, dc



# Características
def extract_features(obs, height, width, extras=()):
    """Vector de características, todas en [0, 1] o {0, 1}:

    [0:3]  peligro inmediato al girar a la izquierda / seguir recto / girar a la derecha
    [3:7]  fruta delante / detrás / a la izquierda / a la derecha (respecto a la dirección)
    [7:10] espacio libre alcanzable tras cada acción / celdas libres del tablero
    [10]   longitud de la serpiente / celdas libres del tablero
    Bloques opcionales (en este orden, 3 valores por acción):
    "bfs"  1 si la acción va por un camino más corto real a la fruta
    "cola" 1 si tras la acción la cabeza aún puede llegar a su cola (no está encerrada)
    """
    extras = ordenar_extras(extras)
    tab = crear_tablero(obs, height, width)
    cabeza, d = tab["cuerpo"][0], tab["dir"]
    n_libres = tab["h"] * tab["w"]
    if tab["board_map"] is not None:
        n_libres -= int(tab["board_map"].sum())

    f = np.zeros(n_features(extras), dtype=np.float32)

    # Acción a (0, 1, 2) -> nueva dirección (d + a - 1) % 4, igual que en SnakeEnv.step
    for a in range(3):
        nueva = mover(cabeza, (d + a - 1) % 4, tab)
        f[a] = celda_bloqueada(nueva, tab)
        if f[a]:
            continue                         # choca: espacio libre = 0
        # Tras moverse, la cabeza ocupa 'nueva' (punto de partida del flood fill) y la cola
        # se libera (aproximación: ignoramos que, si come, la cola no se mueve).
        ocupadas_despues = tab["ocupadas"] | {cabeza}
        f[7 + a] = espacio_libre(nueva, tab, ocupadas_despues) / n_libres

    # Fruta en coordenadas de la serpiente: "delante" es la dirección d, "derecha" es d + 1
    if tab["fruta"][0] >= 0:                 # (-1, -1) si ya no hay fruta
        dr, dc = desplazamiento(cabeza, tab["fruta"], tab)
        fr, fc = DIRS[d]
        rr, rc = DIRS[(d + 1) % 4]
        delante = dr * fr + dc * fc          # producto escalar con el vector "delante"
        derecha = dr * rr + dc * rc          # producto escalar con el vector "derecha"
        f[3], f[4] = delante > 0, delante < 0
        f[5], f[6] = derecha < 0, derecha > 0

    f[10] = len(tab["cuerpo"]) / n_libres

    i = N_FEATURES                           # dónde empieza el siguiente bloque opcional
    nuevas = [mover(cabeza, (d + a - 1) % 4, tab) for a in range(3)]
    if "bfs" in extras:
        # Un solo BFS desde la fruta, con el cuerpo actual (sin la cola) y la cabeza como
        # obstáculos. dist[celda] = pasos que faltan hasta la fruta desde esa celda.
        if tab["fruta"][0] >= 0:
            dist = distancias(tab["fruta"], tab, tab["ocupadas"] | {cabeza})
            d_acc = [dist.get(n) if not f[a] else None for a, n in enumerate(nuevas)]
            validas = [x for x in d_acc if x is not None]
            if validas:                      # si la fruta no es alcanzable, el bloque queda a 0
                mejor = min(validas)
                for a in range(3):
                    f[i + a] = d_acc[a] == mejor
        i += 3
    if "cola" in extras:
        for a in range(3):
            f[i + a] = (not f[a]) and alcanza_cola(nuevas[a], tab)
        i += 3
    return f


# Filtro de seguridad (fase 7, D8): se pone encima de cualquier red, sin reentrenar
def filtro_seguridad(q, f):
    """Elige la acción con mayor Q, pero solo entre las seguras.

    q: Q(s, ·), 3 valores.  f: características con extras=("bfs", "cola") (17 valores).
    1. Seguras = las que dejan la cola alcanzable (f[14:17]): con ellas no se encierra.
    2. Si no hay ninguna: las que no chocan (f[0:3] == 0), y de ellas la de MÁS espacio
       (f[7:10]): ya está encerrada y lo mejor es durar lo máximo posible.
    3. Si todas chocan: la de mayor Q (da igual, va a perder)."""
    q = np.asarray(q, dtype=np.float64)
    seguras = [a for a in range(3) if f[14 + a] == 1]
    if seguras:
        return int(max(seguras, key=lambda a: q[a]))
    no_chocan = [a for a in range(3) if f[a] == 0]
    if no_chocan:
        return int(max(no_chocan, key=lambda a: (f[7 + a], q[a])))   # desempate por Q
    return int(np.argmax(q))
