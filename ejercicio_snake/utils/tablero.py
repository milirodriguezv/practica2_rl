"""
Geometría del tablero de Snake, común a una y dos serpientes.

Bordes periódicos, paredes y cuerpos se tratan en un solo lugar:
  - mover(pos, d, tab)        aplica la dirección d y, si el tablero es periódico, da la vuelta.
  - celda_bloqueada(pos, tab) fuera del tablero, pared/obstáculo (board_map) o cuerpo.
Encima de esas dos: distancias (BFS), espacio_libre (flood fill), alcanza_cola y desplazamiento.
"""

from collections import deque

import numpy as np

# Direcciones absolutas [fila, columna]: 0 = arriba, 1 = derecha, 2 = abajo, 3 = izquierda
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]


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
