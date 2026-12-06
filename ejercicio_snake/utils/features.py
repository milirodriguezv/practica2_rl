"""
Características del agente 1 (una serpiente), independientes del tamaño del tablero.

extract_features(obs, height, width) -> vector float32 de n_features(extras) valores.
Todo es RELATIVO a la serpiente (izquierda / delante / derecha), así que la misma
red sirve para un tablero 6x6, 8x12 o 15x15. La geometría (bordes periódicos, paredes,
BFS) está en tablero.py.
"""

import numpy as np

from utils.tablero import DIRS, alcanza_cola, celda_bloqueada, crear_tablero, desplazamiento, distancias, espacio_libre, mover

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
