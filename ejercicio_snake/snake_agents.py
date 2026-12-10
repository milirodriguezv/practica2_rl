"""
Agentes de Snake: snake_agent_1(obs) y snake_agent_2(obs, id).

Los dos devuelven un entero: 0 = girar a la izquierda, 1 = seguir recto, 2 = girar a la derecha.
Solo necesitan NumPy y el archivo de pesos snake_agents_pesos.npz, que tiene que estar en la MISMA
carpeta que este archivo.

Agente 1 (una serpiente). Un ensamble de 3 redes Q (MLP entrenadas con Double DQN) recibe 17
características del estado, relativas a la cabeza de la serpiente, así que sirven para cualquier tamaño
de tablero, con bordes periódicos y con obstáculos. Se juega la acción con mayor Q media.

Agente 2 (duelo). En cada paso:
  1. la red (ensamble de 12 redes Double DQN, 31 características) da la Q de las 3 acciones;
  2. una búsqueda minimax mira hasta 7 jugadas por delante y descarta las acciones peligrosas
     (las que aseguran sobrevivir menos jugadas que las demás, haga lo que haga el rival);
  3. si alguna de las que quedan gana seguro, se juega esa;
  4. si no: anti-bucle (si la situación ya se vio en la partida, se prefiere otra acción igual de
     segura) y, entre las que quedan, la de mayor Q;
  5. con el tiempo que sobra, se comprueba la acción elegida con 9 jugadas; si cae en una trampa,
     se juega la siguiente por Q que sí aguante.
  La búsqueda tiene un presupuesto de tiempo por llamada (PRESUPUESTO_S); si se agota, se decide con lo
  que se haya completado. La red se entrenó sin la búsqueda: la búsqueda solo se usa al jugar.

Firmas: las oficiales son snake_agent_1(obs) y snake_agent_2(obs, id), con id = 0 o 1 (la serpiente que
controla el agente); el tamaño del tablero se lee de obs. Por robustez se aceptan también las firmas
(obs, height, width); sin id, el agente 2 deduce qué serpiente es la suya.

Contenido:
  1. características del agente 1
  2. red Q en NumPy y carga de los pesos
  3. duelo: perspectiva de una serpiente y características del agente 2
  4. búsqueda: horizonte de supervivencia, victoria forzada y comprobación a más jugadas
  5. memoria de la partida: identidad y situaciones ya vistas
  6. protección: acción de emergencia si algo falla
  7. agentes
"""

import os
import time
from collections import deque

import numpy as np

# El archivo de pesos se busca junto a este .py, no en la carpeta desde la que se ejecuta Python
ARCHIVO_PESOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snake_agents_pesos.npz")

# Direcciones absolutas [fila, columna]: 0 = arriba, 1 = derecha, 2 = abajo, 3 = izquierda.
# Una acción relativa a (0, 1, 2) cambia la dirección d a (d + a − 1) % 4.
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]


# 1. Características del agente 1
#    Bordes periódicos y obstáculos se tratan en un único sitio: celda_bloqueada (y mover, para la vuelta).

N_FEATURES = 17


def crear_tablero(obs, height, width):
    """Resume la observación de una serpiente en un diccionario."""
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
    """True si, tras mover la cabeza a 'nueva', la serpiente puede llegar a su cola.
    Si puede, nunca está encerrada: siempre puede seguir a su cola, que va dejando sitio libre.
    (Si come, la cola no se mueve en este paso.)"""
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
    """17 características, todas relativas a la dirección actual (izquierda, recto, derecha):
      [0:3]   peligro: la acción choca
      [3:7]   fruta delante / detrás / a la izquierda / a la derecha (en línea recta)
      [7:10]  espacio libre alcanzable tras la acción (flood fill) / celdas libres del tablero
      [10]    longitud / celdas libres
      [11:14] la acción acorta el camino REAL más corto hasta la fruta (BFS que rodea paredes y cuerpo)
      [14:17] tras la acción sigo alcanzando mi cola (no me encierro)"""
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

    # Camino más corto real a la fruta: un único BFS que sale de la fruta
    if tab["fruta"][0] >= 0:
        dist = distancias(tab["fruta"], tab, tab["ocupadas"] | {cabeza})
        d_acc = [dist.get(n) if not f[a] else None for a, n in enumerate(nuevas)]
        validas = [x for x in d_acc if x is not None]
        if validas:
            mejor = min(validas)
            for a in range(3):
                f[11 + a] = d_acc[a] == mejor

    for a in range(3):
        f[14 + a] = (not f[a]) and alcanza_cola(nuevas[a], tab)
    return f


# 2. Red Q en NumPy (la misma red que en el entrenamiento con PyTorch: Linear -> ReLU -> Linear -> ReLU
#    -> Linear) y carga de los pesos

def cargar_redes(agente):
    """Redes del agente (1 o 2) guardadas en snake_agents_pesos.npz.

    Claves del archivo: a{agente}_r{red}_W{capa} y a{agente}_r{red}_b{capa}, con W de forma
    (salidas, entradas) como en PyTorch. Devuelve [red_0, red_1, ...], cada red = [(W, b), ...].
    El agente promedia las Q de todas sus redes (ensamble)."""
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


REDES_1 = cargar_redes(1)   # agente 1: 3 redes
REDES_2 = cargar_redes(2)   # agente 2: 12 redes


# 3. Duelo: perspectiva de una serpiente y características del agente 2
#    La observación del duelo trae las claves de las dos serpientes con sufijo (head_0, head_1, ...).
#    perspectiva() las traduce a "mi serpiente" y "el rival", y así se reutilizan las funciones del agente 1.

def perspectiva(obs, yo):
    """Observación de dos serpientes -> claves de una serpiente vistas desde 'yo', más las del rival."""
    rival = 1 - yo
    return {
        "head": obs[f"head_{yo}"],
        "snake_body": obs[f"snake_body_{yo}"],
        "length": obs[f"length_{yo}"],
        "direction": obs[f"direction_{yo}"],
        "rival_head": obs[f"head_{rival}"],
        "rival_body": obs[f"snake_body_{rival}"],
        "rival_length": obs[f"length_{rival}"],
        "rival_direction": obs[f"direction_{rival}"],
        "fruit": obs["fruit"],
        "height": obs["height"],
        "width": obs["width"],
        "periodic": obs["periodic"],
    }


def cuerpo_rival(p):
    """Celdas del rival (cabeza primero), sin el relleno de −1."""
    n = int(p["rival_length"])
    return [tuple(int(v) for v in seg) for seg in p["rival_body"][:n]]


def con_rival(obs, yo):
    """perspectiva + board_map con el cuerpo del rival como pared. Su cola se deja libre (se mueve en este
    paso), salvo que su cabeza esté al lado de la fruta (podría comer y entonces la cola no se mueve)."""
    p = perspectiva(obs, yo)
    h, w = int(obs["height"]), int(obs["width"])
    mapa = np.zeros((h, w), dtype=np.int32)
    rival = cuerpo_rival(p)
    if rival:
        tab = crear_tablero(p, h, w)
        fruta = tab["fruta"]
        puede_comer = fruta[0] >= 0 and any(mover(rival[0], d, tab) == fruta for d in range(4))
        for r, c in (rival if puede_comer else rival[:-1]):
            mapa[r, c] = 1
    p["board_map"] = mapa
    return p


def celdas_riesgo(p, tab):
    """Celdas a las que puede llegar la cabeza del rival en el próximo paso, si mide igual o más que yo
    (en ese choque de cabezas pierdo). Si soy más larga: ninguna."""
    rival = cuerpo_rival(p)
    if not rival or len(rival) < len(tab["cuerpo"]):
        return set()
    d_rival = int(p["rival_direction"])
    riesgo = set()
    for a in range(3):
        celda = mover(rival[0], (d_rival + a - 1) % 4, tab)
        if not celda_bloqueada(celda, tab):
            riesgo.add(celda)
    return riesgo


def analizar_acciones(obs, yo):
    """Para cada acción, None si choca o, si no: riesgo de choque de cabeza que pierdo, espacio libre,
    territorio (celdas a las que llego antes que el rival) y si llego antes que él a la fruta."""
    h, w = int(obs["height"]), int(obs["width"])
    p = con_rival(obs, yo)
    tab = crear_tablero(p, h, w)
    cabeza, d = tab["cuerpo"][0], tab["dir"]
    largo = len(tab["cuerpo"])
    fruta = tab["fruta"]
    riesgo = celdas_riesgo(p, tab)

    rival = cuerpo_rival(p)
    dist_rival = {}
    if rival:
        mapa_r = tab["board_map"].copy()
        mapa_r[rival[0]] = 0                   # su cabeza es el origen del BFS, no una pared
        tab_r = {**tab, "board_map": mapa_r}
        dist_rival = distancias(rival[0], tab_r, tab["ocupadas"] | {cabeza})
    lejos = h * w + 1

    acciones = []
    for a in range(3):
        nueva = mover(cabeza, (d + a - 1) % 4, tab)
        if celda_bloqueada(nueva, tab):
            acciones.append(None)
            continue
        dist_yo = distancias(nueva, tab, tab["ocupadas"] | {cabeza})
        d_fruta = 1 + dist_yo[fruta] if fruta[0] >= 0 and fruta in dist_yo else lejos
        d_fruta_rival = dist_rival.get(fruta, lejos)
        acciones.append({
            "riesgo": nueva in riesgo,
            "espacio": len(dist_yo),
            "territorio": sum(1 for c, k in dist_yo.items() if 1 + k < dist_rival.get(c, lejos)),
            "llego_antes": d_fruta < d_fruta_rival or (d_fruta == d_fruta_rival < lejos and largo > len(rival)),
        })
    return acciones, p, tab, rival


def features_duelo(obs, yo):
    """31 características del agente 2, vistas desde la serpiente 'yo':
      [0:17]  las 17 del agente 1, con el cuerpo del rival como pared
      [17:20] riesgo de choque de cabeza que pierdo, por acción
      [20:23] llego antes que el rival a la fruta, por acción
      [23:26] territorio por acción / celdas del tablero
      [26]    diferencia de longitud (yo − rival) / 10, recortada a [−1, 1]
      [27:31] cabeza del rival delante / detrás / a la izquierda / a la derecha"""
    h, w = int(obs["height"]), int(obs["width"])
    acciones, p, tab, rival = analizar_acciones(obs, yo)
    cabeza, d = tab["cuerpo"][0], tab["dir"]

    f = np.zeros(31, dtype=np.float32)
    f[0:17] = extract_features(p, h, w)
    for a, x in enumerate(acciones):
        if x is None:
            continue
        f[17 + a] = x["riesgo"]
        f[20 + a] = x["llego_antes"]
        f[23 + a] = x["territorio"] / (h * w)
    f[26] = np.clip((len(tab["cuerpo"]) - len(rival)) / 10, -1, 1)
    if rival:
        dr, dc = desplazamiento(cabeza, rival[0], tab)
        fr, fc = DIRS[d]
        rr, rc = DIRS[(d + 1) % 4]
        delante = dr * fr + dc * fc
        derecha = dr * rr + dc * rc
        f[27], f[28] = delante > 0, delante < 0
        f[29], f[30] = derecha < 0, derecha > 0
    return f


def q_duelo(obs, yo):
    """Q(s, ·) del agente 2 vista desde la serpiente 'yo': media de las 12 redes."""
    f = features_duelo(obs, yo)
    return np.mean([valores_q(red, f) for red in REDES_2], axis=0)


# 4. Búsqueda
#    Horizonte de una acción a = cuántas jugadas (hasta K) aseguro sobrevivir empezando por a, haga lo que
#    haga el rival. Una jugada = yo muevo y el rival mueve, a la vez. Es un minimax: yo elijo lo MEJOR para
#    mí y supongo que el rival elige lo PEOR para mí.
#      f(e, a, b, k) = 0 si muero (o morimos los dos sin ser yo más larga); k si muere solo el rival (o los
#                      dos siendo yo más larga); si no, 1 + V(estado siguiente, k − 1)
#      V(e, k)       = máx. sobre mis acciones a de [mín. sobre las del rival b de f(e, a, b, k)];  V(·, 0) = 0
#    Poda: el mínimo para en cuanto una respuesta me mata; el máximo, en cuanto una acción llega a k.
#    La fruta que aparece después de comer no se conoce: en la simulación, la fruta desaparece.
#    Presupuesto de tiempo: la búsqueda se hace por profundización iterativa, K = 1, 3, 5, 7, mientras quede
#    tiempo. Si el reloj pasa del límite en mitad de un K, ese K se abandona y se usan los horizontes del
#    último K completo. Lo normal es que K = 7 termine (≈ 6 ms de media).

K_BUSQUEDA = 7          # jugadas que mira la búsqueda (K máximo)
PASOS_K = (1, 3, 5)     # K anteriores de la profundización iterativa (K = 1 no mira el reloj: siempre termina)
PRESUPUESTO_S = 0.05    # tiempo máximo de búsqueda por llamada a snake_agent_2, en segundos
JUGADAS_EXTRA = 2       # la acción elegida se comprueba con K_BUSQUEDA + JUGADAS_EXTRA jugadas (0 = no)
MARGEN_EXTRA_S = 0.015  # esa comprobación solo empieza si quedan al menos estos segundos del presupuesto
SIN_FRUTA = (-1, -1)
_limite = None          # instante (time.perf_counter) en que hay que parar; None = sin límite

# Contadores para nuestras pruebas (no cambian la decisión)
CORTES = 0              # búsquedas en las que se acabó el tiempo antes de completar K_BUSQUEDA
USOS_EXTRA = 0          # decisiones en las que la comprobación a más jugadas cambió la acción
CORTES_EXTRA = 0        # comprobaciones a más jugadas cortadas por el tiempo


class _SinTiempo(Exception):
    """Se ha acabado el presupuesto de tiempo en mitad de una búsqueda."""


def estado_desde_obs(obs, yo):
    """Estado del duelo para la búsqueda: cuerpos (cabeza primero) y direcciones; índice 0 = yo, 1 = rival."""
    rival = 1 - yo

    def cuerpo(j):
        n = int(obs[f"length_{j}"])
        return [tuple(int(v) for v in seg) for seg in obs[f"snake_body_{j}"][:n]]

    return {
        "cuerpos": (cuerpo(yo), cuerpo(rival)),
        "dirs": (int(obs[f"direction_{yo}"]), int(obs[f"direction_{rival}"])),
        "fruta": tuple(int(v) for v in obs["fruit"]),
        "h": int(obs["height"]),
        "w": int(obs["width"]),
        "periodic": bool(int(obs["periodic"])),
    }


def simular_paso(e, a_mia, a_rival):
    """Un paso del duelo con las reglas de double_snake.py: (estado siguiente o None, muero, muere_rival).
      1. Las dos cabezas avanzan a la vez en su nueva dirección (dir + acción − 1) % 4.
      2. Cada serpiente come si su cabeza llega a la fruta.
      3. Bloquean los dos cuerpos enteros (cabeza incluida), salvo la cola de cada serpiente que NO come.
      4. Muere quien sale del tablero o entra en un cuerpo que bloquea (intercambio de celdas: las dos).
      5. Misma celda de destino: sobrevive la más larga; si miden igual, mueren las dos."""
    h, w = e["h"], e["w"]
    nuevas, dentro, dirs = [], [], []
    for j, a in ((0, a_mia), (1, a_rival)):
        d = (e["dirs"][j] + a - 1) % 4
        r, c = e["cuerpos"][j][0]
        r, c = r + DIRS[d][0], c + DIRS[d][1]
        if e["periodic"]:
            r, c = r % h, c % w
        nuevas.append((r, c))
        dentro.append(0 <= r < h and 0 <= c < w)
        dirs.append(d)

    come = [dentro[j] and nuevas[j] == e["fruta"] for j in (0, 1)]
    bloquea = set()
    for j, cuerpo in enumerate(e["cuerpos"]):
        bloquea.update(cuerpo if come[j] else cuerpo[:-1])
    muere = [not dentro[j] or nuevas[j] in bloquea for j in (0, 1)]

    if dentro[0] and dentro[1] and nuevas[0] == nuevas[1]:
        largo_0, largo_1 = len(e["cuerpos"][0]), len(e["cuerpos"][1])
        if largo_0 > largo_1:
            muere[1] = True
        elif largo_1 > largo_0:
            muere[0] = True
        else:
            muere[0] = muere[1] = True

    if muere[0] or muere[1]:
        return None, muere[0], muere[1]
    cuerpos = tuple([nuevas[j]] + (cuerpo if come[j] else cuerpo[:-1]) for j, cuerpo in enumerate(e["cuerpos"]))
    fruta = SIN_FRUTA if (come[0] or come[1]) else e["fruta"]
    return {**e, "cuerpos": cuerpos, "dirs": tuple(dirs), "fruta": fruta}, False, False


def _f(e, a, b, k):
    """Valor de jugar 'a' si el rival responde 'b', con k jugadas por delante (ver la fórmula de arriba)."""
    sig, muero, muere_rival = simular_paso(e, a, b)
    if muero and muere_rival:                          # morimos los dos: gana la más larga
        return k if len(e["cuerpos"][0]) > len(e["cuerpos"][1]) else 0
    if muero:
        return 0
    if muere_rival:
        return k
    return 1 + _V(sig, k - 1)


def _peor_respuesta(e, a, k):
    """mín. sobre las 3 respuestas del rival de f(e, a, b, k)."""
    peor = k
    for b in range(3):
        peor = min(peor, _f(e, a, b, k))
        if peor == 0:
            break
    return peor


def _V(e, k):
    """máx. sobre mis 3 acciones de la peor respuesta del rival."""
    if k == 0:
        return 0
    if _limite is not None and time.perf_counter() > _limite:
        raise _SinTiempo
    mejor = 0
    for a in range(3):
        mejor = max(mejor, _peor_respuesta(e, a, k))
        if mejor == k:
            break
    return mejor


def horizontes(obs, yo, K=K_BUSQUEDA):
    """[horizonte(izquierda), horizonte(recto), horizonte(derecha)], cada uno entre 0 y K."""
    e = estado_desde_obs(obs, yo)
    return [_peor_respuesta(e, a, K) for a in range(3)]


def horizontes_con_tiempo(obs, candidatos, inicio):
    """horizontes(obs, yo, K) para cada serpiente candidata, con el K más alto (de PASOS_K + K_BUSQUEDA) que
    se complete PARA TODAS antes de inicio + PRESUPUESTO_S. Todas las acciones y candidatas usan el mismo K,
    para que los horizontes sean comparables."""
    global _limite, CORTES
    mejor = None
    for K in [k for k in PASOS_K if k < K_BUSQUEDA] + [K_BUSQUEDA]:
        _limite = None if K == 1 else inicio + PRESUPUESTO_S
        try:
            mejor = [horizontes(obs, yo, K) for yo in candidatos]
        except _SinTiempo:
            CORTES += 1
            break
        finally:
            _limite = None
    return mejor


def filtro_g3(q, horizontes_por_candidato, ya_probadas=()):
    """Filtro de seguridad + anti-bucle + red. Se quedan las acciones de horizonte MÁXIMO y, entre ellas, la
    de mayor Q. Si todas tienen el mismo horizonte (lo normal), decide la red.
      - 'horizontes_por_candidato': horizontes(obs, yo) para cada serpiente que puedo ser; con duda de
        identidad, el horizonte de cada acción es el PEOR de los dos puntos de vista.
      - 'ya_probadas' (anti-bucle): acciones ya tomadas en esta misma situación de la partida. Entre las de
        horizonte máximo se prefieren las demás: contra un rival determinista, repetir lo mismo repetiría el
        ciclo hasta el final (y empatar es perder). Si todas se probaron ya, decide Q.
    Nunca elige una acción de horizonte menor."""
    horizonte = [min(h[a] for h in horizontes_por_candidato) for a in range(3)]
    candidatas = [a for a in range(3) if horizonte[a] == max(horizonte)]
    nuevas = [a for a in candidatas if a not in ya_probadas]
    return int(max(nuevas or candidatas, key=lambda a: q[a]))


#    Victoria forzada. Con el tiempo que sobra tras la búsqueda (hasta el 80 % del presupuesto), se busca
#    entre las acciones de horizonte máximo una que GANE seguro en d jugadas (d = 1, 2, ..., K_BUSQUEDA)
#    haga lo que haga el rival. Si la hay, se juega la más rápida. Hace falta porque el horizonte no
#    distingue "gano" de "sobrevivo": una victoria y una vuelta segura valen lo mismo.

def _gano(e, a, d):
    """True si, jugando 'a' ahora, gano seguro en ≤ d jugadas haga lo que haga el rival.
    Ganar = el rival muere y yo no, o morimos los dos siendo yo más larga. Solo sí o no: deja de mirar en
    cuanto el rival tiene una respuesta que no pierde, o yo una acción que gana, así que es barata."""
    if _limite is not None and time.perf_counter() > _limite:
        raise _SinTiempo
    for b in range(3):
        sig, muero, muere_rival = simular_paso(e, a, b)
        if muere_rival and (not muero or len(e["cuerpos"][0]) > len(e["cuerpos"][1])):
            continue                                   # esta respuesta del rival pierde
        if muero or muere_rival or d == 1:
            return False                               # muero, empate, o se acaban las jugadas
        if not any(_gano(sig, a2, d - 1) for a2 in range(3)):
            return False                               # el rival tiene una respuesta que se salva
    return True


def acciones_ganadoras(obs, candidatos, horizontes_por_candidato, inicio):
    """Entre las acciones de horizonte máximo, las que ganan seguro en el MENOR número de jugadas d, desde
    todos los puntos de vista posibles (duda de identidad). [] si no hay o se acaba el tiempo."""
    global _limite
    horizonte = [min(h[a] for h in horizontes_por_candidato) for a in range(3)]
    seguras = [a for a in range(3) if horizonte[a] == max(horizonte) and horizonte[a] > 0]
    estados = [estado_desde_obs(obs, yo) for yo in candidatos]
    _limite = inicio + 0.8 * PRESUPUESTO_S       # margen: solo se para DESPUÉS de pasar el límite
    try:
        for d in range(1, K_BUSQUEDA + 1):
            ganadoras = [a for a in seguras if all(_gano(e, a, d) for e in estados)]
            if ganadoras:
                return ganadoras
    except _SinTiempo:
        pass
    finally:
        _limite = None
    return []


#    Comprobación a más jugadas. Si todas las acciones de horizonte máximo aguantan K jugadas, la búsqueda no
#    las distingue y decide Q, aunque la elegida caiga en una trampa en la jugada K + 1 o K + 2. Mirar K + 2
#    para las 3 acciones no cabe en el tiempo, así que se comprueba SOLO la elegida (pregunta de sí o no, que
#    se corta en cuanto el rival tiene una respuesta que me mata); si no aguanta, la siguiente por Q. Nunca
#    elige una acción de horizonte menor ni pasa del presupuesto.

def _aguanto(e, a, k):
    """True si, jugando 'a' ahora, sobrevivo k jugadas haga lo que haga el rival (misma regla de muerte que
    _f: morir los dos siendo yo más larga es ganar)."""
    if _limite is not None and time.perf_counter() > _limite:
        raise _SinTiempo
    for b in range(3):
        sig, muero, muere_rival = simular_paso(e, a, b)
        if muero and muere_rival:
            if len(e["cuerpos"][0]) > len(e["cuerpos"][1]):
                continue
            return False
        if muero:
            return False
        if muere_rival or k == 1:
            continue
        if not any(_aguanto(sig, a2, k - 1) for a2 in range(3)):
            return False
    return True


def comprobar_mas_lejos(obs, candidatos, horizontes_por_candidato, ya_probadas, q, elegida, inicio):
    """La primera acción (la elegida y después las demás de horizonte máximo, por Q) que aguanta
    K_BUSQUEDA + JUGADAS_EXTRA jugadas desde todos los puntos de vista. Si se acaba el tiempo comprobando una,
    se juega esa; si ninguna aguanta, la elegida.
    Ejemplo: con K = 7 las tres acciones dan [7, 7, 7] y Q elige la derecha; con K = 9 darían [9, 9, 8]:
    la derecha no aguanta 9 jugadas y se juega la siguiente por Q, que sí aguanta."""
    global _limite, USOS_EXTRA, CORTES_EXTRA
    horizonte = [min(h[a] for h in horizontes_por_candidato) for a in range(3)]
    if max(horizonte) < K_BUSQUEDA or time.perf_counter() > inicio + PRESUPUESTO_S - MARGEN_EXTRA_S:
        return elegida                  # ya hay peligro a la vista (decide la búsqueda) o no queda tiempo
    maximas = [a for a in range(3) if horizonte[a] == max(horizonte)]
    nuevas = [a for a in maximas if a not in ya_probadas]
    orden = [elegida] + sorted((a for a in (nuevas or maximas) if a != elegida), key=lambda a: -q[a])
    estados = [estado_desde_obs(obs, yo) for yo in candidatos]
    _limite = inicio + PRESUPUESTO_S
    a = elegida
    try:
        for a in orden:
            if all(_aguanto(e, a, K_BUSQUEDA + JUGADAS_EXTRA) for e in estados):
                USOS_EXTRA += a != elegida
                return a
    except _SinTiempo:
        CORTES_EXTRA += 1
        USOS_EXTRA += a != elegida
        return a
    finally:
        _limite = None
    return elegida


# 5. Memoria de la partida: identidad y situaciones ya vistas
#    Identidad. Con la firma oficial snake_agent_2(obs, id) la sabemos: es el id. Con la firma
#    snake_agent_2(obs, height, width) no se sabe, y se deduce recordando la acción que devolvimos: en el paso
#    siguiente, nuestra serpiente es aquella cuya dirección cambió según esa acción,
#    direction_nueva = (direction_anterior + acción − 1) % 4. Si las dos serpientes giraron igual, sigue la
#    duda y se resuelve en un paso posterior. Si el mismo programa controla las dos serpientes (dos llamadas
#    con la misma obs), cada llamada es un jugador distinto, con su propia memoria.
#    Situaciones vistas (para el anti-bucle). La memoria guarda cada situación de la partida y las acciones
#    que tomamos en ella.

_firma_actual = None    # firma de la última observación recibida
_n_llamada = 0          # cuántas llamadas ha habido ya con esa observación (0 = primer jugador)
_memoria = {}           # clave: ("id", id) con la firma oficial, o n_llamada sin id. Valor: {"firma": de la obs
                        # anterior, "accion": la devuelta, "candidatos": serpientes que podemos ser (0, 1),
                        # "vistas": {firma: acciones ya tomadas en esa situación}}


def reiniciar_memoria():
    """Olvida todo (identidad y situaciones vistas). Lo usan las pruebas para empezar de cero."""
    global _firma_actual, _n_llamada
    _firma_actual, _n_llamada = None, 0
    _memoria.clear()


def _firma(obs):
    """Resumen de la observación: cabezas, direcciones, longitudes, fruta y tamaño del tablero."""
    return (tuple(int(v) for v in obs["head_0"]), tuple(int(v) for v in obs["head_1"]),
            int(obs["direction_0"]), int(obs["direction_1"]), int(obs["length_0"]), int(obs["length_1"]),
            tuple(int(v) for v in obs["fruit"]), int(obs["height"]), int(obs["width"]), int(obs["periodic"]))


def _es_paso_siguiente(prev, actual):
    """True si 'actual' sale de 'prev' en un paso de la misma partida: cada cabeza avanzó una casilla en su
    nueva dirección. Si no, ha empezado una partida nueva."""
    h, w, periodic = actual[7], actual[8], actual[9]
    if prev[7:] != actual[7:]:
        return False
    for j in (0, 1):
        df, dc = DIRS[actual[2 + j]]
        f, c = prev[j][0] + df, prev[j][1] + dc
        if periodic:
            f, c = f % h, c % w
        if (f, c) != actual[j]:
            return False
    return True


def candidatos_identidad(obs, yo=None):
    """Memoria de esta partida para esta llamada, con m["candidatos"] = serpientes (0, 1 o las dos) que pueden
    ser la nuestra. Detecta las partidas nuevas y actualiza la identidad. Si nos dan el id ('yo'), la memoria
    es la de esa serpiente (sirve aunque se llame a las dos serpientes en cualquier orden)."""
    global _firma_actual, _n_llamada
    firma = _firma(obs)
    if yo is not None:
        clave = ("id", yo)
    else:
        if firma == _firma_actual:
            _n_llamada += 1         # otra llamada con la misma obs: el otro jugador
        else:
            _firma_actual, _n_llamada = firma, 0
        clave = _n_llamada
    m = _memoria.get(clave)
    if m is None or not _es_paso_siguiente(m["firma"], firma):
        m = {"candidatos": {0, 1}, "vistas": {}}   # partida nueva: puede ser cualquiera de las dos
    else:
        prev_dirs = (m["firma"][2], m["firma"][3])
        m["candidatos"] = {j for j in m["candidatos"] if firma[2 + j] == (prev_dirs[j] + m["accion"] - 1) % 4}
        if not m["candidatos"]:     # no debería pasar; por si acaso, se vuelve a empezar
            m["candidatos"] = {0, 1}
    m["firma"] = firma
    _memoria[clave] = m
    return m


# 6. Protección: si algo falla dentro del agente (por ejemplo, una observación inesperada), no se rompe el
#    programa del torneo: se devuelve una acción de emergencia, la primera de recto, izquierda, derecha que
#    no muere en el paso siguiente. Se calcula mirando solo obs (sin redes, sin memoria y sin las funciones de
#    arriba, por si el fallo está en ellas). Si también falla, 1 (recto). ERRORES cuenta cuántas veces ha
#    pasado: nuestras pruebas comprueban que sigue en 0, así un fallo no queda oculto.

ACCION_POR_DEFECTO = 1
ERRORES = 0
_PASO = ((-1, 0), (0, 1), (1, 0), (0, -1))   # = DIRS, repetido para no depender del resto del archivo


def _cuerpo_obs(obs, sufijo):
    """Celdas del cuerpo (cabeza primero) leídas de obs, sin el relleno de −1."""
    n = int(obs["length" + sufijo])
    return [(int(f), int(c)) for f, c in np.asarray(obs["snake_body" + sufijo])[:n]]


def _segura(obs, sufijo, accion, ocupadas):
    """True si la acción no mata en el paso siguiente: dentro del tablero (o dando la vuelta si es periódico),
    sin pared y fuera de 'ocupadas' (los cuerpos sin sus colas)."""
    h, w = int(obs["height"]), int(obs["width"])
    d = (int(obs["direction" + sufijo]) + accion - 1) % 4
    f = int(obs["head" + sufijo][0]) + _PASO[d][0]
    c = int(obs["head" + sufijo][1]) + _PASO[d][1]
    if int(obs.get("periodic", 0)):
        f, c = f % h, c % w
    elif not (0 <= f < h and 0 <= c < w):
        return False
    if "board_map" in obs and np.asarray(obs["board_map"])[f, c]:
        return False
    return (f, c) not in ocupadas


def _accion_emergencia_1(obs):
    """Una serpiente: la primera acción segura (recto, izquierda, derecha); si no hay, 1."""
    try:
        ocupadas = set(_cuerpo_obs(obs, "")[:-1])
        for a in (1, 0, 2):
            if _segura(obs, "", a, ocupadas):
                return a
    except Exception:
        pass
    return ACCION_POR_DEFECTO


def _accion_emergencia_2(obs, yo=None):
    """Duelo: la primera acción segura para mi serpiente. Sin id, la primera segura para las dos serpientes
    posibles o, si no hay, para alguna; si no hay ninguna, 1."""
    try:
        cuerpos = [_cuerpo_obs(obs, "_0"), _cuerpo_obs(obs, "_1")]
        ocupadas = set(cuerpos[0][:-1]) | set(cuerpos[1][:-1])
        serpientes = [yo] if yo in (0, 1) else [0, 1]
        seguras = [[a for a in (1, 0, 2) if _segura(obs, f"_{s}", a, ocupadas)] for s in serpientes]
        for a in (1, 0, 2):
            if all(a in lista for lista in seguras):
                return a
        for a in (1, 0, 2):
            if any(a in lista for lista in seguras):
                return a
    except Exception:
        pass
    return ACCION_POR_DEFECTO


# 7. Agentes

def _accion_1(obs, height, width):
    """Agente 1: la acción con mayor Q (greedy, determinista). Q es la media de las 3 redes."""
    f = extract_features(obs, height, width)
    q = np.mean([valores_q(red, f) for red in REDES_1], axis=0)
    return int(np.argmax(q))


def _accion_2(obs, yo=None):
    """Agente 2 (ver el resumen del principio del archivo). 'yo' es el id de la firma oficial (0 o 1), o None
    si no lo sabemos: entonces se deduce con la memoria de la sección 5. Mientras haya duda entre las dos
    serpientes, Q es el mínimo de los dos casos (una acción buena sea cual sea la nuestra) y la búsqueda
    usa el peor horizonte de los dos puntos de vista."""
    inicio = time.perf_counter()       # el presupuesto de tiempo cuenta desde aquí
    if int(obs["length_0"]) == 0 or int(obs["length_1"]) == 0:
        return ACCION_POR_DEFECTO      # observación final: una serpiente ya ha muerto, la partida acabó
    m = candidatos_identidad(obs, yo)  # memoria de la partida (también con el id: la usa el anti-bucle)
    if yo is not None:
        candidatos = [yo]
    else:
        candidatos = sorted(m["candidatos"])
        if len(candidatos) == 2 and _n_llamada == 1:
            # 2.ª llamada con la misma obs: controlamos las dos serpientes. Sin esto, las dos llamadas
            # dudarían igual, elegirían la misma acción y la duda no se resolvería nunca. Se supone el orden
            # habitual (serpiente 0 y después 1); si fuera otro, la memoria lo corrige en el paso siguiente.
            candidatos = [1]

    q = np.min([q_duelo(obs, yo) for yo in candidatos], axis=0)                 # 1. la red
    ya_probadas = m["vistas"].setdefault(m["firma"], set())
    hs = horizontes_con_tiempo(obs, candidatos, inicio)                         # 2. búsqueda de 7 jugadas
    ganadoras = acciones_ganadoras(obs, candidatos, hs, inicio)                 # 3. ¿victoria segura?
    if ganadoras:
        accion = int(max(ganadoras, key=lambda a: q[a]))
    else:
        accion = filtro_g3(q, hs, ya_probadas)                                  # 4. anti-bucle + mayor Q
        if JUGADAS_EXTRA:                                                       # 5. comprobar con 9 jugadas
            accion = comprobar_mas_lejos(obs, candidatos, hs, ya_probadas, q, accion, inicio)
    ya_probadas.add(accion)
    m["accion"] = accion
    return accion


def _id_serpiente(x):
    """El id de la firma oficial: 0 o 1. Cualquier otra cosa (None, o la altura del tablero en la firma
    (obs, height, width), que es como mínimo 3) = no sabemos qué serpiente somos."""
    try:
        v = int(x)
    except (TypeError, ValueError):
        return None
    return v if v in (0, 1) else None


def snake_agent_1(obs, *resto, **opciones):
    """Agente para una serpiente, firma oficial snake_agent_1(obs). Devuelve 0 (izquierda), 1 (recto) o
    2 (derecha). El tamaño del tablero se lee de obs; por robustez acepta también (obs, height, width)."""
    global ERRORES
    try:
        if "height" in obs and "width" in obs:
            height, width = int(obs["height"]), int(obs["width"])
        else:                                      # observación sin el tamaño: firma (obs, height, width)
            height = opciones.get("height", resto[0] if len(resto) > 0 else None)
            width = opciones.get("width", resto[1] if len(resto) > 1 else None)
        return _accion_1(obs, int(height), int(width))
    except Exception:
        ERRORES += 1
        return _accion_emergencia_1(obs)


def snake_agent_2(obs, id=None, *resto, **opciones):
    """Agente para dos serpientes, firma oficial snake_agent_2(obs, id), con id = 0 o 1 (la serpiente que
    controlamos). Devuelve 0 (izquierda), 1 (recto) o 2 (derecha). Por robustez acepta también
    (obs, height, width): sin id, deduce qué serpiente es la suya (sección 5)."""
    global ERRORES
    try:
        return _accion_2(obs, _id_serpiente(id))
    except Exception:
        ERRORES += 1
        _memoria.clear()               # memoria a medias: se empieza de cero en la llamada siguiente
        return _accion_emergencia_2(obs, _id_serpiente(id))
