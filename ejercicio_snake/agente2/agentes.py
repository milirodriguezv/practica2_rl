"""
Agentes del duelo sin aprendizaje. Cada uno es a la vez un CANDIDATO a entrega (snake_agent_2) y un
RIVAL con el que medir y entrenar a los demás: la misma función puede jugar en cualquiera de los lados.

Convención interna: agente(obs, yo) -> 0, 1 o 2, con yo = la serpiente que controla (0 o 1).
AGENTES reúne los que se pueden usar por nombre en torneo.py.

  B0  agente 1 tal cual: no ve al rival.
  B1  agente 1 viendo el cuerpo del rival como pared (board_map): misma red, sin reentrenar.
  B2  B1 + no meterse donde la cabeza del rival puede llegar si mide igual o más (choque que pierdo).
  B3  heurística de duelo, sin red: seguridad, fruta solo si llego antes, si no, territorio.
  B4  agresivo: si soy más largo, voy a por la cabeza del rival; si no, juega como B3 (fase D).
  b2r, b3r  B2 y B3 con un 5 % de acciones al azar (para que una red no memorice sus manías).

Rivales "tipo compañeros" (paso 1 de la hoja de ruta, PLAN.md 6.5): imitan lo que pueden traer otros grupos.
  v0           agent_v0 del profesor: recto y gira a la derecha antes del borde; no ve nada más.
  codicioso    el heurístico del agente 1 (seguro, luego lo más cerca posible de la fruta) con el rival como pared.
  aleat_seguro una acción al azar entre las que no chocan (rival como pared).
  entrega      snake_agent_2 de snake_agents.py con la FIRMA OFICIAL (obs, 8, 8): lo que se entrega de verdad.

Fase G (paso 2 de la hoja de ruta): filtro de seguridad encima de las Q de la entrega, con el id explícito.
  d2_id        la red de la entrega (ens:d2_fruta en NumPy) con el id explícito, sin filtro (referencia)
  g1_d2        + filtro de riesgo: evitar la celda a la que puede llegar la cabeza del rival si mide >= que yo
  g2_d2        + filtro de riesgo y de espacio (no meterme donde quedan menos celdas libres que mi longitud)

Fase G3 (paso 4b): filtro que mira K jugadas por delante (agente2/busqueda.py), con el id explícito.
  g3k2_d2, g3k3_d2, g3k5_d2   red de la entrega + G3 con K = 2, 3 y 5 (sin anti-bucle, para comparar con g1_d2)

Paso 6, punto 6: otras formas de combinar las 3 redes de la entrega (todas con G3 K = 5, id explícito,
sin anti-bucle; la referencia es g3k5_d2, que usa la MEDIA de las Q):
  g3_voto      cada red vota su mejor acción; puntuación = votos (desempate por la media de Q)
  g3_min       mínimo de las 3 Q (prudente: una acción vale lo que dice la red más pesimista)
  g3_mediana   mediana de las 3 Q (ignora la red más extrema hacia cada lado)

Paso 6, filtro G4 (perfil B del diagnóstico: nos encerramos solas cuando vamos ganando):
  g4_d2        G3 K = 5 + desempate por COLA ALCANZABLE: entre las acciones de horizonte máximo, primero
               las que dejan que la cabeza pueda llegar a su cola (características [14:17]); después Q
"""

import os
import sys

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

import snake_agents
from agente2.busqueda import horizontes
from agente2.duelo import perspectiva
from utils.baselines import agent_v0, agente_heuristico
from utils.tablero import celda_bloqueada, crear_tablero, distancias, mover

_rng = np.random.default_rng(0)


# Ver al rival
def cuerpo_rival(p):
    """Lista de celdas del rival (cabeza primero), sin el relleno de −1."""
    n = int(p["rival_length"])
    return [tuple(int(v) for v in seg) for seg in p["rival_body"][:n]]


def con_rival(obs, yo):
    """perspectiva(obs, yo) + board_map con el cuerpo del rival marcado como pared (1).

    Cola del rival: se libera en este paso salvo que el rival coma. Se marca como pared solo si
    su cabeza está al lado de la fruta (podría comer); si no, se deja libre."""
    p = perspectiva(obs, yo)
    h, w = int(obs["height"]), int(obs["width"])
    mapa = np.zeros((h, w), dtype=np.int32)
    rival = cuerpo_rival(p)
    if rival:
        tab = crear_tablero(p, h, w)         # solo para usar mover (bordes periódicos incluidos)
        fruta = tab["fruta"]
        puede_comer = fruta[0] >= 0 and any(mover(rival[0], d, tab) == fruta for d in range(4))
        for r, c in (rival if puede_comer else rival[:-1]):
            mapa[r, c] = 1
    p["board_map"] = mapa
    return p


def siguientes_rival(p, tab):
    """Celdas a las que puede llegar la cabeza del rival en el próximo paso (sus 3 movimientos:
    izquierda, recto, derecha), sin contar las que para él son pared (no irá: moriría)."""
    rival = cuerpo_rival(p)
    if not rival:
        return set()
    d_rival = int(p["rival_direction"])
    celdas = set()
    for a in range(3):
        celda = mover(rival[0], (d_rival + a - 1) % 4, tab)
        if not celda_bloqueada(celda, tab):
            celdas.add(celda)
    return celdas


def celdas_riesgo(p, tab):
    """siguientes_rival SI el rival mide igual o más que yo: si los dos entramos en la misma celda,
    pierdo (más corto: muero; igual: morimos los dos = perder). Si soy más largo, no hay riesgo."""
    if len(cuerpo_rival(p)) < len(tab["cuerpo"]):
        return set()
    return siguientes_rival(p, tab)


# B0 y B1: el agente 1 de la entrega
def aleatorio(obs, yo):
    """Acción al azar. Solo sirve para comprobar que el torneo funciona."""
    return int(_rng.integers(3))


def b0_ciego(obs, yo):
    """B0: el agente 1 tal cual. Para él, el cuerpo del rival es una celda libre."""
    return snake_agents.snake_agent_1(perspectiva(obs, yo), int(obs["height"]), int(obs["width"]))


def b1_pared(obs, yo):
    """B1: el agente 1 viendo al rival como pared. La red se entrenó con paredes y obstáculos y
    sabe esquivarlos, así que no hace falta reentrenar: solo cambia lo que ve."""
    return snake_agents.snake_agent_1(con_rival(obs, yo), int(obs["height"]), int(obs["width"]))


# B2: B1 + filtro contra choques de cabeza
def b2_filtro(obs, yo):
    """B2: las Q de la red de B1, pero la acción se elige por niveles de seguridad:
      1. no choca, no entra en una celda de riesgo y deja mi cola alcanzable -> la de mayor Q;
      2. no choca y no entra en una celda de riesgo                         -> la de mayor Q;
      3. no choca (todas tienen riesgo)                                     -> la de más espacio libre;
      4. todas chocan                                                       -> la de mayor Q (pierde igual).
    Características (17): [0:3] choca, [7:10] espacio libre, [14:17] cola alcanzable."""
    h, w = int(obs["height"]), int(obs["width"])
    p = con_rival(obs, yo)
    f = snake_agents.extract_features(p, h, w)
    q = np.mean([snake_agents.valores_q(red, f) for red in snake_agents.REDES_1], axis=0)

    tab = crear_tablero(p, h, w)
    cabeza, d = tab["cuerpo"][0], tab["dir"]
    riesgo = celdas_riesgo(p, tab)
    con_riesgo = [mover(cabeza, (d + a - 1) % 4, tab) in riesgo for a in range(3)]
    no_choca = [a for a in range(3) if f[a] == 0]

    nivel_1 = [a for a in no_choca if not con_riesgo[a] and f[14 + a] == 1]
    nivel_2 = [a for a in no_choca if not con_riesgo[a]]
    for candidatas in (nivel_1, nivel_2):
        if candidatas:
            return int(max(candidatas, key=lambda a: q[a]))
    if no_choca:
        return int(max(no_choca, key=lambda a: (f[7 + a], q[a])))
    return int(np.argmax(q))


# Análisis de cada acción (lo usan B3 y las características de la red, agente2/features_duelo.py)
def analizar_acciones(obs, yo):
    """Para cada acción (0 izquierda, 1 recto, 2 derecha), None si choca o, si no, un diccionario:
      riesgo      la cabeza del rival puede llegar a esa celda y mide >= que yo (choque que pierdo)
      espacio     celdas libres alcanzables después de moverme (flood fill)
      territorio  celdas a las que llego antes que el rival (Voronoi con dos BFS)
      d_fruta     pasos hasta la fruta por el camino más corto real ("lejos" si no llego)
      llego_antes llego a la fruta antes que el rival, o a la vez siendo más largo
      d_ataque    pasos hasta la celda más cercana a la que puede ir la cabeza del rival (para B4)
    Devuelve (acciones, contexto); contexto = p (perspectiva con el rival como pared), tab, rival, lejos."""
    h, w = int(obs["height"]), int(obs["width"])
    p = con_rival(obs, yo)
    tab = crear_tablero(p, h, w)
    cabeza, d = tab["cuerpo"][0], tab["dir"]
    largo = len(tab["cuerpo"])
    fruta = tab["fruta"]
    riesgo = celdas_riesgo(p, tab)
    sig_rival = siguientes_rival(p, tab)

    # Distancias del rival desde su cabeza (su cabeza está marcada como pared: se quita para el BFS)
    rival = cuerpo_rival(p)
    dist_rival = {}
    if rival:
        mapa_r = tab["board_map"].copy()
        mapa_r[rival[0]] = 0
        tab_r = {**tab, "board_map": mapa_r}
        dist_rival = distancias(rival[0], tab_r, tab["ocupadas"] | {cabeza})
    lejos = h * w + 1                        # "infinito": celda a la que no se llega

    acciones = []
    for a in range(3):
        nueva = mover(cabeza, (d + a - 1) % 4, tab)
        if celda_bloqueada(nueva, tab):
            acciones.append(None)
            continue
        dist_yo = distancias(nueva, tab, tab["ocupadas"] | {cabeza})   # pasos desde 'nueva'
        d_fruta = 1 + dist_yo[fruta] if fruta[0] >= 0 and fruta in dist_yo else lejos
        d_fruta_rival = dist_rival.get(fruta, lejos)
        acciones.append({
            "riesgo": nueva in riesgo,
            "espacio": len(dist_yo),
            "territorio": sum(1 for c, k in dist_yo.items() if 1 + k < dist_rival.get(c, lejos)),
            "d_fruta": d_fruta,
            "llego_antes": d_fruta < d_fruta_rival or (d_fruta == d_fruta_rival < lejos and largo > len(rival)),
            "d_ataque": min((dist_yo.get(c, lejos) for c in sig_rival), default=lejos),
        })
    return acciones, {"p": p, "tab": tab, "rival": rival, "lejos": lejos}


# B3: heurística de duelo
def b3_duelo(obs, yo):
    """B3: entre las acciones que no chocan, la mejor según (por este orden):
      1. segura: sin riesgo de choque de cabeza que pierdo y con espacio libre >= mi longitud;
      2. si llego a la fruta ANTES que el rival (o a la vez siendo más largo): la que me deja más cerca;
      3. si no: la de más TERRITORIO (celdas a las que llego antes que el rival), y después más espacio.
    Distancias reales con BFS (rodean cuerpos y bordes). Si todas chocan, recto (pierde igual)."""
    acciones, ctx = analizar_acciones(obs, yo)
    largo = len(ctx["tab"]["cuerpo"])
    mejor_accion, mejor_clave = 1, None
    for a, x in enumerate(acciones):
        if x is None:
            continue
        segura = not x["riesgo"] and x["espacio"] >= largo
        # Las tuplas se comparan elemento a elemento: primero "segura"; luego, si llego antes,
        # (1, −distancia, territorio); si no, (0, territorio, espacio)
        objetivo = (1, -x["d_fruta"], x["territorio"]) if x["llego_antes"] else (0, x["territorio"], x["espacio"])
        clave = (segura, objetivo)
        if mejor_clave is None or clave > mejor_clave:
            mejor_accion, mejor_clave = a, clave
    return mejor_accion


# B4: agresivo
def b4_agresivo(obs, yo):
    """B4: imita a un rival que BUSCA ganarnos. Entre las acciones que no chocan:
      1. segura: sin riesgo de choque de cabeza que pierdo y con espacio libre >= mi longitud;
      2. si soy MÁS LARGO: la que me acerca a las celdas adonde puede ir la cabeza del rival
         (buscar el choque de cabezas, que gano, o al menos acorralarlo);
      3. si no: como B3 (fruta si llego antes; si no, territorio), para crecer y poder atacar."""
    acciones, ctx = analizar_acciones(obs, yo)
    largo = len(ctx["tab"]["cuerpo"])
    mas_largo = bool(ctx["rival"]) and largo > len(ctx["rival"])
    mejor_accion, mejor_clave = 1, None
    for a, x in enumerate(acciones):
        if x is None:
            continue
        segura = not x["riesgo"] and x["espacio"] >= largo
        if mas_largo:
            objetivo = (2, -x["d_ataque"], x["espacio"])
        elif x["llego_antes"]:
            objetivo = (1, -x["d_fruta"], x["territorio"])
        else:
            objetivo = (0, x["territorio"], x["espacio"])
        clave = (segura, objetivo)
        if mejor_clave is None or clave > mejor_clave:
            mejor_accion, mejor_clave = a, clave
    return mejor_accion


# Versiones con ruido
def con_ruido(agente, epsilon=0.1, seed=0):
    """El mismo agente, pero con probabilidad epsilon elige una acción al azar. Sirve para entrenar:
    contra un rival determinista, una red puede aprender sus manías exactas y explotarlas."""
    rng = np.random.default_rng(seed)

    def ruidoso(obs, yo):
        if rng.random() < epsilon:
            return int(rng.integers(3))
        return agente(obs, yo)

    return ruidoso


# Rivales tipo compañeros
def v0(obs, yo):
    """agent_v0 del profesor, sin ver al rival: lo más simple que puede entregar un grupo."""
    return agent_v0(perspectiva(obs, yo), int(obs["height"]), int(obs["width"]))


def codicioso(obs, yo):
    """Heurístico del agente 1 con el rival como pared: primero no encerrarse, luego ir a la fruta
    (distancia Manhattan, sin pensar en si el rival llega antes)."""
    return agente_heuristico(con_rival(obs, yo), int(obs["height"]), int(obs["width"]))


def aleat_seguro(obs, yo):
    """Al azar entre las acciones que no chocan (rival como pared). Si todas chocan, recto."""
    p = con_rival(obs, yo)
    tab = crear_tablero(p, int(obs["height"]), int(obs["width"]))
    cabeza, d = tab["cuerpo"][0], tab["dir"]
    seguras = [a for a in range(3) if not celda_bloqueada(mover(cabeza, (d + a - 1) % 4, tab), tab)]
    return int(_rng.choice(seguras)) if seguras else 1


def entrega(obs, yo):
    """La entrega tal cual, con la firma oficial: no recibe 'yo', lo deduce (fase H)."""
    return snake_agents.snake_agent_2(obs, int(obs["height"]), int(obs["width"]))


# Fase G: filtro de seguridad encima de la red
def filtro_g(q, acciones, largo, con_espacio):
    """Elige la acción por niveles de seguridad; dentro del mejor nivel que no esté vacío, la de mayor Q.
      1. (solo si con_espacio) no choca, sin riesgo de choque de cabeza y espacio libre >= mi longitud;
      2. no choca y sin riesgo de choque de cabeza (el rival puede llegar a esa celda y mide >= que yo);
      3. no choca.
    Si todas chocan, la de mayor Q (se pierde igual). 'acciones' es la salida de analizar_acciones."""
    niveles = []
    if con_espacio:
        niveles.append([a for a, x in enumerate(acciones) if x and not x["riesgo"] and x["espacio"] >= largo])
    niveles.append([a for a, x in enumerate(acciones) if x and not x["riesgo"]])
    niveles.append([a for a, x in enumerate(acciones) if x])
    for candidatas in niveles:
        if candidatas:
            return int(max(candidatas, key=lambda a: q[a]))
    return int(np.argmax(q))


def con_filtro_g(con_espacio):
    """Agente = Q del ensamble de la entrega (snake_agents.q_duelo, con el id explícito) + filtro_g."""
    def agente(obs, yo):
        q = snake_agents.q_duelo(obs, yo)
        acciones, ctx = analizar_acciones(obs, yo)
        return filtro_g(q, acciones, len(ctx["tab"]["cuerpo"]), con_espacio)
    return agente


def filtro_g3(q, horizonte):
    """Fase G3: se quedan las acciones con el horizonte garantizado MÁXIMO (busqueda.horizontes) y entre
    ellas decide Q. Si todas tienen el mismo horizonte (lo normal), decide la red sola. Con K = 1 es G1."""
    mejores = [a for a in range(3) if horizonte[a] == max(horizonte)]
    return int(max(mejores, key=lambda a: q[a]))


def con_filtro_g3(K):
    """Agente = Q del ensamble de la entrega (snake_agents.q_duelo, con el id explícito) + filtro_g3 con K."""
    def agente(obs, yo):
        return filtro_g3(snake_agents.q_duelo(obs, yo), horizontes(obs, yo, K))
    return agente


def q_ensamble(obs, yo, modo):
    """Puntuación por acción del ensamble de la entrega (snake_agents.REDES_2) combinando las 3 redes
    según 'modo': "media" (la de la entrega), "voto", "min" o "mediana"."""
    f = snake_agents.features_duelo(obs, yo)
    qs = np.array([snake_agents.valores_q(red, f) for red in snake_agents.REDES_2])   # (3 redes, 3 acciones)
    media = qs.mean(axis=0)
    if modo == "media":
        return media
    if modo == "voto":
        votos = np.bincount(qs.argmax(axis=1), minlength=3).astype(float)
        return votos + 0.01 * media / (np.abs(media).max() + 1e-9)    # el término pequeño solo desempata
    if modo == "min":
        return qs.min(axis=0)
    if modo == "mediana":
        return np.median(qs, axis=0)
    raise ValueError(modo)


def con_ensamble_g3(modo, K=5):
    def agente(obs, yo):
        return filtro_g3(q_ensamble(obs, yo, modo), horizontes(obs, yo, K))
    return agente


def filtro_g4(q, horizonte, cola):
    """Fase G4: como filtro_g3, pero entre las acciones de horizonte máximo se prefieren las que dejan la
    cola alcanzable (cola[a] = 1). Si ninguna la deja, decide Q entre todas las de horizonte máximo."""
    mejores = [a for a in range(3) if horizonte[a] == max(horizonte)]
    con_cola = [a for a in mejores if cola[a]]
    return int(max(con_cola or mejores, key=lambda a: q[a]))


def con_filtro_g4(K=5):
    def agente(obs, yo):
        f = snake_agents.features_duelo(obs, yo)
        q = np.mean([snake_agents.valores_q(red, f) for red in snake_agents.REDES_2], axis=0)
        return filtro_g4(q, horizontes(obs, yo, K), f[14:17])
    return agente


def d2_id(obs, yo):
    """La red de la entrega con el id explícito y sin filtro (referencia para medir G)."""
    return int(np.argmax(snake_agents.q_duelo(obs, yo)))


AGENTES = {
    "aleatorio": aleatorio,
    "b0": b0_ciego,
    "b1": b1_pared,
    "b2": b2_filtro,
    "b3": b3_duelo,
    "b4": b4_agresivo,
    "b2r": con_ruido(b2_filtro, 0.05, seed=2),   # 5 %: con 10 % chocaban demasiado (B3 les ganaba ~90 %)
    "b3r": con_ruido(b3_duelo, 0.05, seed=3),
    "v0": v0,
    "codicioso": codicioso,
    "aleat_seguro": aleat_seguro,
    "entrega": entrega,
    "d2_id": d2_id,
    "g1_d2": con_filtro_g(con_espacio=False),
    "g2_d2": con_filtro_g(con_espacio=True),
    "g3k2_d2": con_filtro_g3(2),
    "g3k3_d2": con_filtro_g3(3),
    "g3k5_d2": con_filtro_g3(5),
    "g3_voto": con_ensamble_g3("voto"),
    "g3_min": con_ensamble_g3("min"),
    "g3_mediana": con_ensamble_g3("mediana"),
    "g4_d2": con_filtro_g4(),
}
