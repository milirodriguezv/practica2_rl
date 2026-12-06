"""
Agentes de referencia (sin aprendizaje) para comparar con el DQN.

Misma firma que la entrega: agente(obs, height, width) -> 0, 1 o 2
(0 = girar a la izquierda, 1 = seguir recto, 2 = girar a la derecha).
"""

from snake_features import celda_bloqueada, crear_tablero, desplazamiento, espacio_libre, mover


def agent_v0(obs, height, width):
    """Referencia muy simple: sigue recto y gira a la derecha si delante está el borde.
    No mira su cuerpo, ni los obstáculos, ni la fruta (en periódico, nunca gira)."""
    tab = crear_tablero(obs, height, width)
    r, c = mover(tab["cuerpo"][0], tab["dir"], tab)
    fuera = not (0 <= r < tab["h"] and 0 <= c < tab["w"])
    return 2 if fuera else 1


def agente_heuristico(obs, height, width):
    """Referencia fuerte: entre las acciones que no chocan, elige por este orden de prioridad:
      1. que no la encierre (espacio alcanzable >= longitud),
      2. que deje la cabeza más cerca de la fruta,
      3. que deje más espacio libre (desempate).
    Si todas chocan, sigue recto (ha perdido igualmente)."""
    tab = crear_tablero(obs, height, width)
    cabeza, d = tab["cuerpo"][0], tab["dir"]
    longitud = len(tab["cuerpo"])
    ocupadas_despues = tab["ocupadas"] | {cabeza}   # la cabeza pasa a ser cuerpo; la cola se libera

    mejor_accion, mejor_clave = 1, None
    for a in range(3):
        nueva = mover(cabeza, (d + a - 1) % 4, tab)
        if celda_bloqueada(nueva, tab):
            continue
        espacio = espacio_libre(nueva, tab, ocupadas_despues)
        dist = 0
        if tab["fruta"][0] >= 0:
            dr, dc = desplazamiento(nueva, tab["fruta"], tab)
            dist = abs(dr) + abs(dc)
        # Las tuplas se comparan elemento a elemento: primero "segura", luego distancia, luego espacio
        clave = (espacio >= longitud, -dist, espacio)
        if mejor_clave is None or clave > mejor_clave:
            mejor_accion, mejor_clave = a, clave
    return mejor_accion
