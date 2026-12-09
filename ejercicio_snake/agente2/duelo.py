"""
Piezas comunes del agente 2 (dos serpientes, double_snake.py):

  perspectiva(obs, yo)   observación de dos serpientes -> formato de una serpiente, visto desde "yo"
                         (+ claves del rival). Así se reutiliza la geometría de utils/tablero.py.
  arbitro(info, ...)     quién gana, con las reglas del notebook (el entorno no da recompensa
                         cuando se agota el tiempo).
  DuelEnv                entorno de UN jugador para train_dqn: mi serpiente en un lado al azar y
                         el rival es una función fija.

Convención interna de los agentes del duelo: agente(obs, yo) -> 0, 1 o 2, con yo = 0 o 1
(la serpiente que controla), la misma que la firma oficial snake_agent_2(obs, id) del enunciado v04.
La entrega acepta también la firma antigua (obs, height, width), deduciendo la serpiente (fase H).
"""

import os
import sys
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from entornos.double_snake import TwoSnakeGymEnv

EMPATE = -1    # "ganador" cuando pierden las dos (choque simultáneo o tiempo con igual longitud)


# Punto de vista de una serpiente
def perspectiva(obs, yo):
    """Diccionario con las claves de SnakeEnv (head, snake_body, length, direction, fruit,
    periodic, height, width) para MI serpiente, más rival_head, rival_body, rival_length y
    rival_direction. No hay board_map: en el duelo no hay obstáculos (crear_tablero lo trata como None)."""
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


# Reglas de la competición (notebook)
def arbitro(info, terminated, truncated):
    """None si la partida sigue. Si ha terminado, (ganador, causa): ganador = 0, 1 o EMPATE.

    Reglas, por orden:
      - Choca una sola                -> gana la otra.                         causa "choque"
      - Chocan las dos a la vez       -> gana la de más puntos; si empatan,    causa "choque simultáneo"
                                         pierden las dos.
      - Se agota el tiempo (o se llena el tablero, que las reglas no cubren) con las dos vivas
                                      -> gana la de más puntos; si empatan,    causa "tiempo" / "tablero lleno"
                                         pierden las dos.
    "Más puntos" = más frutas = serpiente más larga (las dos empiezan igual de largas). Se usa
    info["scores"] porque, cuando una muere, su longitud en la observación pasa a 0."""
    if not (terminated or truncated):
        return None
    viva_0, viva_1 = info["alive"]
    p0, p1 = info["scores"]
    if viva_0 != viva_1:                     # una muerta y otra viva (si choca en el último paso, cuenta el choque)
        return (0 if viva_0 else 1), "choque"
    if not viva_0:
        causa = "choque simultáneo"
    elif terminated:
        causa = "tablero lleno"
    else:
        causa = "tiempo"
    if p0 == p1:
        return EMPATE, causa
    return (0 if p0 > p1 else 1), causa


# Entorno de un jugador para train_dqn
class DuelEnv(gym.Env):
    """Duelo visto por una serpiente, con la API de un entorno normal de Gymnasium.

    rival(obs, yo) -> acción     el otro jugador (función fija: heurística, agente 1, red congelada...).
                                 Si es una LISTA de funciones, se sortea una en cada partida.
    features(obs, yo, paso) -> vector float32 de n_features valores (mi observación para la red).

    En cada reset se sortea MI lado (0 o 1), porque las salidas son simétricas pero no iguales, y el rival.
    Recompensa R0 (fase A): +1 si gano, −1 si pierdo o empato (empatar = perder para las dos), 0 en los
    demás pasos. Añadidos opcionales (fase D), en el diccionario 'recompensa':
      coef_fruta  + coef_fruta por cada fruta que como (D2).
      coef_largo  shaping basado en potencial (D3): + γ·Φ(s′) − Φ(s), con Φ(s) = coef_largo · (mis frutas −
                  las del rival) = coef_largo · (diferencia de longitud), y Φ = 0 en el estado final.
                  No cambia la política óptima (Ng et al., 1999); solo da una señal en cada paso.
      gamma       el mismo γ que DQN (si no, el shaping deja de ser neutral).
    Añadidos del paso 7 (ideas de la usuaria; 0 = desactivado):
      coef_choque −coef_choque extra si MI serpiente muere chocando (morir es peor que perder por puntos).
      coef_dist   shaping por potencial hacia la fruta: Φ(s) = −coef_dist · |cabeza − fruta|₁ / (filas + columnas).
                  Acercarse un paso da ≈ +coef_dist/16 en 8x8 y alejarse lo mismo en negativo. Φ(s) y Φ(s′) se
                  miden hasta la fruta de ANTES del paso: si como, Φ(s′) = 0 (la fruta nueva aparece lejos y no
                  debe anular el premio), y si come el rival no hay salto. En el paso final el término vale 0 (con
                  Φ = 0 al morir, morir lejos de la fruta daría un premio).
      coef_hambre −coef_hambre por paso cuando llevo más de PASOS_HAMBRE pasos sin comer.
      coef_bucle  −coef_bucle si repito (cabeza, dirección, longitud) de alguno de los últimos VENTANA_BUCLE pasos.

    Añadidos del paso 9 (robustez a la duración; desactivados por defecto):
      tope_hambre       el castigo por hambre acumulado en una partida no pasa de este valor (p. ej. 0,3).
                        Con partidas largas, −0,002 por paso podría sumar más que perder (−1). 0 = sin tope.
      duracion_partida  [mín, máx]: cada partida dura un max_steps al azar en ese rango (p. ej. [100, 1000]),
                        para no aprender solo partidas de 200 pasos. No es una recompensa, pero va en este
                        diccionario para que quede guardada en la configuración del experimento.

    Fin de partida: SIEMPRE terminated=True, también cuando se agota el tiempo. En el duelo, el tiempo
    no es un corte artificial: la partida acaba y se decide el ganador, así que no hay futuro que
    estimar (y = r). Por eso truncated es siempre False."""

    PASOS_HAMBRE = 30     # ≈ dos veces cruzar el tablero 8x8
    VENTANA_BUCLE = 50

    def __init__(self, rival, features, n_features, rows=8, cols=8, max_steps=200, periodic=False, recompensa=None):
        super().__init__()
        self.recompensa = {"coef_fruta": 0.0, "coef_largo": 0.0, "gamma": 0.99, "coef_choque": 0.0,
                           "coef_dist": 0.0, "coef_hambre": 0.0, "coef_bucle": 0.0, "tope_hambre": 0.0,
                           "duracion_partida": None, **(recompensa or {})}
        self.rivales = list(rival) if isinstance(rival, (list, tuple)) else [rival]
        self.features = features
        self.env = TwoSnakeGymEnv(rows=rows, cols=cols, max_steps=max_steps, periodic=periodic)
        self.max_steps = max_steps
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n_features,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)             # siembra self.np_random -> lados y partidas reproducibles
        self.yo = int(self.np_random.integers(2))
        self.rival = self.rivales[int(self.np_random.integers(len(self.rivales)))]
        if self.recompensa["duracion_partida"]:          # paso 9: duración al azar (el entorno la lee en step)
            lo, hi = self.recompensa["duracion_partida"]
            self.env.max_steps = int(self.np_random.integers(lo, hi + 1))
        self.obs, info = self.env.reset(seed=int(self.np_random.integers(2**31)))
        self.paso = 0                        # la observación no trae el número de paso: lo contamos aquí
        self.frutas = [0, 0]                 # info["scores"] del paso anterior
        self.sin_comer = 0                   # pasos desde mi última fruta (coef_hambre)
        self.hambre_total = 0.0              # castigo por hambre ya cobrado en esta partida (tope_hambre)
        self.vistos = deque(maxlen=self.VENTANA_BUCLE)   # mis últimos (cabeza, dirección, longitud) (coef_bucle)
        return self.features(self.obs, self.yo, self.paso), {"yo": self.yo}

    def step(self, action):
        a_rival = self.rival(self.obs, 1 - self.yo)
        self.obs_antes = self.obs
        acciones = [int(action), a_rival] if self.yo == 0 else [a_rival, int(action)]
        self.obs, _, terminated, truncated, info = self.env.step(np.array(acciones))
        self.paso += 1

        resultado = arbitro(info, terminated, truncated)
        recompensa = 0.0
        if resultado is not None:
            ganador, causa = resultado
            recompensa = 1.0 if ganador == self.yo else -1.0
            info = {**info, "ganador": ganador, "causa": causa}

        # Añadidos de la fase D (0 con los valores por defecto)
        cfg, yo, rival = self.recompensa, self.yo, 1 - self.yo
        frutas = list(info["scores"])
        recompensa += cfg["coef_fruta"] * (frutas[yo] - self.frutas[yo])
        phi = cfg["coef_largo"] * (self.frutas[yo] - self.frutas[rival])
        phi_sig = 0.0 if resultado is not None else cfg["coef_largo"] * (frutas[yo] - frutas[rival])
        recompensa += cfg["gamma"] * phi_sig - phi

        # Añadidos del paso 7 (0 con los valores por defecto)
        comi = frutas[yo] > self.frutas[yo]
        if resultado is not None and not info["alive"][yo]:
            recompensa -= cfg["coef_choque"]
        if cfg["coef_dist"] and resultado is None:      # en el paso final, 0: morir no "devuelve" el potencial
            fruta = self.obs_antes["fruit"]               # la de ANTES del paso, en s y en s′ (si yo como,
            phi = self._phi_dist(self.obs_antes, fruta)   # la distancia en s′ es 0; si come el rival, la
            phi_sig = self._phi_dist(self.obs, fruta)     # fruta nueva no da un salto que no es mío)
            recompensa += cfg["gamma"] * phi_sig - phi
        self.sin_comer = 0 if comi else self.sin_comer + 1
        if self.sin_comer > self.PASOS_HAMBRE:
            castigo = cfg["coef_hambre"]
            if cfg["tope_hambre"]:                      # paso 9: no cobrar más que el tope en toda la partida
                castigo = min(castigo, cfg["tope_hambre"] - self.hambre_total)
            recompensa -= castigo
            self.hambre_total += castigo
        if resultado is None and cfg["coef_bucle"]:
            yo_ahora = (tuple(self.obs[f"head_{yo}"]), int(self.obs[f"direction_{yo}"]), int(self.obs[f"length_{yo}"]))
            if yo_ahora in self.vistos:
                recompensa -= cfg["coef_bucle"]
            self.vistos.append(yo_ahora)
        self.frutas = frutas
        info["yo"] = self.yo
        if resultado is None:
            f = self.features(self.obs, self.yo, self.paso)
        else:
            # Estado final: DQN no lo usa (el objetivo lo multiplica por 1 − terminated = 0), y si mi
            # serpiente ha muerto ni siquiera tiene cabeza en la observación. Basta un vector de ceros.
            f = np.zeros(self.observation_space.shape, dtype=np.float32)
        return f, recompensa, resultado is not None, False, info

    def _phi_dist(self, obs, fruta):
        """Potencial de coef_dist: −coef · distancia Manhattan de mi cabeza a 'fruta' / (filas + columnas)."""
        d = np.abs(np.asarray(obs[f"head_{self.yo}"]) - np.asarray(fruta)).sum()
        return -self.recompensa["coef_dist"] * d / (int(obs["height"]) + int(obs["width"]))
