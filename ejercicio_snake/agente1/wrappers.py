"""
Entorno de ENTRENAMIENTO para Snake, construido por fuera de SnakeEnv.

Capas (de dentro hacia fuera):
  VariableSnakeEnv     crea un SnakeEnv nuevo en cada reset (tamaño, periódico y obstáculos
                       aleatorios) y corta el episodio si la serpiente pasa demasiado sin comer.
  SnakeRewardWrapper   recompensas modificadas (por defecto, las originales sin cambios).
  SnakeFeatureWrapper  observación (diccionario) -> vector de características.

make_train_env(...) las monta en ese orden. El resultado tiene observation_space = Box(n_features(extras),)
y action_space = Discrete(3), que es lo único que necesita train_dqn.

Todo esto solo se usa para ENTRENAR. La evaluación se hace con SnakeEnv tal cual.
"""

import os
import sys

import gymnasium as gym
import numpy as np
from gymnasium import spaces

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from entornos.snake import SnakeEnv
from utils.features import extract_features, n_features
from utils.tablero import crear_tablero, desplazamiento, espacio_libre

# Distribución de tableros de entrenamiento (fase 3 del plan: se cambia desde fuera)
CONFIG_TABLEROS = {
    "min_lado": 6,          # filas y columnas aleatorias entre min_lado y max_lado
    "max_lado": 15,
    "p_periodico": 0.3,     # probabilidad de bordes periódicos
    "p_obstaculos": 0.3,    # probabilidad de poner paredes
    "max_paredes": 4,       # número máximo de segmentos de pared
    "max_largo_frac": 0.5,  # largo máximo de cada pared, como fracción del lado (0.5 = la mitad)
    "min_libres": 0.6,      # al menos el 60 % del tablero libre
}


# Generador de tableros
def tablero_conexo(mapa, periodic):
    """True si todas las celdas libres están conectadas (si no, la fruta podría
    aparecer en una zona a la que la serpiente no puede llegar)."""
    h, w = mapa.shape
    libres = np.argwhere(mapa == 0)
    if len(libres) == 0:
        return False
    tab = {"h": h, "w": w, "periodic": periodic, "board_map": mapa}
    inicio = tuple(int(v) for v in libres[0])
    return espacio_libre(inicio, tab, ocupadas=set()) == len(libres)


def generar_obstaculos(rng, rows, cols, periodic, cfg, intentos=20):
    """Segmentos de pared horizontales o verticales, como los del enunciado
    (mapa[2:5, 4] = 1, mapa[7, 2:8] = 1). None si no sale un mapa válido."""
    for _ in range(intentos):
        mapa = np.zeros((rows, cols), dtype=np.int32)
        for _ in range(int(rng.integers(1, cfg["max_paredes"] + 1))):
            if rng.random() < 0.5:   # pared vertical
                largo = int(rng.integers(2, max(3, int(rows * cfg["max_largo_frac"])) + 1))
                c, r0 = int(rng.integers(cols)), int(rng.integers(0, max(1, rows - largo + 1)))
                mapa[r0:r0 + largo, c] = 1
            else:                    # pared horizontal
                largo = int(rng.integers(2, max(3, int(cols * cfg["max_largo_frac"])) + 1))
                r, c0 = int(rng.integers(rows)), int(rng.integers(0, max(1, cols - largo + 1)))
                mapa[r, c0:c0 + largo] = 1
        if (mapa == 0).mean() >= cfg["min_libres"] and tablero_conexo(mapa, periodic):
            return mapa
    return None


def generar_tablero(rng, cfg):
    """(rows, cols, board_map o None, periodic) aleatorios según cfg."""
    rows = int(rng.integers(cfg["min_lado"], cfg["max_lado"] + 1))
    cols = int(rng.integers(cfg["min_lado"], cfg["max_lado"] + 1))
    periodic = bool(rng.random() < cfg["p_periodico"])
    mapa = None
    if rng.random() < cfg["p_obstaculos"]:
        mapa = generar_obstaculos(rng, rows, cols, periodic, cfg)
    return rows, cols, mapa, periodic


# Capa 1: tablero distinto en cada episodio + límite de hambre
class VariableSnakeEnv(gym.Env):
    """En cada reset crea un SnakeEnv nuevo (SnakeEnv fija el tablero en su __init__).

    Límite de hambre: si pasa hambre_k * (celdas libres) pasos sin comer, el episodio se
    corta con truncated=True. NO es terminated: la serpiente no ha fallado, solo cortamos
    por tiempo (igual que max_steps), así que el objetivo de DQN sigue usando Q(s′).
    """

    def __init__(self, cfg_tableros=None, max_steps=1000, hambre_k=1.0):
        super().__init__()
        self.cfg = {**CONFIG_TABLEROS, **(cfg_tableros or {})}
        self.max_steps = max_steps
        self.hambre_k = hambre_k
        self.action_space = spaces.Discrete(3)
        self.env = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)       # siembra self.np_random -> tableros reproducibles
        rng = self.np_random
        while True:                    # casi siempre a la primera
            rows, cols, mapa, periodic = generar_tablero(rng, self.cfg)
            if mapa is None:
                self.env = SnakeEnv(rows=rows, cols=cols, max_steps=self.max_steps, periodic=periodic)
            else:
                self.env = SnakeEnv(board_map=mapa, max_steps=self.max_steps, periodic=periodic)
            try:
                obs, info = self.env.reset(seed=int(rng.integers(2**31)))
                break
            except ValueError:         # ningún sitio válido para la serpiente: otro tablero
                continue
        self.observation_space = self.env.observation_space
        self.pasos_sin_comer = 0
        self.limite_hambre = int(self.hambre_k * self.env.free_cells_count)
        return obs, info

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        self.pasos_sin_comer = 0 if r > 0 else self.pasos_sin_comer + 1   # r > 0: ha comido
        if not terminated and self.pasos_sin_comer >= self.limite_hambre:
            truncated = True
        return obs, r, terminated, truncated, info


# Capa 2: recompensas modificadas (por defecto, las originales)
def potencial(obs):
    """Φ(s) = −distancia(cabeza, fruta) / (h + w), en [−1, 0]. En periódico, la distancia
    corta (puede dar la vuelta). Sin fruta (tablero lleno): 0."""
    h, w = int(obs["height"]), int(obs["width"])
    tab = crear_tablero(obs, h, w)
    if tab["fruta"][0] < 0:
        return 0.0
    dr, dc = desplazamiento(tab["cuerpo"][0], tab["fruta"], tab)
    return -(abs(dr) + abs(dc)) / (h + w)


def espacio_alcanzable(obs):
    """Celdas libres alcanzables desde la cabeza (sin contarla). La cola cuenta como libre."""
    tab = crear_tablero(obs, int(obs["height"]), int(obs["width"]))
    cabeza = tab["cuerpo"][0]
    return espacio_libre(cabeza, tab, tab["ocupadas"] - {cabeza}) - 1


class SnakeRewardWrapper(gym.Wrapper):
    """Recompensa = original reescalada + shaping hacia la fruta + penalización por espacio.

    Con los valores por defecto devuelve exactamente la recompensa original.
      r_choque, r_fruta, r_paso, r_lleno  sustituyen a −10, +10, −0.1 y +50.
      coef_fruta    shaping basado en potencial: F = coef · (γ·Φ(s′) − Φ(s)), con Φ(s′) = 0 si
                    s′ es terminal. Premia acercarse y castiga alejarse por igual, así que dar
                    vueltas no da puntos y la política óptima no cambia (Ng et al., 1999).
                    gamma tiene que ser el mismo que el de DQN.
      coef_espacio  se resta si, tras moverse, el espacio alcanzable es menor que la longitud.
    """

    ORIGINALES = {-10.0: "r_choque", 10.0: "r_fruta", -0.1: "r_paso", 50.0: "r_lleno"}

    def __init__(self, env, r_choque=-10.0, r_fruta=10.0, r_paso=-0.1, r_lleno=50.0,
                 coef_fruta=0.0, coef_espacio=0.0, gamma=0.99):
        super().__init__(env)
        self.valores = {"r_choque": r_choque, "r_fruta": r_fruta, "r_paso": r_paso, "r_lleno": r_lleno}
        self.coef_fruta, self.coef_espacio, self.gamma = coef_fruta, coef_espacio, gamma

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.phi = potencial(obs)
        return obs, info

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        info["r_original"] = r

        # 1. Reescalar (SnakeEnv solo devuelve estos cuatro valores)
        nueva = self.valores[self.ORIGINALES[float(r)]]

        # 2. Shaping hacia la fruta
        phi2 = 0.0 if terminated else potencial(obs)
        nueva += self.coef_fruta * (self.gamma * phi2 - self.phi)
        self.phi = phi2

        # 3. Penalización por quedarse con poco espacio
        if self.coef_espacio and not terminated and espacio_alcanzable(obs) < int(obs["length"]):
            nueva -= self.coef_espacio

        return obs, nueva, terminated, truncated, info


# Capa 3: observación -> vector de características
class SnakeFeatureWrapper(gym.ObservationWrapper):
    """Diccionario de SnakeEnv -> vector float32 de extract_features (valores en [0, 1]).
    extras: bloques opcionales de características (fase 4), p. ej. ("bfs", "cola")."""

    def __init__(self, env, extras=()):
        super().__init__(env)
        self.extras = tuple(extras)
        self.observation_space = spaces.Box(0.0, 1.0, (n_features(self.extras),), np.float32)

    def observation(self, obs):
        return extract_features(obs, int(obs["height"]), int(obs["width"]), self.extras)


def make_train_env(cfg_tableros=None, cfg_recompensas=None, max_steps=1000, hambre_k=1.0, extras=()):
    """Entorno listo para train_dqn: tableros variados + recompensas + características."""
    env = VariableSnakeEnv(cfg_tableros, max_steps, hambre_k)
    env = SnakeRewardWrapper(env, **(cfg_recompensas or {}))
    return SnakeFeatureWrapper(env, extras)
