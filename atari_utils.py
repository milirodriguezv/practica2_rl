"""
Utilidades para Pong, compartidas con Actor-Critic (no cambiar la interfaz sin avisar).

- make_pong_env: Pong con el preprocesado del paper de DQN (Mnih et al., 2015).
- NatureCNN: la red convolucional de ese mismo paper.
"""

import ale_py
import gymnasium as gym
import torch.nn as nn
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

gym.register_envs(ale_py)  # registra los entornos "ALE/..." en Gymnasium 1.x


def make_pong_env(seed=None, render_mode=None):
    """Pong con el preprocesado del paper de DQN. Observación: uint8 de forma (4, 84, 84).

    - frameskip=1 en gym.make porque AtariPreprocessing ya repite cada acción 4 fotogramas
      (si no, se saltarían 4 x 4 = 16).
    - AtariPreprocessing: 84x84, escala de grises, máximo de los 2 últimos fotogramas
      (quita el parpadeo) y hasta 30 NOOP aleatorios al reiniciar (estados iniciales variados).
    - FrameStackObservation: apila los 4 últimos fotogramas para que el estado
      contenga movimiento (velocidad y dirección de la pelota).
    El resto de parámetros, por defecto (incluidas las sticky actions de Pong-v5).
    """
    env = gym.make("ALE/Pong-v5", frameskip=1, render_mode=render_mode)
    env = AtariPreprocessing(env, frame_skip=4, screen_size=84, grayscale_obs=True, noop_max=30)
    env = FrameStackObservation(env, 4)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


class NatureCNN(nn.Module):
    """CNN de Mnih et al. (2015): conv 32x8x8 s4 -> conv 64x4x4 s2 -> conv 64x3x3 s1 -> dense 512 -> n_outputs.
    Divide la entrada entre 255 dentro de forward()."""

    def __init__(self, n_outputs):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),   # (4, 84, 84) -> (32, 20, 20)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),  # -> (64, 9, 9)
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),  # -> (64, 7, 7)
            nn.ReLU(),
            nn.Flatten(),                                # -> 64 * 7 * 7 = 3136
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, n_outputs),  # DQN: un Q por acción; Actor-Critic: logits o valor
        )

    def forward(self, x):
        # x: (B, 4, 84, 84), uint8 o float en [0, 255] -> normalizamos a [0, 1]
        x = x.float() / 255.0
        return self.head(self.features(x))
