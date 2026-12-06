import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pygame
import random

import matplotlib.pyplot as plt
from IPython.display import HTML
from matplotlib import animation

class TwoSnakeGymEnv(gym.Env):
    """
    Entorno competitivo de dos serpientes en Gymnasium sin obstáculos estáticos.
    Observación única con el estado de ambas serpientes.
    Acciones: MultiDiscrete([3, 3]) -> [accion_snake_0, accion_snake_1],
    donde 0=izquierda, 1=recto, 2=derecha.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 8}

    def __init__(
        self,
        rows=10,
        cols=10,
        cell_size=32,
        max_steps=1000,
        periodic=False,
        render_mode=None,
    ):
        super().__init__()

        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode no soportado: {render_mode}")
        if rows < 3 or cols < 3:
            raise ValueError("rows y cols deben ser al menos 3 para un spawn simétrico.")
        if max_steps < 1:
            raise ValueError("max_steps debe ser mayor o igual a 1.")
        if cell_size < 1:
            raise ValueError("cell_size debe ser mayor o igual a 1.")

        self.rows = int(rows)
        self.cols = int(cols)
        self.total_cells = self.rows * self.cols
        self.cell_size = int(cell_size)
        self.window_size = (self.cols * self.cell_size, self.rows * self.cell_size)
        self.max_steps = int(max_steps)
        self.periodic = bool(periodic)
        self.render_mode = render_mode

        self.action_space = spaces.MultiDiscrete([3, 3])

        # Direcciones absolutas [fila, columna]: 0=Arriba, 1=Derecha, 2=Abajo, 3=Izquierda
        self._action_to_direction = {
            0: np.array([-1, 0], dtype=np.int32),
            1: np.array([0, 1], dtype=np.int32),
            2: np.array([1, 0], dtype=np.int32),
            3: np.array([0, -1], dtype=np.int32),
        }

        max_dim = max(self.rows, self.cols)
        self.observation_space = spaces.Dict({
            "head_0": spaces.Box(low=0, high=max_dim - 1, shape=(2,), dtype=np.int32),
            "snake_body_0": spaces.Box(
                low=-1, high=max_dim - 1, shape=(self.total_cells, 2), dtype=np.int32
            ),
            "length_0": spaces.Discrete(self.total_cells + 1),
            "direction_0": spaces.Discrete(4),
            "head_1": spaces.Box(low=0, high=max_dim - 1, shape=(2,), dtype=np.int32),
            "snake_body_1": spaces.Box(
                low=-1, high=max_dim - 1, shape=(self.total_cells, 2), dtype=np.int32
            ),
            "length_1": spaces.Discrete(self.total_cells + 1),
            "direction_1": spaces.Discrete(4),
            "fruit": spaces.Box(low=-1, high=max_dim - 1, shape=(2,), dtype=np.int32),
            "height": spaces.Discrete(self.rows + 1),
            "width": spaces.Discrete(self.cols + 1),
            "periodic": spaces.Discrete(2),
        })

        self.window = None
        self.clock = None
        self.font = None

        self.snake_0 = []
        self.snake_1 = []
        self.dir_0 = 0
        self.dir_1 = 2
        self.alive_0 = True
        self.alive_1 = True
        self.scores = [0, 0]
        self.nsteps = 0
        self.fruit_pos = np.array([-1, -1], dtype=np.int32)

    def _wrap_or_check(self, pos):
        if self.periodic:
            return np.array([pos[0] % self.rows, pos[1] % self.cols], dtype=np.int32), True
        if 0 <= pos[0] < self.rows and 0 <= pos[1] < self.cols:
            return pos.astype(np.int32), True
        return pos.astype(np.int32), False

    def _build_symmetric_snakes(self):
        """
        Coloca snake_0 y snake_1 en posiciones simétricas respecto al centro del tablero,
        avanzando en direcciones opuestas sin solaparse.
        """
        r_mid = self.rows // 2
        c_mid = self.cols // 2

        # Simetría central: snake_0 arriba/izquierda avanzando a la Derecha (1),
        # snake_1 abajo/derecha avanzando a la Izquierda (3).
        if self.cols >= 5:
            h0 = np.array([r_mid, max(1, c_mid - 2)], dtype=np.int32)
            d0 = 1  # Derecha
        else:
            h0 = np.array([max(1, r_mid - 2), c_mid], dtype=np.int32)
            d0 = 2  # Abajo

        h1 = np.array([self.rows - 1 - h0[0], self.cols - 1 - h0[1]], dtype=np.int32)
        d1 = (d0 + 2) % 4  # Dirección exactamente opuesta

        vec0 = self._action_to_direction[d0]
        vec1 = self._action_to_direction[d1]

        # Longitud inicial de 2 segmentos para mantener simetría limpia sin tocarse
        s0 = [h0, (h0 - vec0) % [self.rows, self.cols] if self.periodic else h0 - vec0, (h0 - 2*vec0) % [self.rows, self.cols] if self.periodic else h0 - 2*vec0]
        s1 = [h1, (h1 - vec1) % [self.rows, self.cols] if self.periodic else h1 - vec1, (h1 - 2*vec1) % [self.rows, self.cols] if self.periodic else h1 - 2*vec1]

        # Validar que los segmentos estén dentro de límites si no es periódico
        if not self.periodic:
            for seg in s0 + s1:
                if not (0 <= seg[0] < self.rows and 0 <= seg[1] < self.cols):
                    # Fallback simétrico con 1 segmento si el tablero es muy estrecho
                    return [h0], d0, [h1], d1

        # Verificar que no haya celdas repetidas entre ambas serpientes
        coords = [(int(p[0]), int(p[1])) for p in s0 + s1]
        if len(set(coords)) < len(coords):
            return [h0], d0, [h1], d1

        return s0, d0, s1, d1

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.snake_0, self.dir_0, self.snake_1, self.dir_1 = self._build_symmetric_snakes()
        self.alive_0 = True
        self.alive_1 = True
        self.scores = [0, 0]
        self.nsteps = 0

        self._place_fruit()

        if self.render_mode == "human":
            self._render_frame()

        return self._get_obs(), {"scores": list(self.scores)}

    def _body_to_array(self, snake, alive):
        arr = np.full((self.total_cells, 2), -1, dtype=np.int32)
        if not alive or not snake:
            return arr
        for i, seg in enumerate(snake):
            arr[i] = seg
        return arr

    def _get_obs(self):
        head_0 = self.snake_0[0].copy() if self.alive_0 and self.snake_0 else np.array([-1, -1], dtype=np.int32)
        head_1 = self.snake_1[0].copy() if self.alive_1 and self.snake_1 else np.array([-1, -1], dtype=np.int32)

        return {
            "head_0": head_0,
            "snake_body_0": self._body_to_array(self.snake_0, self.alive_0),
            "length_0": int(len(self.snake_0)) if self.alive_0 else 0,
            "direction_0": int(self.dir_0),
            "head_1": head_1,
            "snake_body_1": self._body_to_array(self.snake_1, self.alive_1),
            "length_1": int(len(self.snake_1)) if self.alive_1 else 0,
            "direction_1": int(self.dir_1),
            "fruit": self.fruit_pos.copy(),
            "height": int(self.rows),
            "width": int(self.cols),
            "periodic": int(self.periodic),
        }

    def _place_fruit(self):
        occupied = set()
        if self.alive_0:
            occupied.update((int(p[0]), int(p[1])) for p in self.snake_0)
        if self.alive_1:
            occupied.update((int(p[0]), int(p[1])) for p in self.snake_1)

        empty_cells = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in occupied
        ]

        if empty_cells:
            idx = int(self.np_random.integers(0, len(empty_cells)))
            self.fruit_pos = np.array(empty_cells[idx], dtype=np.int32)
        else:
            self.fruit_pos = np.array([-1, -1], dtype=np.int32)

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Acción inválida: {action}")

        self.nsteps += 1
        truncated = self.nsteps >= self.max_steps

        a0, a1 = int(action[0]), int(action[1])
        r0, r1 = 0.0, 0.0

        # Calcular próximas cabezas para serpientes vivas
        next_head_0, valid_bounds_0 = (None, False)
        if self.alive_0:
            self.dir_0 = (self.dir_0 + a0 - 1) % 4
            next_head_0, valid_bounds_0 = self._wrap_or_check(
                self.snake_0[0] + self._action_to_direction[self.dir_0]
            )

        next_head_1, valid_bounds_1 = (None, False)
        if self.alive_1:
            self.dir_1 = (self.dir_1 + a1 - 1) % 4
            next_head_1, valid_bounds_1 = self._wrap_or_check(
                self.snake_1[0] + self._action_to_direction[self.dir_1]
            )

        eat_0 = bool(self.alive_0 and valid_bounds_0 and np.array_equal(next_head_0, self.fruit_pos))
        eat_1 = bool(self.alive_1 and valid_bounds_1 and np.array_equal(next_head_1, self.fruit_pos))

        # Cuerpos relevantes para colisiones (si no comen, su última cola se libera)
        body_0_check = set()
        if self.alive_0:
            segs = self.snake_0 if eat_0 else self.snake_0[:-1]
            body_0_check = {(int(p[0]), int(p[1])) for p in segs}

        body_1_check = set()
        if self.alive_1:
            segs = self.snake_1 if eat_1 else self.snake_1[:-1]
            body_1_check = {(int(p[0]), int(p[1])) for p in segs}

        dead_0 = False
        dead_1 = False

        if self.alive_0:
            c0 = (int(next_head_0[0]), int(next_head_0[1]))
            if not valid_bounds_0 or c0 in body_0_check or c0 in body_1_check:
                dead_0 = True

        if self.alive_1:
            c1 = (int(next_head_1[0]), int(next_head_1[1]))
            if not valid_bounds_1 or c1 in body_1_check or c1 in body_0_check:
                dead_1 = True

        # Colisión frontal (misma celda destino)
        if self.alive_0 and self.alive_1 and valid_bounds_0 and valid_bounds_1:
            if tuple(next_head_0) == tuple(next_head_1):
                if len(self.snake_0) > len(self.snake_1):
                    dead_1 = True
                elif len(self.snake_1) > len(self.snake_0):
                    dead_0 = True
                else:
                    dead_0 = True
                    dead_1 = True

        if dead_0:
            self.alive_0 = False
        if dead_1:
            self.alive_1 = False

        # Avanzar serpientes vivas
        fruit_eaten = False
        if self.alive_0:
            self.snake_0.insert(0, next_head_0)
            if eat_0:
                self.scores[0] += 1
                fruit_eaten = True
            else:
                self.snake_0.pop()

        if self.alive_1:
            self.snake_1.insert(0, next_head_1)
            if eat_1:
                self.scores[1] += 1
                fruit_eaten = True
            else:
                self.snake_1.pop()

        # Si queda una sola serpiente viva y la otra murió este paso, bonus por victoria
        if self.alive_0 and not self.alive_1 and dead_1:
            r0 += 100.0
            r1 -= 100.0
        elif self.alive_1 and not self.alive_0 and dead_0:
            r1 += 100.0
            r0 -= 100.0
        elif dead_0 and dead_1 and self.scores[0] > self.scores[1]:
            r0 += 100.0
            r1 -= 100.0
        elif dead_0 and dead_1 and self.scores[1] > self.scores[0]:
            r1 += 100.0
            r0 -= 100.0
        elif dead_0 and dead_1 and self.scores[0] == self.scores[1]:
            r0 -= 100.0
            r1 -= 100.0


        if fruit_eaten:
            self._place_fruit()

        terminated = (not self.alive_0) or (not self.alive_1) or (
            len(self.snake_0) + len(self.snake_1) >= self.total_cells
        )

        if self.render_mode == "human":
            self._render_frame()

        # Recompensa escalar para gym.Env (diferencia entre agentes);
        # el detalle por agente va en `info`.
        reward = float(r0 - r1)
        info = {
            "scores": list(self.scores),
            "rewards": [float(r0), float(r1)],
            "alive": [self.alive_0, self.alive_1],
        }
        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()
        return None

    def _render_frame(self):
        if self.window is None:
            pygame.init()
            pygame.font.init()
            if self.render_mode == "human":
                pygame.display.init()
                self.window = pygame.display.set_mode(self.window_size)
                pygame.display.set_caption("TwoSnakeGymEnv")
                self.clock = pygame.time.Clock()
            else:
                self.window = True
            self.font = pygame.font.SysFont(None, 24)

        canvas = pygame.Surface(self.window_size)
        canvas.fill((30, 30, 30))

        # Fruta
        if self.fruit_pos[0] != -1:
            fruit_rect = pygame.Rect(
                self.fruit_pos[1] * self.cell_size,
                self.fruit_pos[0] * self.cell_size,
                self.cell_size,
                self.cell_size,
            )
            pygame.draw.rect(canvas, (231, 76, 60), fruit_rect, border_radius=4)

        # Serpiente 0 (verde)
        if self.alive_0:
            for i, segment in enumerate(self.snake_0):
                rect = pygame.Rect(
                    segment[1] * self.cell_size,
                    segment[0] * self.cell_size,
                    self.cell_size,
                    self.cell_size,
                )
                color = (46, 204, 113) if i == 0 else (39, 174, 96)
                pygame.draw.rect(canvas, color, rect, border_radius=2)

        # Serpiente 1 (azul)
        if self.alive_1:
            for i, segment in enumerate(self.snake_1):
                rect = pygame.Rect(
                    segment[1] * self.cell_size,
                    segment[0] * self.cell_size,
                    self.cell_size,
                    self.cell_size,
                )
                color = (52, 152, 219) if i == 0 else (41, 128, 185)
                pygame.draw.rect(canvas, color, rect, border_radius=2)

        # Rejilla
        for r in range(self.rows + 1):
            pygame.draw.line(
                canvas, (50, 50, 50), (0, r * self.cell_size), (self.window_size[0], r * self.cell_size)
            )
        for c in range(self.cols + 1):
            pygame.draw.line(
                canvas, (50, 50, 50), (c * self.cell_size, 0), (c * self.cell_size, self.window_size[1])
            )

        # Marcadores
        score_surface = self.font.render(
            f"P0: {self.scores[0]} | P1: {self.scores[1]}", True, (240, 240, 240)
        )
        canvas.blit(score_surface, (10, 10))

        if self.render_mode == "human":
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()
                    return None
            self.window.blit(canvas, (0, 0))
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
            return None

        return np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))

    def close(self):
        if self.window is not None:
            if pygame.display.get_init():
                pygame.display.quit()
            pygame.quit()
            self.window = None
            self.clock = None
            self.font = None
            
            
            
def render_snake_simulation_2snakes(env, agent_0, agent_1):
    steps_played = 0
    frames = []
    obs, info = env.reset()
    frames.append(env.render())
    done = False

    while not done:
        # Acción aleatoria válida
        action = (agent_0(obs, 0), agent_1(obs, 1))
        obs, reward, terminated, truncated, info = env.step(action)
        frames.append(env.render())
        done = terminated or truncated

    env.close()

    steps_played = env.nsteps
    print(f"I played {steps_played} steps.")

    # Generar animación HTML5
    fig, ax = plt.subplots(figsize=(6, 6))
    plt.axis('off')
    patch = ax.imshow(frames[0])

    def animate(i):
        patch.set_data(frames[i])

    anim = animation.FuncAnimation(fig, animate, frames=len(frames), interval=100)
    plt.close()

    return HTML(anim.to_html5_video())
