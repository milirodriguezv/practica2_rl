import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pygame
import random

import matplotlib.pyplot as plt
from IPython.display import HTML
from matplotlib import animation

class SnakeEnv(gym.Env):
    """
    Entorno Snake configurable para dimensiones (rows, cols) o un mapa personalizado.
    En board_map: 1 = obstáculo/pared, 0 = celda libre.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 8}

    def __init__(
        self,
        rows=10,
        cols=10,
        board_map=None,
        cell_size=32,
        max_steps=1000,
        periodic=False,
        render_mode=None,
    ):
        super().__init__()

        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode no soportado: {render_mode}")

        if board_map is not None:
            map_arr = np.asarray(board_map, dtype=np.int32)
            if map_arr.ndim != 2:
                raise ValueError("board_map debe ser un array 2D de forma (rows, cols).")
            if not np.all(np.isin(map_arr, [0, 1])):
                raise ValueError("board_map solo puede contener 1 (obstáculo) y 0 (libre).")
            self.board_map = map_arr.copy()
            self.rows, self.cols = self.board_map.shape
        else:
            if rows < 1 or cols < 1:
                raise ValueError("rows y cols deben ser mayores o iguales a 1.")
            self.rows = int(rows)
            self.cols = int(cols)
            self.board_map = np.zeros((self.rows, self.cols), dtype=np.int32)

        self.free_cells_count = int(np.sum(self.board_map == 0))
        if self.free_cells_count < 4:
            raise ValueError("El mapa debe tener al menos 4 celdas libres (0) para iniciar.")

        self.cell_size = int(cell_size)
        self.window_size = (self.cols * self.cell_size, self.rows * self.cell_size)
        self.score = 0
        self.nsteps = 0
        self.max_steps = int(max_steps)
        self.periodic = bool(periodic)

        # Acciones relativas: 0 = girar izquierda, 1 = seguir recto, 2 = girar derecha
        self.action_space = spaces.Discrete(3)

        # Direcciones absolutas [fila, columna]: 0=Arriba, 1=Derecha, 2=Abajo, 3=Izquierda
        self._action_to_direction = {
            0: np.array([-1, 0], dtype=np.int32),
            1: np.array([0, 1], dtype=np.int32),
            2: np.array([1, 0], dtype=np.int32),
            3: np.array([0, -1], dtype=np.int32),
        }

        max_dim = max(self.rows, self.cols)
        self.observation_space = spaces.Dict({
            "head": spaces.Box(low=0, high=max_dim - 1, shape=(2,), dtype=np.int32),
            "snake_body": spaces.Box(
                low=-1, high=max_dim - 1, shape=(self.free_cells_count, 2), dtype=np.int32
            ),
            "length": spaces.Discrete(self.free_cells_count + 1),
            "fruit": spaces.Box(low=-1, high=max_dim - 1, shape=(2,), dtype=np.int32),
            "direction": spaces.Discrete(4),
            "height": spaces.Discrete(self.rows + 1),
            "width": spaces.Discrete(self.cols + 1),
            "periodic": spaces.Discrete(2),
            "board_map": spaces.Box(low=0, high=1, shape=(self.rows, self.cols), dtype=np.int32),
        })

        self.render_mode = render_mode
        self.window = None
        self.clock = None
        self.font = None

    def _is_valid_spawn(self, head, direction):
        vec = self._action_to_direction[direction]
        body = head - vec
        tail = head - 2 * vec
        front = head + vec

        coords = [head, body, tail, front]
        if self.periodic:
            coords = [
                np.array([p[0] % self.rows, p[1] % self.cols], dtype=np.int32)
                for p in coords
            ]
        else:
            if any(not (0 <= p[0] < self.rows and 0 <= p[1] < self.cols) for p in coords):
                return None

        if len({tuple(p) for p in coords}) < 4:
            return None

        if not all(self.board_map[p[0], p[1]] == 0 for p in coords):
            return None

        return [coords[0], coords[1], coords[2]]

    def _find_valid_spawns(self):
        valid_spawns = []
        for r in range(self.rows):
            for c in range(self.cols):
                if self.board_map[r, c] != 0:
                    continue
                head = np.array([r, c], dtype=np.int32)
                for direction in self._action_to_direction:
                    snake = self._is_valid_spawn(head, direction)
                    if snake is not None:
                        valid_spawns.append((snake, direction))
        return valid_spawns

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        default_head = np.array([self.rows // 2, self.cols // 2], dtype=np.int32)
        default_dir = 0  # Arriba
        default_snake = self._is_valid_spawn(default_head, default_dir)

        if default_snake is not None:
            self.snake = default_snake
            self.current_direction = default_dir
        else:
            valid_spawns = self._find_valid_spawns()
            if not valid_spawns:
                raise ValueError("No hay ningún espacio libre válido para colocar la serpiente inicial.")
            idx = int(self.np_random.integers(0, len(valid_spawns)))
            self.snake, self.current_direction = valid_spawns[idx]

        self._place_fruit()
        self.score = 0
        self.nsteps = 0

        if self.render_mode == "human":
            self._render_frame()

        return self._get_obs(), {}

    def _get_obs(self):
        body_array = np.full((self.free_cells_count, 2), -1, dtype=np.int32)
        for i, seg in enumerate(self.snake):
            body_array[i] = seg

        return {
            "head": self.snake[0].copy(),
            "snake_body": body_array,
            "length": int(len(self.snake)),
            "fruit": self.fruit_pos.copy(),
            "direction": int(self.current_direction),
            "height": int(self.rows),
            "width": int(self.cols),
            "periodic": int(self.periodic),
            "board_map": self.board_map.copy(),
        }

    def _place_fruit(self):
        snake_positions = {tuple(p) for p in self.snake}
        empty_cells = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if self.board_map[r, c] == 0 and (r, c) not in snake_positions
        ]

        if empty_cells:
            idx = int(self.np_random.integers(0, len(empty_cells)))
            self.fruit_pos = np.array(empty_cells[idx], dtype=np.int32)
        else:
            self.fruit_pos = np.array([-1, -1], dtype=np.int32)

    def step(self, action):
        self.nsteps += 1
        truncated = self.nsteps >= self.max_steps

        self.current_direction = (self.current_direction + int(action) - 1) % 4
        direction_vec = self._action_to_direction[self.current_direction]
        new_head = self.snake[0] + direction_vec

        # 1. Bordes del tablero
        if self.periodic:
            new_head[0] %= self.rows
            new_head[1] %= self.cols
        elif not (0 <= new_head[0] < self.rows and 0 <= new_head[1] < self.cols):
            return self._get_obs(), -10.0, True, truncated, {"score": self.score}

        # 2. Obstáculos del mapa (1 = pared/obstáculo)
        if self.board_map[new_head[0], new_head[1]] == 1:
            return self._get_obs(), -10.0, True, truncated, {"score": self.score}

        # 3. Fruta y colisión con el propio cuerpo
        will_eat = np.array_equal(new_head, self.fruit_pos)
        body_to_check = self.snake if will_eat else self.snake[:-1]
        if tuple(new_head) in {tuple(p) for p in body_to_check}:
            return self._get_obs(), -10.0, True, truncated, {"score": self.score}

        self.snake.insert(0, new_head)

        terminated = False
        if will_eat:
            reward = 10.0
            self.score += 1
            if len(self.snake) == self.free_cells_count:
                reward = 50.0
                terminated = True
                self.fruit_pos = np.array([-1, -1], dtype=np.int32)
            else:
                self._place_fruit()
        else:
            reward = -0.1
            self.snake.pop()
            if len(self.snake) == self.free_cells_count:
                reward = 50.0
                terminated = True

        if self.render_mode == "human":
            self._render_frame()

        return self._get_obs(), reward, terminated, truncated, {"score": self.score}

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
                pygame.display.set_caption("SnakeEnv")
                self.clock = pygame.time.Clock()
            else:
                self.window = pygame.Surface(self.window_size)
            self.font = pygame.font.SysFont(None, 24)

        canvas = pygame.Surface(self.window_size)
        canvas.fill((30, 30, 30))

        # 1. Obstáculos / paredes (1 en board_map)
        for r in range(self.rows):
            for c in range(self.cols):
                if self.board_map[r, c] == 1:
                    wall_rect = pygame.Rect(
                        c * self.cell_size,
                        r * self.cell_size,
                        self.cell_size,
                        self.cell_size,
                    )
                    pygame.draw.rect(canvas, (100, 110, 120), wall_rect)

        # 2. Fruta
        if self.fruit_pos[0] != -1:
            fruit_rect = pygame.Rect(
                self.fruit_pos[1] * self.cell_size,
                self.fruit_pos[0] * self.cell_size,
                self.cell_size,
                self.cell_size,
            )
            pygame.draw.rect(canvas, (231, 76, 60), fruit_rect, border_radius=4)

        # 3. Serpiente
        for i, segment in enumerate(self.snake):
            seg_rect = pygame.Rect(
                segment[1] * self.cell_size,
                segment[0] * self.cell_size,
                self.cell_size,
                self.cell_size,
            )
            color = (46, 204, 113) if i == 0 else (39, 174, 96)
            pygame.draw.rect(canvas, color, seg_rect, border_radius=2)

        # 4. Rejilla
        for r in range(self.rows + 1):
            pygame.draw.line(
                canvas, (50, 50, 50), (0, r * self.cell_size), (self.window_size[0], r * self.cell_size)
            )
        for c in range(self.cols + 1):
            pygame.draw.line(
                canvas, (50, 50, 50), (c * self.cell_size, 0), (c * self.cell_size, self.window_size[1])
            )

        # 5. Puntuación
        score_surface = self.font.render(f"Score: {self.score}", True, (240, 240, 240))
        canvas.blit(score_surface, (10, 10))

        if self.render_mode == "human":
            pygame.event.pump()
            self.window.blit(canvas, (0, 0))
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
            self.window = None

def render_snake_simulation(env, agent):
    steps_played = 0
    frames = []
    obs, info = env.reset()
    frames.append(env.render())
    done = False

    while not done:
        action = agent(obs)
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
    
