"""
DQN y Double DQN 

"""

import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Red Q para entornos con observación vectorial (Cart Pole, Lunar Lander) -> MLP
class QNetwork(nn.Module):
    """MLP que recibe un estado s y devuelve Q(s, a) para todas las acciones a la vez."""

    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),  # una salida por acción, sin activación
        )

    def forward(self, x):
        # x: (B, obs_dim) -> (B, n_actions)
        return self.net(x)


# Memoria de repetición D (buffer circular)
class ReplayBuffer:
    """Guarda transiciones (s, a, r, s', d) y devuelve minibatches aleatorios uniformes.

    Los arrays se reservan de antemano. Cuando el buffer se llena, se
    sobrescriben las transiciones más antiguas (buffer circular).
    obs_dtype permite guardar Pong en uint8 para ahorrar memoria.
    """

    def __init__(self, capacity, obs_shape, obs_dtype=np.float32):
        self.capacity = capacity
        self.states = np.zeros((capacity, *obs_shape), dtype=obs_dtype)
        self.next_states = np.zeros((capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.pos = 0   # dónde se escribirá la siguiente transición
        self.size = 0  # cuántas transiciones válidas hay

    def push(self, s, a, r, s2, terminated):
        self.states[self.pos] = s
        self.actions[self.pos] = a
        self.rewards[self.pos] = r
        self.next_states[self.pos] = s2
        self.terminated[self.pos] = terminated  # d: SOLO terminated, nunca truncated
        self.pos = (self.pos + 1) % self.capacity  # vuelve al principio al llenarse
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device=device):
        idx = np.random.randint(0, self.size, size=batch_size)  # muestreo uniforme
        # Los estados se pasan a float32: si se guardaron en uint8 (Pong), la CNN divide entre 255.
        s = torch.as_tensor(self.states[idx], device=device).float()
        a = torch.as_tensor(self.actions[idx], device=device)        # int64, lo exige gather
        r = torch.as_tensor(self.rewards[idx], device=device)
        s2 = torch.as_tensor(self.next_states[idx], device=device).float()
        d = torch.as_tensor(self.terminated[idx], device=device)     # float32 para hacer (1 - d)
        return s, a, r, s2, d

    def __len__(self):
        return self.size


class CompactReplayBuffer:
    """Igual que ReplayBuffer (misma interfaz), pero guarda cada observación una sola vez.

    Idea: el s' de una transición es el s de la siguiente. La transición de la
    posición i usa obs[i] como s y obs[i+1] como s'. Así la memoria de las
    observaciones se reduce a la mitad (Pong, 100k: de ~5,6 GB a ~2,8 GB).

    Cuidado al empezar un episodio nuevo: el estado inicial no es el s' de la
    transición anterior. En ese caso se deja esa casilla con el s' antiguo, se
    marca como no válida (no se muestrea) y se escribe en la siguiente.
    Así se conserva el s' correcto también cuando el episodio acabó por truncated.
    """

    def __init__(self, capacity, obs_shape, obs_dtype=np.uint8):
        self.capacity = capacity
        self.obs = np.zeros((capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.valid = np.zeros(capacity, dtype=bool)  # ¿la casilla i es una transición completa?
        self.pos = 0          # casilla donde está (o irá) el s de la siguiente transición
        self.n_valid = 0      # número de transiciones muestreables
        self.high = 0         # casillas ya escritas alguna vez: [0, high)
        self.empty = True

    def _set_valid(self, i, value):
        # Mantiene el contador n_valid sin recorrer todo el array.
        if self.valid[i] != value:
            self.n_valid += 1 if value else -1
            self.valid[i] = value

    def push(self, s, a, r, s2, terminated):
        # Si s no coincide con el último s' guardado, es el inicio de un episodio nuevo:
        # se salta una casilla para no sobrescribir el s' de la última transición.
        if not self.empty and not np.array_equal(self.obs[self.pos], s):
            self._set_valid(self.pos, False)
            self.pos = (self.pos + 1) % self.capacity

        i = self.pos
        nxt = (i + 1) % self.capacity
        self.obs[i] = s
        self.obs[nxt] = s2           # s' queda en la casilla siguiente
        self.actions[i] = a
        self.rewards[i] = r
        self.terminated[i] = terminated  # d: SOLO terminated
        self._set_valid(i, True)
        # La casilla siguiente solo tiene un s' (su transición aún no existe). Si guardaba
        # una transición antigua, su s acaba de sobrescribirse: deja de ser válida.
        self._set_valid(nxt, False)
        self.pos = nxt
        self.high = max(self.high, nxt + 1)
        self.empty = False

    def sample(self, batch_size, device=device):
        # Muestreo uniforme entre las casillas válidas, por rechazo: se sortean índices
        # y se vuelven a sortear los no válidos (son pocos: uno por episodio más la frontera).
        # Solo se sortea en la zona ya escrita, para no perder tiempo con el buffer casi vacío.
        idx = np.random.randint(0, self.high, size=batch_size)
        bad = ~self.valid[idx]
        while bad.any():
            idx[bad] = np.random.randint(0, self.high, size=bad.sum())
            bad = ~self.valid[idx]
        nxt = (idx + 1) % self.capacity
        s = torch.as_tensor(self.obs[idx], device=device).float()
        a = torch.as_tensor(self.actions[idx], device=device)
        r = torch.as_tensor(self.rewards[idx], device=device)
        s2 = torch.as_tensor(self.obs[nxt], device=device).float()
        d = torch.as_tensor(self.terminated[idx], device=device)
        return s, a, r, s2, d

    def __len__(self):
        return self.n_valid


# Exploración
def epsilon_schedule(step, eps_start=1.0, eps_end=0.05, decay_steps=10_000):
    """Decaimiento lineal de eps_start a eps_end en decay_steps pasos; después se queda fijo."""
    fraction = min(1.0, step / decay_steps)
    return eps_start + (eps_end - eps_start) * fraction


def select_action(q_net, s, epsilon, n_actions, device=device):
    """Política epsilon-greedy según Q(s, ·; θ)."""
    if random.random() < epsilon:
        return random.randrange(n_actions)  # explorar
    with torch.no_grad():  # solo elegimos la acción: no hace falta el grafo de gradientes
        s_t = torch.as_tensor(np.asarray(s), device=device).float().unsqueeze(0)  # (1, *obs_shape)
        q_values = q_net(s_t)               # (1, n_actions)
        return int(q_values.argmax(dim=1).item())  # explotar


def compute_targets(batch, q_net, target_net, gamma, double=False):
    """Objetivo y de DQN o de Double DQN para un minibatch.

    DQN:         y = r + γ (1 - d) max_a' Q(s', a'; θ⁻)
    Double DQN:  a* = argmax_a' Q(s', a'; θ)      <- la red online ELIGE la acción
                 y  = r + γ (1 - d) Q(s', a*; θ⁻) <- la red target la EVALÚA

    d es terminated (no truncated): si el episodio se cortó por tiempo, s' no es
    terminal y su valor futuro sí cuenta.

    target(s2) da una tabla de 64 filas (minibatch) por 2 columnas (las Q de cada s´para cada acción)
    .max(dim=1) devuelve el valor máximo de cada fila (mejor acción según la target -> 64 números).
    """
    _, _, r, s2, d = batch  # del mini batch solo hacen falta r, s' y d
    with torch.no_grad():  # el objetivo (y) es una constante: no se deriva a través de él -> queremos mover Q(s,a) hacia y, no y hacia Q(s,a) -> si el gradiente pasara por y la red podria hacer trampa moviendo el objetivo
        if double: # en esta rama solo como se calcula el valor de s´: la online elige la mejor acción en s´y la target dice cuánto vale esa acción
            a_star = q_net(s2).argmax(dim=1, keepdim=True)            # (B, 1)
            q_next = target_net(s2).gather(1, a_star).squeeze(1)      # (B,)
        else:
            q_next = target_net(s2).max(dim=1).values                 # (B,) -> valor de s´= mejor Q según la target
        y = r + gamma * (1.0 - d) * q_next                            # si d = 1, y = r
    return y


def train_step(q_net, target_net, optimizer, batch, gamma, double=False, max_grad_norm=10.0):
    """Un paso de descenso por gradiente sobre (1/B) Σ Huber(y_i - Q(s_i, a_i; θ)). Devuelve la pérdida."""
    s, a = batch[0], batch[1]
    # Q(s, ·; θ) da (B, n_actions); gather se queda con la columna de la acción tomada -> (B,)
    q_sa = q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
    y = compute_targets(batch, q_net, target_net, gamma, double)
    loss = F.smooth_l1_loss(q_sa, y)  # Huber: cuadrática con errores pequeños, lineal con grandes

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q_net.parameters(), max_grad_norm)  # evita pasos enormes
    optimizer.step()
    return loss.item()


def update_target(q_net, target_net, mode="hard", tau=0.005):
    """Actualiza la red target θ⁻.

    hard: θ⁻ ← θ (copia completa; se llama cada C pasos, como en el paper).
    soft: θ⁻ ← τ θ + (1 - τ) θ⁻ (mezcla suave; se llama tras cada paso de entrenamiento).
    """
    if mode == "hard":
        target_net.load_state_dict(q_net.state_dict())
    elif mode == "soft":
        with torch.no_grad():
            for p_target, p in zip(target_net.parameters(), q_net.parameters()):
                p_target.mul_(1.0 - tau).add_(p, alpha=tau)
    else:
        raise ValueError(f"mode debe ser 'hard' o 'soft', no {mode!r}")


# Bucle de entrenamiento, evaluación y resultados
def set_seed(seed):
    """Fija las semillas de Python, NumPy y PyTorch (la del entorno va en env.reset)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def max_q(q_net, s, device=device):
    """max_a Q(s, a; θ) de un solo estado: lo que la red cree que va a ganar desde s."""
    with torch.no_grad():
        s_t = torch.as_tensor(np.asarray(s), device=device).float().unsqueeze(0)
        return q_net(s_t).max().item()


def train_dqn(env, make_qnet, double=False, seed=0, *,
              total_steps=100_000, lr=5e-4, gamma=0.99,
              buffer_size=50_000, batch_size=64, learning_starts=1_000,
              eps_start=1.0, eps_end=0.05, eps_decay_steps=10_000,
              target_update_mode="hard", target_update=500, tau=0.005,
              train_freq=1, buffer_cls=ReplayBuffer, device=device, log_every=20,
              checkpoint_fn=None, checkpoint_every=0, resume=None):
    """Entrena DQN (double=False) o Double DQN (double=True). 

    Devuelve (history, q_net):
      history["returns"]       recompensa total de cada episodio
      history["steps"]         pasos acumulados del entorno al terminar cada episodio
      history["q0"]            max_a Q(s0, a) al empezar cada episodio (lo que la red espera ganar)
      history["disc_returns"]  retorno descontado real de ese episodio, Σ γ^t r_t
      q0 - disc_returns > 0 de forma sistemática = sobreestimación (lo que Double DQN corrige).

    Para entrenamientos largos (Pong):
      checkpoint_fn(state)  se llama cada checkpoint_every pasos con el estado del entrenamiento
                            (step, redes, optimizador e history) para guardarlo.
      resume=state          continúa desde un estado guardado. El buffer NO se guarda (ocupa GB):
                            se vuelve a llenar hasta learning_starts antes de seguir entrenando.
    """
    set_seed(seed)
    n_actions = env.action_space.n

    # θ y θ⁻ ← θ
    q_net = make_qnet().to(device)
    target_net = make_qnet().to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)
    # Memoria D. El tipo de la observación sale del entorno (float32 en Cart Pole, uint8 en Pong).
    buffer = buffer_cls(buffer_size, env.observation_space.shape, env.observation_space.dtype)

    history = {"returns": [], "steps": [], "q0": [], "disc_returns": []}
    start_step = 0
    if resume is not None:
        q_net.load_state_dict(resume["q_net"])
        target_net.load_state_dict(resume["target_net"])
        optimizer.load_state_dict(resume["optimizer"])
        history = {k: list(v) for k, v in resume["history"].items()}
        start_step = resume["step"]
        set_seed(seed + start_step)  # semillas nuevas para no repetir los mismos episodios
        print(f"Reanudando desde el paso {start_step} ({len(history['returns'])} episodios)")

    s, _ = env.reset(seed=seed + start_step)
    env.action_space.seed(seed + start_step)
    ep_return, ep_disc, discount = 0.0, 0.0, 1.0
    q0 = max_q(q_net, s, device)

    for step in range(start_step + 1, total_steps + 1):
        # A ← ε-greedy según Q(S, ·; θ); ejecutar A; observar R, S', d
        epsilon = epsilon_schedule(step, eps_start, eps_end, eps_decay_steps)
        a = select_action(q_net, s, epsilon, n_actions, device)
        s2, r, terminated, truncated, _ = env.step(a)

        # Guardar (S, A, R, S', d) en D con d = terminated; S ← S'
        buffer.push(s, a, r, s2, terminated)
        s = s2
        ep_return += r
        ep_disc += discount * r
        discount *= gamma

        # Minibatch y paso de gradiente (solo cuando D tiene suficientes transiciones)
        if len(buffer) >= learning_starts and step % train_freq == 0:
            batch = buffer.sample(batch_size, device)
            train_step(q_net, target_net, optimizer, batch, gamma, double)
            if target_update_mode == "soft":
                update_target(q_net, target_net, "soft", tau)

        # Cada C pasos: θ⁻ ← θ
        if target_update_mode == "hard" and step % target_update == 0:
            update_target(q_net, target_net, "hard")

        # Fin de episodio: aquí sí cuentan terminated Y truncated (el episodio se acaba igual)
        if terminated or truncated:
            history["returns"].append(ep_return)
            history["steps"].append(step)
            history["q0"].append(q0)
            history["disc_returns"].append(ep_disc)
            n_ep = len(history["returns"])
            if log_every and n_ep % log_every == 0:
                recent = np.mean(history["returns"][-log_every:])
                print(f"paso {step:>8} | episodio {n_ep:>5} | retorno medio (últimos {log_every}) "
                      f"{recent:8.1f} | ε {epsilon:.3f}")
            s, _ = env.reset()
            ep_return, ep_disc, discount = 0.0, 0.0, 1.0
            q0 = max_q(q_net, s, device)

        if checkpoint_fn is not None and checkpoint_every and step % checkpoint_every == 0:
            checkpoint_fn({"step": step, "q_net": q_net.state_dict(), "target_net": target_net.state_dict(),
                           "optimizer": optimizer.state_dict(), "history": history})

    history = {k: np.array(v, dtype=np.float32 if k != "steps" else np.int64) for k, v in history.items()}
    return history, q_net


def evaluate(env, q_net, n_episodes=10, seed=None, device=device):
    """Juega n_episodes con la política greedy (ε = 0). Devuelve el array de retornos."""
    returns = []
    for i in range(n_episodes):
        s, _ = env.reset(seed=None if seed is None else seed + i)
        done, total = False, 0.0
        while not done:
            a = select_action(q_net, s, 0.0, env.action_space.n, device)
            s, r, terminated, truncated, _ = env.step(a)
            total += r
            done = terminated or truncated
        returns.append(total)
    return np.array(returns)


def save_results(history, algo, env_name, seed, results_dir="results"):
    """Guarda results/{algo}_{env}_{seed}.npz con returns y steps (formato compartido)
    más los campos extra (q0, disc_returns), que no molestan a quien solo lea los dos primeros."""
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"{algo}_{env_name}_{seed}.npz")
    np.savez(path, **history)
    return path
