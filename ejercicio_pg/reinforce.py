import numpy as np#para calcular medias de retornos...
import torch
import torch.nn as nn
from torch.distributions import Categorical
import gymnasium as gym
import os

device = torch.device("cpu")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS_DIR = os.path.join(ROOT, "results")

"""
La política(decide que hacer en cada estado) es una red neuronal que recibe como entrada el estado del entorno y devuelve un vector de preferencias (una preferencia por cada acción posible).
estado de Cart Pole: [0.02, -0.10, 0.03, 0.20]   (posición, velocidad, ángulo, vel. angular)
        ↓ red
preferencias:        [0.13, -0.05](izquierda, derecha)
        ↓ softmax
probabilidades:      [0.545, 0.455]
"""

class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=128): #obs_dim cuantos numeros tiene el estado, n_actions cuantas acciones posibles hay, hidden cuantas neuronas en la capa intermedia (antes sde los logits)
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),#priemra capa input, output
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)

class ValueNetwork(nn.Module):
    def __init__(self, obs_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential( 
            #esta red devuelve un valor escalar (estimación del retorno esperado) dado un estado
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),#la última capa tiene un solo output en lugar de una por acción, porque devuleve el valor esperado del estado
        )
    def forward(self, x):
        return self.net(x).squeeze(-1) #cambia la forma de salida de (batch, 1) a (batch,) para que sea un vector de valores esperados en lugar de una matriz columna

"""
estado [0.02, -0.10, 0.03, 0.20]  →  red de política  →  [0.13, -0.05]  (preferencia por cada acción)
estado [0.02, -0.10, 0.03, 0.20]  →  red de valor     →  [42.7]         (lo que espera ganar)
"""


def select_action(policy, state):
    """Sortea una acción según pi(·|s, theta). Devuelve (acción, log pi(acción|s))."""
    state_t = torch.as_tensor(state, dtype=torch.float32, device=device)
    logits = policy(state_t)#se le pasa el estado a la red y devuelve un vector de preferencias (logits)
    dist = Categorical(logits=logits)#se aplica la distribución de probabilidad (softmax) para obtener las probabilidades
    action = dist.sample()#con las probabilidades se sortea una acción
    return action.item(), dist.log_prob(action)#devuelve la acción sorteada y el logaritmo de la probabilidad de esa acción (para calcular el gradiente más adelante)

def compute_returns(rewards, gamma):
    """G_t = R_{t+1} + gamma * G_{t+1} (S&B ec. 3.9), del final del episodio hacia atrás."""
    returns = []
    G = 0.0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.append(G)
    returns.reverse()
    return returns    


def train_reinforce(env, policy, max_steps=100000, gamma=0.99, lr=1e-3, seed=0, log_every=50):
    """Entrena la política con REINFORCE (S&B p. 328). Devuelve el historial de retornos."""
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    history = {"returns": [], "steps": []}
    total_steps = 0

    episode = 0
    while total_steps < max_steps:
        #Primero jugar un episodio completo siguiendo pi y apuntar lo que pasa
        state, _ = env.reset(seed=seed if episode == 0 else None)
        log_probs, rewards = [], []
        done = False
        while not done:
            action, log_prob = select_action(policy, state)
            state, reward, terminated, truncated, _ = env.step(action)
            log_probs.append(log_prob)
            rewards.append(reward)
            done = terminated or truncated
        total_steps += len(rewards)
        episode += 1

        #Luego aprender del episodio
        returns = torch.tensor(compute_returns(rewards, gamma), dtype=torch.float32, device=device)
        discounts = gamma ** torch.arange(len(rewards), dtype=torch.float32, device=device)
        log_probs_t = torch.stack(log_probs)
        loss = -(discounts * returns * log_probs_t).sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        #por ultimo apuntary mostrar cómo va
        history["returns"].append(sum(rewards))
        history["steps"].append(total_steps)
        if episode % log_every == 0:
            mean_last = np.mean(history["returns"][-log_every:])
            print(f"Episodio {episode:5d} | pasos {total_steps:7d} | retorno medio (últimos {log_every}) {mean_last:6.1f}")

    return history



def train_reinforce_baseline(env, policy, value_net, max_steps=100_000, gamma=0.99,
                             lr_policy=1e-3, lr_value=1e-3, seed=0, log_every=50):
    """REINFORCE con baseline v(s, w) Devuelve el historial de retornos."""
    opt_policy = torch.optim.Adam(policy.parameters(), lr=lr_policy)
    opt_value = torch.optim.Adam(value_net.parameters(), lr=lr_value)
    history = {"returns": [], "steps": []}
    total_steps = 0
    episode = 0

    while total_steps < max_steps:
        # Jugar un episodio completo siguiendo pi, apuntando también los estados
        state, _ = env.reset(seed=seed if episode == 0 else None)
        states, log_probs, rewards = [], [], []
        done = False
        while not done:
            states.append(state)
            action, log_prob = select_action(policy, state)
            state, reward, terminated, truncated, _ = env.step(action)
            log_probs.append(log_prob)
            rewards.append(reward)
            done = terminated or truncated
        total_steps += len(rewards)
        episode += 1

        # G, gamma^t, ln pi y los estados como tensores
        returns = torch.tensor(compute_returns(rewards, gamma), dtype=torch.float32, device=device)
        discounts = gamma ** torch.arange(len(rewards), dtype=torch.float32, device=device)
        log_probs_t = torch.stack(log_probs)
        states_t = torch.as_tensor(np.array(states), dtype=torch.float32, device=device)

        # delta = G - v(S_t, w): mejor o peor de lo esperado
        values = value_net(states_t)
        delta = returns - values

        # Las dos pérdidas
        value_loss = 0.5 * (delta ** 2).sum()
        policy_loss = -(discounts * delta.detach() * log_probs_t).sum()

        # Actualizar la red de valor (w) y la de política (theta)
        opt_value.zero_grad()
        value_loss.backward()
        opt_value.step()

        opt_policy.zero_grad()
        policy_loss.backward()
        opt_policy.step()

        # Apuntar y mostrar cómo va
        history["returns"].append(sum(rewards))
        history["steps"].append(total_steps)
        if episode % log_every == 0:
            mean_last = np.mean(history["returns"][-log_every:])
            print(f"Episodio {episode:5d} | pasos {total_steps:7d} | retorno medio (últimos {log_every}) {mean_last:6.1f}")

    return history

def evaluate(env, policy, n_episodes=20, seed=10_000):
    """Juega n_episodes eligiendo siempre la acción más probable. Devuelve el array de retornos."""
    returns = []
    for i in range(n_episodes):
        state, _ = env.reset(seed=seed + i)
        done, total = False, 0.0
        while not done:
            with torch.no_grad():
                logits = policy(torch.as_tensor(state, dtype=torch.float32, device=device))
            action = logits.argmax().item()
            state, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        returns.append(total)
    return np.array(returns, dtype=np.float32)


def save_results(history, eval_returns, algo, env_name, seed, results_dir=RESULTS_DIR):
    """Guarda results/{algo}_{env}_{seed}.npz con el mismo formato que DQN."""
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"{algo}_{env_name}_{seed}.npz")
    np.savez(path,
             returns=np.array(history["returns"], dtype=np.float32),
             steps=np.array(history["steps"], dtype=np.int64),
             eval_returns=eval_returns)
    return path



if __name__ == "__main__":
    ALGO = "reinforce_baseline"   # "reinforce" o "reinforce_baseline"
    for seed in [0, 1, 2]:
        torch.manual_seed(seed)
        env = gym.make("CartPole-v1")
        policy = PolicyNetwork(4, 2).to(device)
        if ALGO == "reinforce":
            history = train_reinforce(env, policy, max_steps=100_000, seed=seed)
        else:
            value_net = ValueNetwork(4).to(device)
            history = train_reinforce_baseline(env, policy, value_net, max_steps=100_000, seed=seed)
        eval_returns = evaluate(gym.make("CartPole-v1"), policy, seed=10_000 + seed)
        path = save_results(history, eval_returns, ALGO, "cartpole", seed)
        print(f"[{ALGO} semilla {seed}] evaluación: {eval_returns.mean():.1f} ± {eval_returns.std():.1f} | guardado en {path}")