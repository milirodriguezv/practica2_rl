"""
Entrena DQN o Double DQN en Cart Pole o Lunar Lander con varias semillas.

Uso desde la terminal:
    python3 ejercicio_dqn/train_classic.py --env cartpole --algo dqn --seeds 0 1 2
    python3 ejercicio_dqn/train_classic.py --env lunarlander --algo ddqn

Uso desde el notebook:
    from train_classic import run
    history = run("cartpole", "dqn", seed=0)

Por cada semilla guarda:
    results/{algo}_{env}_{seed}.npz (en la raíz)     returns, steps, q0, disc_returns, eval_returns
    ejercicio_dqn/checkpoints/{algo}_{env}_{seed}.pt  pesos finales de la red Q
"""

import argparse
import os
import time

import gymnasium as gym
import numpy as np
import torch

from dqn import QNetwork, evaluate, save_results, train_dqn

# Rutas a partir de la ubicación de este archivo (funciona se lance desde donde se lance).
# results/ está en la raíz del repositorio porque es compartido con la compañera.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS_DIR = os.path.join(ROOT, "results")
CHECKPOINT_DIR = os.path.join(HERE, "checkpoints")

ENV_IDS = {"cartpole": "CartPole-v1", "lunarlander": "LunarLander-v3"}

# Hiperparámetros de partida (CLAUDE.md / PLAN.md, apartado 2.4)
CONFIGS = {
    "cartpole": dict(total_steps=100_000, lr=5e-4, gamma=0.99, buffer_size=50_000, batch_size=64,
                     learning_starts=1_000, eps_start=1.0, eps_end=0.05, eps_decay_steps=10_000,
                     target_update_mode="hard", target_update=500),
    "lunarlander": dict(total_steps=500_000, lr=5e-4, gamma=0.99, buffer_size=100_000, batch_size=64,
                        learning_starts=10_000, eps_start=1.0, eps_end=0.05, eps_decay_steps=100_000,
                        target_update_mode="hard", target_update=1_000),
}


def run(env_name, algo, seed, n_eval=20, log_every=50):
    """Entrena una semilla, evalúa la política greedy y guarda resultados y pesos. Devuelve history."""
    # Con redes tan pequeñas, 1 hilo es ~2 veces más rápido (y permite varios procesos en paralelo).
    # Se restaura al terminar para no dejar el kernel del notebook con 1 hilo.
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _run(env_name, algo, seed, n_eval, log_every)
    finally:
        torch.set_num_threads(prev_threads)


def _run(env_name, algo, seed, n_eval, log_every):
    env = gym.make(ENV_IDS[env_name])  # parámetros por defecto del entorno
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    t0 = time.time()
    history, q_net = train_dqn(env, lambda: QNetwork(obs_dim, n_actions),
                               double=(algo == "ddqn"), seed=seed, log_every=log_every,
                               **CONFIGS[env_name])

    # Evaluación final con la política greedy, en semillas distintas de las de entrenamiento
    history["eval_returns"] = evaluate(gym.make(ENV_IDS[env_name]), q_net,
                                       n_episodes=n_eval, seed=10_000 + seed).astype(np.float32)
    path = save_results(history, algo, env_name, seed, RESULTS_DIR)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    torch.save(q_net.state_dict(), os.path.join(CHECKPOINT_DIR, f"{algo}_{env_name}_{seed}.pt"))

    ev = history["eval_returns"]
    print(f"[{algo} {env_name} semilla {seed}] {time.time() - t0:.0f} s | "
          f"evaluación greedy: {ev.mean():.1f} ± {ev.std():.1f} | guardado en {path}", flush=True)
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", choices=list(ENV_IDS), required=True)
    parser.add_argument("--algo", choices=["dqn", "ddqn"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    for seed in args.seeds:
        run(args.env, args.algo, seed)
