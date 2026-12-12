import argparse
import os
import sys
import time

import numpy as np
import torch
from torch.distributions import Categorical

HERE = os.path.dirname(os.path.abspath(__file__))   # .../practica2_rl/ejercicio_ac
ROOT = os.path.dirname(HERE)                         # .../practica2_rl
RESULTS_DIR = os.path.join(ROOT, "results")
CHECKPOINT_DIR = os.path.join(HERE, "checkpoints")
sys.path.insert(0, ROOT)                             # atari_utils.py está en la raíz (compartido con DQN)
from atari_utils import NatureCNN, make_pong_env

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensor(obs):
    """Observación (4, 84, 84) uint8 -> tensor (1, 4, 84, 84) en la GPU. NatureCNN ya divide entre 255."""
    return torch.as_tensor(np.asarray(obs), device=device).unsqueeze(0)


def save_results(history, algo, seed, eval_returns=None, eval_returns_sample=None):
    """Guarda results/{algo}_pong_{seed}.npz con el mismo formato que DQN (returns, steps, eval_returns)."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{algo}_pong_{seed}.npz")
    data = {"returns": np.array(history["returns"], dtype=np.float32),
            "steps": np.array(history["steps"], dtype=np.int64)}
    if eval_returns is not None:
        data["eval_returns"] = eval_returns
    if eval_returns_sample is not None:
        data["eval_returns_sample"] = eval_returns_sample
    np.savez(path, **data)
    return path


def checkpoint_path(algo, seed):
    return os.path.join(CHECKPOINT_DIR, f"{algo}_pong_{seed}.pt")


def save_checkpoint(algo, seed, step, policy, value_net, opt_policy, opt_value, history):
    """Guarda todo lo necesario para reanudar (redes, optimizadores, paso, historial) y los resultados parciales."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    path = checkpoint_path(algo, seed)
    state = {"step": step,
             "policy": policy.state_dict(), "value": value_net.state_dict(),
             "opt_policy": opt_policy.state_dict(), "opt_value": opt_value.state_dict(),
             "history": history}
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)   # escritura atómica: nunca queda un checkpoint a medias
    save_results(history, algo, seed)
    print(f"  checkpoint en el paso {step} -> {path}", flush=True)

def train(env, policy, value_net, opt_policy, opt_value, max_steps, gamma=0.99, seed=0,
          algo="actor_critic_nogt", checkpoint_every=50_000, start_step=0, history=None, log_every=10):
    """One-step Actor-Critic (S&B p. 332) sin gamma^t (I = 1). Reanuda desde start_step si se le pasa."""
    history = history if history is not None else {"returns": [], "steps": []}
    total_steps = start_step
    episode = len(history["returns"])
    t0 = time.time()

    while total_steps < max_steps:
        state, _ = env.reset(seed=seed if episode == 0 else None)
        ep_return, done = 0.0, False
        while not done:
            # A ~ pi(.|S, theta)
            state_t = to_tensor(state)
            dist = Categorical(logits=policy(state_t))
            action = dist.sample()
            log_prob = dist.log_prob(action)
            # Take A, observe S', R
            next_state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated
            total_steps += 1
            ep_return += reward

            # delta <- R + gamma * v(S', w) - v(S, w)   (v(S', w) = 0 si S' es terminal)
            value = value_net(state_t).squeeze()
            with torch.no_grad():
                target = reward + gamma * value_net(to_tensor(next_state)).squeeze() * (1.0 - float(terminated))
            delta = target - value

            # Crítico: w <- w + alpha^w * delta * grad v(S, w)
            value_loss = 0.5 * delta ** 2
            opt_value.zero_grad()
            value_loss.backward()
            opt_value.step()

            # Actor: theta <- theta + alpha^theta * delta * grad ln pi(A|S, theta)
            policy_loss = -(delta.detach() * log_prob).sum()
            opt_policy.zero_grad()
            policy_loss.backward()
            opt_policy.step()

            state = next_state   # S <- S'

            if total_steps % checkpoint_every == 0:
                save_checkpoint(algo, seed, total_steps, policy, value_net, opt_policy, opt_value, history)

        # Fin de la partida
        episode += 1
        history["returns"].append(ep_return)
        history["steps"].append(total_steps)
        if episode % log_every == 0:
            mean_last = np.mean(history["returns"][-log_every:])
            speed = (total_steps - start_step) / (time.time() - t0)
            print(f"Partida {episode:4d} | pasos {total_steps:7d} | media últimas {log_every}: {mean_last:6.1f} "
                  f"| {speed:.0f} pasos/s", flush=True)

    return history

def evaluate(env, policy, n_episodes=5, seed=10_000, greedy=True):
    """Juega n_episodes sin azar (acción favorita, como la evaluación greedy de DQN) o con azar."""
    returns = []
    for i in range(n_episodes):
        state, _ = env.reset(seed=seed + i)
        done, total = False, 0.0
        while not done:
            with torch.no_grad():
                logits = policy(to_tensor(state))
                if greedy:
                    action = logits.argmax(dim=1).item()
                else:
                    action = Categorical(logits=logits).sample().item()
            state, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        returns.append(total)
    return np.array(returns, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=500_000, help="mismo presupuesto que DQN en Pong")
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam, igual para actor y crítico (DQN usó 1e-4)")
    parser.add_argument("--checkpoint-every", type=int, default=50_000)
    parser.add_argument("--resume", action="store_true", help="continuar desde el último checkpoint")
    args = parser.parse_args()
    algo = "actor_critic_nogt"

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    env = make_pong_env(seed=args.seed)
    policy = NatureCNN(env.action_space.n).to(device)   # actor: un logit por acción (6)
    value_net = NatureCNN(1).to(device)                 # crítico: un valor por estado
    opt_policy = torch.optim.Adam(policy.parameters(), lr=args.lr)
    opt_value = torch.optim.Adam(value_net.parameters(), lr=args.lr)

    start_step, history = 0, None
    if args.resume:
        ck = torch.load(checkpoint_path(algo, args.seed), weights_only=False)
        policy.load_state_dict(ck["policy"])
        value_net.load_state_dict(ck["value"])
        opt_policy.load_state_dict(ck["opt_policy"])
        opt_value.load_state_dict(ck["opt_value"])
        start_step, history = ck["step"], ck["history"]
        print(f"Reanudando desde el paso {start_step} ({len(history['returns'])} partidas jugadas)")

    t0 = time.time()
    history = train(env, policy, value_net, opt_policy, opt_value, max_steps=args.steps, seed=args.seed,
                    algo=algo, checkpoint_every=args.checkpoint_every, start_step=start_step, history=history)
    print(f"Entrenamiento terminado en {(time.time() - t0) / 3600:.1f} h")

    eval_returns = evaluate(make_pong_env(), policy, seed=10_000 + args.seed)
    eval_returns_sample = evaluate(make_pong_env(), policy, seed=10_000 + args.seed, greedy=False)
    path = save_results(history, algo, args.seed, eval_returns, eval_returns_sample)
    torch.save({"policy": policy.state_dict(), "value": value_net.state_dict()},
               os.path.join(CHECKPOINT_DIR, f"{algo}_pong_{args.seed}_final.pt"))
    print(f"Evaluación sin azar (5 partidas): {eval_returns.mean():+.1f} ± {eval_returns.std():.1f} {eval_returns}")
    print(f"Evaluación con azar (5 partidas): {eval_returns_sample.mean():+.1f} ± {eval_returns_sample.std():.1f} "
          f"{eval_returns_sample} | guardado en {path}")


if __name__ == "__main__":
    main()