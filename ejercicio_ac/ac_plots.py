"""
Gráficas, tabla y diagnósticos del One-step Actor-Critic (y su comparación con DQN y REINFORCE)
para el notebook y la memoria.

Lee results/{algo}_{env}_{seed}.npz, el mismo formato que DQN y REINFORCE, y reutiliza las funciones
auxiliares y el estilo de ejercicio_dqn/dqn_plots.py y la carga de ejercicio_pg/pg_plots.py
(sin modificar esos archivos).

- plot_curves:          retorno de entrenamiento frente a pasos (media ± desviación entre semillas).
- plot_pong:            Pong: retorno y duración de cada partida (muestra el colapso de la política).
- summary_table:        tabla Markdown con el entrenamiento final y las dos evaluaciones (sin azar y con azar).
- gaussian_diagnostics: dónde acaba μ y cuánto vale σ en las políticas gaussianas entrenadas.
- pong_policy_probs:    probabilidad media de cada acción de la política de Pong entrenada.

Convención de las gráficas: el color indica el algoritmo o la variante; la línea discontinua indica la
versión del libro, con el factor I = gamma^t en la actualización del actor. La continua es sin gamma^t.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "ejercicio_dqn"))
sys.path.insert(0, os.path.join(ROOT, "ejercicio_pg"))
sys.path.insert(0, HERE)
from dqn_plots import _grid, _label_ends, _on_grid  # mismas funciones (y estilo) que las gráficas de DQN
from pg_plots import load_runs  # solo acepta {algo}_{env}_{número}.npz (evita mezclar lunarlander y lunarlander_cont)

RESULTS_DIR = os.path.join(ROOT, "results")
CHECKPOINT_DIR = os.path.join(HERE, "checkpoints")

# DQN y REINFORCE con sus colores de siempre; el Actor-Critic y sus variantes, con colores nuevos.
COLORS = {"dqn": "#257de0", "ddqn": "#f47230", "reinforce": "#00b894", "reinforce_baseline": "#f2a600",
          "actor_critic": "#e0457b", "actor_critic_tanh": "#8c8c8c", "actor_critic_tanh_lr4": "#6c3fc4"}
LABELS = {"dqn": "DQN", "ddqn": "Double DQN", "reinforce": "REINFORCE", "reinforce_baseline": "REINFORCE + baseline",
          "actor_critic": "Actor-Critic", "actor_critic_tanh": "AC, μ con tanh",
          "actor_critic_tanh_lr4": "AC, μ con tanh, actor lento"}
ENV_TITLES = {"lunarlander": "Lunar Lander", "lunarlander_cont": "Lunar Lander continuo",
              "pendulum": "Pendulum", "pong": "Pong"}
SOLVED = {"lunarlander": 200, "lunarlander_cont": 200, "pendulum": None, "pong": None}  # Pendulum no tiene umbral oficial


def _base(algo):
    """'actor_critic_tanh_lr4_nogt' -> 'actor_critic_tanh_lr4' (el color depende solo de la variante)."""
    return algo[:-len("_nogt")] if algo.endswith("_nogt") else algo


def _uses_gamma_t(algo):
    return algo.startswith(("reinforce", "actor_critic")) and not algo.endswith("_nogt")


def _label(algo):
    return LABELS[_base(algo)] + (" (con γᵗ)" if _uses_gamma_t(algo) else "")


def plot_curves(envs, algos, window=50, width=3.6, results_dir=RESULTS_DIR, save_path=None):
    """Una gráfica por entorno: retorno de entrenamiento (media móvil) frente a pasos.
    Línea = media entre semillas; banda = ± 1 desviación típica entre semillas."""
    fig, axes = plt.subplots(1, len(envs), figsize=(width * len(envs), 2.8), squeeze=False)
    legend = {}
    for ax, env_name in zip(axes[0], envs):
        ends, n_seeds = [], set()
        for algo in algos:
            runs = load_runs(algo, env_name, results_dir)
            if not runs:
                continue
            n_seeds.add(len(runs))
            grid = _grid(runs)
            curves = _on_grid(runs, "returns", grid, window)
            mean, std = np.nanmean(curves, axis=0), np.nanstd(curves, axis=0)
            color = COLORS[_base(algo)]
            line, = ax.plot(grid, mean, color=color, ls="--" if _uses_gamma_t(algo) else "-", label=_label(algo))
            ax.fill_between(grid, mean - std, mean + std, color=color, alpha=0.12, lw=0)
            ends.append((grid[-1], mean[-1], _label(algo), color))
            legend.setdefault(_label(algo), line)
        if SOLVED[env_name] is not None:
            ax.axhline(SOLVED[env_name], color="#9c9c9c", ls=":", lw=1)
            ax.text(0.01, SOLVED[env_name], " resuelto", transform=ax.get_yaxis_transform(),
                    va="bottom", fontsize=7, color="#666666")
        seeds = "/".join(str(n) for n in sorted(n_seeds))
        ax.set_title(f"{ENV_TITLES[env_name]} ({seeds} semilla{'s' if seeds != '1' else ''})")
        ax.set_xlabel("pasos del entorno")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        ax.margins(x=0.02)
        _label_ends(ax, ends)
    axes[0][0].set_ylabel("retorno (media móvil)")
    fig.tight_layout()
    fig.legend(list(legend.values()), list(legend.keys()), loc="lower center", ncol=min(len(legend), 3),
               frameon=False, bbox_to_anchor=(0.5, 1.0))
    if save_path:
        fig.savefig(save_path)
    return fig


def plot_pong(algos=("actor_critic_nogt", "dqn", "ddqn"), window=10, results_dir=RESULTS_DIR, save_path=None):
    """Pong (1 semilla). Izquierda: retorno por partida (media móvil). Derecha: duración de cada partida
    en pasos; una política que hace siempre lo mismo da partidas casi idénticas."""
    fig, (ax_r, ax_d) = plt.subplots(1, 2, figsize=(8.4, 2.8))
    ends_r, ends_d = [], []
    for algo in algos:
        runs = load_runs(algo, "pong", results_dir)
        if not runs:
            continue
        run, color = runs[0], COLORS[_base(algo)]
        steps = run["steps"]
        lengths = np.diff(np.concatenate([[0], steps]))
        r = np.convolve(run["returns"], np.ones(window) / window, mode="valid")
        ax_r.plot(steps[window - 1:], r, color=color, label=_label(algo))
        ends_r.append((steps[-1], r[-1], _label(algo), color))
        ax_d.plot(steps, lengths, color=color, lw=0.8, alpha=0.8)
        ends_d.append((steps[-1], np.median(lengths[-20:]), _label(algo), color))
    for ax, ends, ylabel in ((ax_r, ends_r, f"retorno (media de {window} partidas)"),
                             (ax_d, ends_d, "pasos por partida")):
        ax.set_xlabel("pasos del entorno")
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        ax.margins(x=0.02)
        _label_ends(ax, ends)
    ax_r.set_title("Pong: retorno (1 semilla)")
    ax_d.set_title("Pong: duración de cada partida")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig


def summary_table(envs, algos, results_dir=RESULTS_DIR, last_episodes=100):
    """Tabla Markdown: retorno de los últimos episodios de entrenamiento y evaluación final
    sin azar (acción más probable, o la media μ en continuo) y con azar (muestreando de la política).
    Media ± desviación sobre todas las semillas y episodios."""
    lines = [f"| Entorno | Algoritmo | Semillas | Entrenamiento (últimos {last_episodes} ep.) | "
             "Evaluación sin azar | Evaluación con azar |",
             "|---|---|---|---|---|---|"]
    for env_name in envs:
        for algo in algos:
            runs = load_runs(algo, env_name, results_dir)
            if not runs:
                continue
            tr = np.array([r["returns"][-last_episodes:].mean() for r in runs])
            ev = "—"
            if all("eval_returns" in r for r in runs):
                e = np.concatenate([r["eval_returns"] for r in runs])
                ev = f"{e.mean():.1f} ± {e.std():.1f}"
            sample = "—"
            if all("eval_returns_sample" in r for r in runs):
                es = np.concatenate([r["eval_returns_sample"] for r in runs])
                sample = f"{es.mean():.1f} ± {es.std():.1f}"
            lines.append(f"| {ENV_TITLES[env_name]} | {_label(algo)} | {len(runs)} | {tr.mean():.1f} ± {tr.std():.1f} | "
                         f"{ev} | {sample} |")
    return "\n".join(lines)


def gaussian_diagnostics(env_name, algos, seeds=(0, 1, 2), n_episodes=3, seed=100):
    """Tabla Markdown: para cada variante gaussiana, σ final por semilla, el |μ| más grande visto y el
    porcentaje de pasos con μ en el borde o fuera (|μ| ≥ 0,95 · límite), jugando n_episodes sin azar."""
    import actor_critic as acm  # aquí y no arriba: solo hace falta para este diagnóstico
    env = acm.make_env(env_name)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    high = env.action_space.high
    lines = ["| Variante | σ final (s0 / s1 / s2) | mayor \\|μ\\| / límite | pasos con μ en el borde o fuera |",
             "|---|---|---|---|"]
    for algo in algos:
        sigmas, ratios = [], []
        for s in seeds:
            path = os.path.join(CHECKPOINT_DIR, f"{algo}_{env_name}_{s}.pt")
            if not os.path.exists(path):
                continue
            policy = acm.BoundedGaussianPolicy(obs_dim, act_dim, high) if "_tanh" in algo \
                else acm.GaussianPolicy(obs_dim, act_dim)
            policy.load_state_dict(torch.load(path, map_location="cpu"))
            with torch.no_grad():
                _, sigma = policy(torch.zeros(obs_dim))
            sigmas.append(sigma.mean().item())
            for i in range(n_episodes):
                state, _ = env.reset(seed=seed + i)
                done = False
                while not done:
                    with torch.no_grad():
                        mu, _ = policy(torch.as_tensor(state, dtype=torch.float32))
                    ratios.append(np.abs(mu.numpy()) / high)
                    state, _, terminated, truncated, _ = env.step(np.clip(mu.numpy(), -high, high))
                    done = terminated or truncated
        if not sigmas:
            continue
        ratios = np.concatenate(ratios)
        lines.append(f"| {_label(algo)} | {' / '.join(f'{x:.2f}' for x in sigmas)} | {ratios.max():.1f} | "
                     f"{100 * np.mean(ratios >= 0.95):.0f} % |")
    return "\n".join(lines)


def pong_policy_probs(algo="actor_critic_nogt", seed=0, n_steps=500, game_seed=5):
    """Juega n_steps de Pong con la política final (con azar) y devuelve, en Markdown, la probabilidad
    media de cada acción y el rango de valores del crítico."""
    sys.path.insert(0, ROOT)
    from atari_utils import NatureCNN, make_pong_env
    path = os.path.join(CHECKPOINT_DIR, f"{algo}_pong_{seed}_final.pt")
    if not os.path.exists(path):  # si aún no ha terminado, el último checkpoint periódico
        path = os.path.join(CHECKPOINT_DIR, f"{algo}_pong_{seed}.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    env = make_pong_env(seed=game_seed)
    policy, value_net = NatureCNN(env.action_space.n), NatureCNN(1)
    policy.load_state_dict(ck["policy"])
    value_net.load_state_dict(ck["value"])
    rng = np.random.default_rng(game_seed)
    state, _ = env.reset(seed=game_seed)
    probs, values = [], []
    for _ in range(n_steps):
        x = torch.as_tensor(np.asarray(state)).unsqueeze(0)
        with torch.no_grad():
            p = torch.softmax(policy(x), dim=-1)[0].numpy().astype(np.float64)
            values.append(value_net(x).item())
        probs.append(p)
        state, _, terminated, truncated, _ = env.step(int(rng.choice(len(p), p=p / p.sum())))
        if terminated or truncated:
            state, _ = env.reset()
    probs = np.mean(probs, axis=0)
    names = env.unwrapped.get_action_meanings()
    lines = ["| " + " | ".join(names) + " |", "|" + "---|" * len(names),
             "| " + " | ".join(f"{p:.3f}" for p in probs) + " |"]
    return ("\n".join(lines) + f"\n\nValor del crítico en esos {n_steps} pasos: entre {min(values):.2f} y "
            f"{max(values):.2f} (checkpoint: `{os.path.basename(path)}`).")
