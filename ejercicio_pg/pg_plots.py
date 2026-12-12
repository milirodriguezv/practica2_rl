"""
Gráficas y tabla de REINFORCE (y su comparación con DQN) para el notebook y la memoria.

Lee results/{algo}_{env}_{seed}.npz, el mismo formato que DQN, y reutiliza las funciones
auxiliares y el estilo de ejercicio_dqn/dqn_plots.py (sin modificar ese archivo).

- plot_curves:   retorno de entrenamiento frente a pasos (media ± desviación entre semillas).
- summary_table: tabla Markdown con el entrenamiento final y las dos evaluaciones (sin azar y con azar).

Convención de las gráficas: el color indica el algoritmo; la línea discontinua indica la versión
del libro, con el factor gamma^t en la pérdida. La línea continua de REINFORCE es la versión sin gamma^t.
"""

import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "ejercicio_dqn"))
from dqn_plots import _grid, _label_ends, _on_grid  # mismas funciones (y estilo) que las gráficas de DQN

RESULTS_DIR = os.path.join(ROOT, "results")

# Mismos colores que DQN para DQN y Double DQN; REINFORCE usa los dos siguientes de la misma paleta.
COLORS = {"dqn": "#257de0", "ddqn": "#f47230", "reinforce": "#00b894", "reinforce_baseline": "#f2a600"}
LABELS = {"dqn": "DQN", "ddqn": "Double DQN", "reinforce": "REINFORCE", "reinforce_baseline": "REINFORCE + baseline"}
ENV_TITLES = {"cartpole": "Cart Pole", "lunarlander": "Lunar Lander", "lunarlander_cont": "Lunar Lander continuo"}
SOLVED = {"cartpole": 500, "lunarlander": 200, "lunarlander_cont": 200}


def load_runs(algo, env_name, results_dir=RESULTS_DIR):
    """Como load_runs de dqn_plots, pero solo acepta {algo}_{env}_{número}.npz.
    Hace falta porque 'reinforce_lunarlander_*' también encajaría con 'reinforce_lunarlander_cont_0'."""
    runs = []
    prefix = f"{algo}_{env_name}_"
    for path in sorted(glob.glob(os.path.join(results_dir, prefix + "*.npz"))):
        if os.path.basename(path)[len(prefix):-len(".npz")].isdigit():
            with np.load(path) as data:
                runs.append({k: data[k] for k in data.files})
    return runs


def _base(algo):
    """'reinforce_baseline_nogt' -> 'reinforce_baseline' (el color depende solo del algoritmo)."""
    return algo[:-len("_nogt")] if algo.endswith("_nogt") else algo


def _uses_gamma_t(algo):
    return algo.startswith("reinforce") and not algo.endswith("_nogt")


def _label(algo):
    return LABELS[_base(algo)] + (" (con γᵗ)" if _uses_gamma_t(algo) else "")


def plot_curves(envs, algos, window=50, width=3.4, results_dir=RESULTS_DIR, save_path=None):
    """Una gráfica por entorno: retorno de entrenamiento (media móvil) frente a pasos.
    Línea = media entre semillas; banda = ± 1 desviación típica entre semillas.
    width: anchura de cada gráfica en pulgadas (más ancha si las etiquetas son largas)."""
    fig, axes = plt.subplots(1, len(envs), figsize=(width * len(envs), 2.6), squeeze=False)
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
    fig.legend(list(legend.values()), list(legend.keys()), loc="lower center", ncol=min(len(legend), 4),
               frameon=False, bbox_to_anchor=(0.5, 1.0))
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
            ev = np.concatenate([r["eval_returns"] for r in runs])
            sample = "—"
            if all("eval_returns_sample" in r for r in runs):
                es = np.concatenate([r["eval_returns_sample"] for r in runs])
                sample = f"{es.mean():.1f} ± {es.std():.1f}"
            lines.append(f"| {ENV_TITLES[env_name]} | {_label(algo)} | {len(runs)} | {tr.mean():.1f} ± {tr.std():.1f} | "
                         f"{ev.mean():.1f} ± {ev.std():.1f} | {sample} |")
    return "\n".join(lines)
