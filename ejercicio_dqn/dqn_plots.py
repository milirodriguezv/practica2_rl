"""
Gráficas y tabla de DQN frente a Double DQN para el informe.

Lee results/{algo}_{env}_{seed}.npz (formato compartido: returns, steps; más q0,
disc_returns y eval_returns, que solo escribe dqn.py).

- plot_learning_curves: retorno de entrenamiento frente a pasos (media ± desviación entre semillas).
- plot_overestimation:  Q(s0) estimado frente al retorno descontado real (sesgo de sobreestimación).
- summary_table:        evaluación greedy final (tabla en Markdown).
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np

# Paleta validada (azul / naranja; separación suficiente con daltonismo).
# El naranja tiene poco contraste con el blanco: por eso las líneas llevan etiqueta directa además de leyenda.
COLORS = {"dqn": "#257de0", "ddqn": "#f47230"}
LABELS = {"dqn": "DQN", "ddqn": "Double DQN"}
ENV_TITLES = {"cartpole": "Cart Pole", "lunarlander": "Lunar Lander", "pong": "Pong"}
SOLVED = {"cartpole": 500, "lunarlander": 200, "pong": 18}  # umbral de "resuelto"

# results/ está en la raíz del repositorio (compartido), un nivel por encima de esta carpeta.
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333",
    "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load_runs(algo, env_name, results_dir=RESULTS_DIR):
    """Lista de diccionarios (uno por semilla) con los arrays del .npz."""
    runs = []
    for path in sorted(glob.glob(os.path.join(results_dir, f"{algo}_{env_name}_*.npz"))):
        with np.load(path) as data:
            runs.append({k: data[k] for k in data.files})
    return runs


def moving_average(x, window):
    """Media móvil de los últimos `window` episodios (al principio, de los que haya)."""
    c = np.cumsum(np.insert(np.asarray(x, dtype=np.float64), 0, 0.0))
    out = np.empty(len(x))
    for i in range(len(x)):
        lo = max(0, i + 1 - window)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def _window(window, env_name):
    """window puede ser un número o un diccionario por entorno (Pong tiene muchos menos episodios)."""
    return window[env_name] if isinstance(window, dict) else window


def _on_grid(runs, key, grid, window):
    """Suaviza `key` en cada semilla y lo interpola en una rejilla común de pasos.
    Hace falta porque cada semilla termina sus episodios en pasos distintos."""
    curves = []
    for run in runs:
        y = moving_average(run[key], window)
        curves.append(np.interp(grid, run["steps"], y, left=np.nan, right=np.nan))
    return np.array(curves)


def _grid(runs, n_points=300):
    end = min(run["steps"][-1] for run in runs)
    start = max(run["steps"][0] for run in runs)
    return np.linspace(start, end, n_points)


def _label_ends(ax, ends):
    """Etiquetas directas al final de cada línea (texto en tinta neutra, punto de color al lado).
    ends: lista de (x, y, texto, color). Si dos etiquetas quedan muy juntas, se separan en vertical."""
    lo, hi = ax.get_ylim()
    min_gap = 0.08 * (hi - lo)
    ends = sorted(ends, key=lambda e: e[1])
    label_y = [e[1] for e in ends]
    for i in range(1, len(label_y)):
        if label_y[i] - label_y[i - 1] < min_gap:
            mid = (label_y[i] + label_y[i - 1]) / 2
            label_y[i - 1], label_y[i] = mid - min_gap / 2, mid + min_gap / 2
    for (x, y, text, color), ly in zip(ends, label_y):
        ax.plot([x], [y], marker="o", ms=4, color=color, mec="white", mew=1.0, zorder=5)
        ax.annotate(text, xy=(x, ly), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8, color="#333333")


def plot_learning_curves(envs=("cartpole", "lunarlander"), algos=("dqn", "ddqn"),
                         window=50, results_dir=RESULTS_DIR, save_path=None):
    """Una gráfica por entorno: retorno de entrenamiento (media móvil) frente a pasos.
    Línea = media entre semillas; banda = ± 1 desviación típica (el título indica cuántas semillas)."""
    fig, axes = plt.subplots(1, len(envs), figsize=(3.4 * len(envs), 2.6), squeeze=False)
    for ax, env_name in zip(axes[0], envs):
        ends, n_seeds = [], set()
        for algo in algos:
            runs = load_runs(algo, env_name, results_dir)
            if not runs:
                continue
            n_seeds.add(len(runs))
            grid = _grid(runs)
            curves = _on_grid(runs, "returns", grid, _window(window, env_name))
            mean, std = np.nanmean(curves, axis=0), np.nanstd(curves, axis=0)
            ax.plot(grid, mean, color=COLORS[algo], label=LABELS[algo])
            ax.fill_between(grid, mean - std, mean + std, color=COLORS[algo], alpha=0.15, lw=0)
            ends.append((grid[-1], mean[-1], LABELS[algo], COLORS[algo]))
        ax.axhline(SOLVED[env_name], color="#9c9c9c", ls="--", lw=1)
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
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, [f"{l} (línea: media entre semillas; banda: ± 1 desv.)" for l in labels],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    if save_path:
        fig.savefig(save_path)
    return fig


def plot_overestimation(envs=("cartpole", "lunarlander"), algos=("dqn", "ddqn"),
                        window=50, results_dir=RESULTS_DIR, save_path=None):
    """Sesgo de sobreestimación: Q(s0) estimado (línea continua) frente al retorno
    descontado real obtenido en ese episodio (línea discontinua), por algoritmo.
    Si la continua queda por encima de la discontinua, la red sobreestima."""
    fig, axes = plt.subplots(1, len(envs), figsize=(3.4 * len(envs), 2.6), squeeze=False)
    for ax, env_name in zip(axes[0], envs):
        for algo in algos:
            runs = load_runs(algo, env_name, results_dir)
            if not runs or "q0" not in runs[0]:
                continue
            grid = _grid(runs)
            w = _window(window, env_name)
            q0 = np.nanmean(_on_grid(runs, "q0", grid, w), axis=0)
            real = np.nanmean(_on_grid(runs, "disc_returns", grid, w), axis=0)
            ax.plot(grid, q0, color=COLORS[algo], label=f"{LABELS[algo]}: Q(s₀) estimado")
            ax.plot(grid, real, color=COLORS[algo], ls="--", lw=1.2,
                    label=f"{LABELS[algo]}: retorno descontado real")
        ax.set_title(ENV_TITLES[env_name])
        ax.set_xlabel("pasos del entorno")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        ax.margins(x=0.02)
    axes[0][0].set_ylabel("valor (descontado, γ = 0.99)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig


def summary_table(envs=("cartpole", "lunarlander"), algos=("dqn", "ddqn"), results_dir=RESULTS_DIR,
                  last_episodes=100):
    """Tabla Markdown: evaluación greedy final (media ± desviación sobre semillas × episodios)
    y retorno medio de los últimos episodios de entrenamiento."""
    lines = ["| Entorno | Algoritmo | Semillas | Evaluación greedy | "
             f"Entrenamiento (últimos {last_episodes} ep.) | Sesgo medio Q(s₀) − real (últimos {last_episodes} ep.) |",
             "|---|---|---|---|---|---|"]
    for env_name in envs:
        for algo in algos:
            runs = load_runs(algo, env_name, results_dir)
            if not runs:
                continue
            ev = np.concatenate([r["eval_returns"] for r in runs if "eval_returns" in r]) \
                if all("eval_returns" in r for r in runs) else np.array([np.nan])
            tr = np.array([r["returns"][-last_episodes:].mean() for r in runs])
            bias = np.array([(r["q0"] - r["disc_returns"])[-last_episodes:].mean() for r in runs]) \
                if "q0" in runs[0] else np.array([np.nan])
            lines.append(f"| {ENV_TITLES[env_name]} | {LABELS[algo]} | {len(runs)} | "
                         f"{ev.mean():.1f} ± {ev.std():.1f} | {tr.mean():.1f} ± {tr.std():.1f} | "
                         f"{bias.mean():+.1f} |")
    return "\n".join(lines)
