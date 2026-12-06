"""
Entrena el agente 1 de Snake con DQN (reutiliza ejercicio_dqn/dqn.py sin cambios) y lo evalúa
en el banco fijo (evaluate_snake.py).

Uso desde la terminal:
    python3 ejercicio_snake/train_snake.py --exp base --seed 0
    python3 ejercicio_snake/train_snake.py --exp prueba --seed 0 --steps 2000 --n-partidas 3 --dir /tmp/x
    python3 ejercicio_snake/train_snake.py --exp f3_ambas --seed 0 --solo-evaluar --filtro

Por cada ejecución guarda (en ejercicio_snake/ salvo que se indique --dir):
    results/{exp}_{seed}.npz       curva de entrenamiento (returns, steps, q0, disc_returns)
    results/{exp}_{seed}.json      configuración usada
    results/banco_{exp}_{seed}.json  resultados del banco de evaluación
    checkpoints/{exp}_{seed}.pt    pesos de la red
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

CARPETA = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(CARPETA), "ejercicio_dqn"))   # para importar dqn.py

from dqn import QNetwork, device, train_dqn
from evaluate_snake import evaluar_banco
from snake_features import extract_features, filtro_seguridad, n_features, ordenar_extras
from snake_wrappers import make_train_env

# Configuración de partida de la fase 1 (PLAN.md 5.4)
HP_BASE = dict(total_steps=200_000, lr=5e-4, gamma=0.99, buffer_size=100_000, batch_size=64,
               learning_starts=5_000, eps_start=1.0, eps_end=0.05, eps_decay_steps=50_000,
               target_update_mode="hard", target_update=1_000, tau=0.005)


def agente_desde_red(q_net, extras=(), filtro=False):
    """Convierte la red en un agente con la firma de la entrega: obs -> características ->
    Q(s, ·) -> acción con mayor Q (greedy, sin exploración: siempre la misma respuesta).
    Con filtro=True, la acción se elige con filtro_seguridad (fase 7)."""
    q_net.eval()
    extras = ordenar_extras(extras)

    def agente(obs, height, width):
        f = extract_features(obs, height, width, extras)
        with torch.no_grad():
            q = q_net(torch.as_tensor(f, device=device).unsqueeze(0))[0].cpu().numpy()
        if not filtro:
            return int(q.argmax())
        # El filtro necesita las 17 características; si la red ya las usa, se reaprovechan
        f17 = f if extras == ("bfs", "cola") else extract_features(obs, height, width, ("bfs", "cola"))
        return filtro_seguridad(q, f17)

    return agente


def evaluar_checkpoint(exp, seed, filtro=False, n_partidas=100, carpeta=CARPETA):
    """Vuelve a pasar el banco con una red ya entrenada (checkpoints/{exp}_{seed}.pt), sin reentrenar.
    Con filtro, guarda el resultado como banco_{exp}_filtro_{seed}.json."""
    torch.set_num_threads(1)
    nombre = f"{exp}_{seed}"
    with open(os.path.join(carpeta, "results", f"{nombre}.json")) as f:
        config = json.load(f)
    extras = config.get("extras", [])
    q_net = QNetwork(n_features(extras), 3, config["hidden"]).to(device)
    q_net.load_state_dict(torch.load(os.path.join(carpeta, "checkpoints", f"{nombre}.pt"), map_location=device))
    salida = f"{exp}_filtro_{seed}" if filtro else nombre
    banco = evaluar_banco(agente_desde_red(q_net, extras, filtro), salida, n_partidas=n_partidas, guardar=False)
    with open(os.path.join(carpeta, "results", f"banco_{salida}.json"), "w") as f:
        json.dump({"agente": salida, "n_partidas": n_partidas, "resultados": banco}, f, indent=1)
    return banco


def run(exp, seed, hp=None, double=False, hidden=128, cfg_tableros=None, cfg_recompensas=None,
        hambre_k=1.0, extras=(), n_partidas=100, carpeta=CARPETA, log_every=200):
    """Entrena una semilla, guarda curva y pesos, y la evalúa en el banco. Devuelve (history, banco)."""
    hp = {**HP_BASE, **(hp or {})}
    # El shaping usa el mismo γ que DQN (si no, deja de ser neutral para la política óptima)
    cfg_recompensas = {**(cfg_recompensas or {}), "gamma": hp["gamma"]}
    torch.set_num_threads(1)      # red pequeña: 1 hilo es más rápido y permite procesos en paralelo
    dir_res = os.path.join(carpeta, "results")
    dir_ckpt = os.path.join(carpeta, "checkpoints")
    os.makedirs(dir_res, exist_ok=True)
    os.makedirs(dir_ckpt, exist_ok=True)
    nombre = f"{exp}_{seed}"
    extras = ordenar_extras(extras)

    # 1. Entrenar
    env = make_train_env(cfg_tableros, cfg_recompensas, hambre_k=hambre_k, extras=extras)
    t = time.time()
    history, q_net = train_dqn(env, lambda: QNetwork(n_features(extras), 3, hidden), double=double, seed=seed,
                               log_every=log_every, **hp)
    t_train = time.time() - t
    print(f"[{nombre}] entrenamiento: {t_train / 60:.1f} min, {len(history['returns'])} episodios")

    # 2. Guardar curva, configuración y pesos
    np.savez(os.path.join(dir_res, f"{nombre}.npz"), **history)
    config = dict(exp=exp, seed=seed, hp=hp, double=double, hidden=hidden, cfg_tableros=cfg_tableros,
                  cfg_recompensas=cfg_recompensas, hambre_k=hambre_k, extras=list(extras), minutos_entrenamiento=t_train / 60)
    with open(os.path.join(dir_res, f"{nombre}.json"), "w") as f:
        json.dump(config, f, indent=1)
    torch.save(q_net.state_dict(), os.path.join(dir_ckpt, f"{nombre}.pt"))

    # 3. Evaluar en el banco fijo (mismas partidas que la heurística)
    banco = evaluar_banco(agente_desde_red(q_net, extras), nombre, n_partidas=n_partidas, guardar=False)
    with open(os.path.join(dir_res, f"banco_{nombre}.json"), "w") as f:
        json.dump({"agente": nombre, "n_partidas": n_partidas, "resultados": banco}, f, indent=1)
    return history, banco


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default="base")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=HP_BASE["total_steps"])
    p.add_argument("--double", action="store_true", help="Double DQN")
    p.add_argument("--n-partidas", type=int, default=100)
    p.add_argument("--dir", default=CARPETA, help="carpeta de salida (para pruebas rápidas)")
    # Cambios respecto a la línea base, en JSON (fases 2, 3 y 5), p. ej. --recompensas '{"coef_fruta": 1}'
    p.add_argument("--recompensas", type=json.loads, default=None, help="argumentos de SnakeRewardWrapper")
    p.add_argument("--tableros", type=json.loads, default=None, help="cambios sobre CONFIG_TABLEROS")
    p.add_argument("--hp", type=json.loads, default=None, help="cambios sobre HP_BASE")
    p.add_argument("--features", default="", help="características extra (fase 4), p. ej. bfs,cola")
    p.add_argument("--solo-evaluar", action="store_true", help="no entrena: evalúa el checkpoint {exp}_{seed}")
    p.add_argument("--filtro", action="store_true", help="con --solo-evaluar: añade el filtro de seguridad")
    a = p.parse_args()
    if a.solo_evaluar:
        evaluar_checkpoint(a.exp, a.seed, filtro=a.filtro, n_partidas=a.n_partidas, carpeta=a.dir)
        sys.exit()
    hp = {"total_steps": a.steps, **(a.hp or {})}
    if a.steps < HP_BASE["learning_starts"] * 2:          # prueba rápida: que llegue a entrenar
        hp.update(learning_starts=500, eps_decay_steps=a.steps // 2)
    run(a.exp, a.seed, hp=hp, double=a.double, cfg_tableros=a.tableros, cfg_recompensas=a.recompensas,
        extras=[e for e in a.features.split(",") if e], n_partidas=a.n_partidas, carpeta=a.dir)
