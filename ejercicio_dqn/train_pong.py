"""
Entrenamiento largo de DQN / Double DQN en Pong (ALE/Pong-v5) a partir de la imagen.

Uso (con caffeinate para que el Mac no se duerma):
    caffeinate -i python3 ejercicio_dqn/train_pong.py --algo dqn
    caffeinate -i python3 ejercicio_dqn/train_pong.py --algo ddqn --resume   # continúa desde el último checkpoint
    python3 ejercicio_dqn/train_pong.py --algo dqn --video-only               # graba un vídeo con los pesos guardados

Guarda:
    ejercicio_dqn/checkpoints/{algo}_pong_{seed}.pt   estado completo (redes, optimizador, paso, history) cada --checkpoint-every pasos
    results/{algo}_pong_{seed}.npz (en la raíz)   resultados (también parciales en cada checkpoint, para ir dibujando)
    ejercicio_dqn/videos/{algo}_pong_{seed}-*.mp4     vídeo de un episodio con la política final
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
from gymnasium.wrappers import RecordVideo

# Rutas a partir de la ubicación de este archivo (funciona se lance desde donde se lance).
# results/ está en la raíz del repositorio porque es compartido con la compañera.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS_DIR = os.path.join(ROOT, "results")
CHECKPOINT_DIR = os.path.join(HERE, "checkpoints")
VIDEO_DIR = os.path.join(HERE, "videos")
sys.path.insert(0, ROOT)  # atari_utils.py está en la raíz (compartido)

from atari_utils import NatureCNN, make_pong_env  # noqa: E402
from dqn import CompactReplayBuffer, evaluate, save_results, select_action, train_dqn  # noqa: E402

# Hiperparámetros (CLAUDE.md / PLAN.md, apartado 3). train_freq=4 como en el paper:
# un paso de gradiente cada 4 acciones (en CPU cada paso de gradiente cuesta ~42 ms).
CONFIG = dict(lr=1e-4, gamma=0.99, batch_size=32, learning_starts=10_000,
              eps_start=1.0, eps_end=0.02, eps_decay_steps=250_000,
              target_update_mode="hard", target_update=1_000, train_freq=4)


def checkpoint_path(algo, seed):
    return os.path.join(CHECKPOINT_DIR, f"{algo}_pong_{seed}.pt")


def make_checkpoint_fn(algo, seed):
    def save(state):
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        path = checkpoint_path(algo, seed)
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)  # escritura atómica: nunca queda un checkpoint a medias
        partial = {k: np.array(v, dtype=np.int64 if k == "steps" else np.float32)
                   for k, v in state["history"].items()}
        save_results(partial, algo, "pong", seed, RESULTS_DIR)
        print(f"  checkpoint en el paso {state['step']} -> {path}", flush=True)
    return save


def record_video(q_net, algo, seed, video_dir=VIDEO_DIR):
    """Graba un episodio completo con la política greedy."""
    env = make_pong_env(render_mode="rgb_array")
    env = RecordVideo(env, video_dir, name_prefix=f"{algo}_pong_{seed}", episode_trigger=lambda _: True)
    s, _ = env.reset(seed=12_345)
    done, total = False, 0.0
    while not done:
        s, r, terminated, truncated, _ = env.step(select_action(q_net, s, 0.0, env.action_space.n))
        total += r
        done = terminated or truncated
    env.close()
    print(f"Vídeo guardado en {video_dir}/ (puntuación {total:+.0f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["dqn", "ddqn"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--buffer", type=int, default=100_000, help="capacidad del replay buffer")
    parser.add_argument("--threads", type=int, default=2, help="hilos de PyTorch")
    parser.add_argument("--eps-decay", type=int, default=CONFIG["eps_decay_steps"],
                        help="pasos en los que ε baja de 1 a 0.02")
    parser.add_argument("--checkpoint-every", type=int, default=50_000)
    parser.add_argument("--resume", action="store_true", help="continuar desde el último checkpoint")
    parser.add_argument("--video-only", action="store_true", help="solo grabar vídeo con el checkpoint")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    env = make_pong_env()
    n_actions = env.action_space.n
    make_qnet = lambda: NatureCNN(n_actions)

    resume = None
    if args.resume or args.video_only:
        resume = torch.load(checkpoint_path(args.algo, args.seed), weights_only=False)

    if args.video_only:
        q_net = make_qnet()
        q_net.load_state_dict(resume["q_net"])
        record_video(q_net, args.algo, args.seed)
        return

    config = dict(CONFIG, eps_decay_steps=args.eps_decay)
    t0 = time.time()
    history, q_net = train_dqn(env, make_qnet, double=(args.algo == "ddqn"), seed=args.seed,
                               total_steps=args.steps, buffer_size=args.buffer,
                               buffer_cls=CompactReplayBuffer, log_every=10,
                               checkpoint_fn=make_checkpoint_fn(args.algo, args.seed),
                               checkpoint_every=args.checkpoint_every, resume=resume, **config)
    print(f"Entrenamiento terminado en {(time.time() - t0) / 3600:.1f} h")

    history["eval_returns"] = evaluate(make_pong_env(), q_net, n_episodes=5,
                                       seed=10_000 + args.seed).astype(np.float32)
    save_results(history, args.algo, "pong", args.seed, RESULTS_DIR)
    torch.save({"step": args.steps, "q_net": q_net.state_dict()},
               os.path.join(CHECKPOINT_DIR, f"{args.algo}_pong_{args.seed}_final.pt"))
    ev = history["eval_returns"]
    print(f"Evaluación greedy (5 episodios): {ev.mean():+.1f} ± {ev.std():.1f}")
    record_video(q_net, args.algo, args.seed)


if __name__ == "__main__":
    main()
