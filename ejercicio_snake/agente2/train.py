"""
Entrena el agente 2 (duelo) con DQN sobre DuelEnv (reutiliza ejercicio_dqn/dqn.py sin cambios) y lo
evalúa con torneo.enfrentar contra dos grupos (protocolo de la fase D, PLAN.md):
  GRUPO_EVAL  rivales que ningún experimento de D usa para entrenar: la métrica para decidir;
  GRUPO_REF   rivales de entrenamiento, solo como referencia.

Uso desde la terminal:
    python3 ejercicio_snake/agente2/train.py --exp c_base --seed 0
    python3 ejercicio_snake/agente2/train.py --exp prueba --seed 0 --steps 2000 --n-partidas 20 --dir /tmp/x
    python3 ejercicio_snake/agente2/train.py --exp c_base --seed 0 --solo-evaluar
    python3 ejercicio_snake/agente2/train.py --exp e1_hibrida --seed 0 --red hibrida ...   # fase E (CNN + MLP)

Por cada ejecución guarda (en results/agente2/ y checkpoints/agente2/; con --dir, en {dir}/...):
    {exp}_{seed}.npz          curva de entrenamiento (returns, steps, q0, disc_returns)
    {exp}_{seed}.json         configuración usada
    eval_{exp}_{seed}.json    % de victorias contra cada rival de los dos grupos
    {exp}_{seed}.pt           pesos de la red

En el torneo, una red se usa como "red:{exp}_{seed}" y el ensamble de las 3 semillas como "ens:{exp}".
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from utils.rutas import checkpoints, resultados   # también añade ejercicio_dqn/ al path
from dqn import CompactReplayBuffer, QNetwork, ReplayBuffer, device, train_dqn
from agente2.agentes import AGENTES, analizar_acciones, filtro_g, filtro_g3, filtro_g4
from agente2.busqueda import horizontes
from agente2.duelo import DuelEnv
from agente2.features_duelo import N_FEATURES_DUELO, features_duelo
from agente2.red_hibrida import N_FEATURES_HIBRIDAS, RedHibrida, desde_mlp, features_hibridas
from agente2.torneo import enfrentar

# Mismos hiperparámetros que el agente 1 (f3_ddqn), Double DQN
HP_BASE = dict(total_steps=200_000, lr=5e-4, gamma=0.99, buffer_size=100_000, batch_size=64,
               learning_starts=5_000, eps_start=1.0, eps_end=0.05, eps_decay_steps=50_000,
               target_update_mode="hard", target_update=1_000, tau=0.005)
RIVALES_BASE = ["b2", "b3"]          # compañeros de entrenamiento de c_base: uno al azar en cada partida
GRUPO_EVAL = ["b0", "b1", "b4", "red:c_base_0"]   # nunca vistos al entrenar en la fase D: la métrica
GRUPO_REF = ["b3", "red:c_base_2"]                # vistos (o de la familia de c_base): referencia

# Tipos de red (fase E): características que recibe, cuántas son, cómo se construye y qué buffer usa.
# La híbrida usa el buffer compacto (cada observación se guarda una vez): 0,55 GB por semilla en vez de 1,1.
TIPOS_RED = {
    "mlp": dict(features=features_duelo, n=N_FEATURES_DUELO,
                crear=lambda hidden: QNetwork(N_FEATURES_DUELO, 3, hidden), buffer=ReplayBuffer),
    "hibrida": dict(features=features_hibridas, n=N_FEATURES_HIBRIDAS,
                    crear=lambda hidden: RedHibrida(hidden), buffer=CompactReplayBuffer),
}


def carpetas(carpeta=None):
    """(results, checkpoints) donde se guarda: los del agente 2 o, para pruebas rápidas, {carpeta}/..."""
    if carpeta is None:
        return resultados(2), checkpoints(2)
    return os.path.join(carpeta, "results"), os.path.join(carpeta, "checkpoints")


def agente_desde_redes(redes):
    """Agente del duelo con la firma interna agente(obs, yo): características -> media de Q de las
    redes -> acción con mayor Q (greedy, determinista). Con una sola red, el agente normal.
    Las características dependen del tipo de red (red.tipo, que pone cargar_redes)."""
    features = features_de(redes)
    for red in redes:
        red.eval()

    def agente(obs, yo):
        x = torch.as_tensor(features(obs, yo), device=device).unsqueeze(0)
        with torch.no_grad():
            q = sum(red(x)[0] for red in redes) / len(redes)
        return int(q.argmax())

    return agente


def features_de(redes):
    """Función de características de un grupo de redes. No se pueden mezclar tipos en un ensamble."""
    tipos = {red.tipo for red in redes}
    assert len(tipos) == 1, f"ensamble con redes de tipos distintos: {tipos}"
    return TIPOS_RED[tipos.pop()]["features"]


def cargar_redes(nombres, carpeta=None):
    """Redes entrenadas a partir de sus nombres ({exp}_{seed}). El tipo ("mlp" o "hibrida") se lee del
    .json de la ejecución (las antiguas no lo tienen: son "mlp") y se guarda en red.tipo."""
    dir_res, dir_ckpt = carpetas(carpeta)
    redes = []
    for nombre in nombres:
        with open(os.path.join(dir_res, f"{nombre}.json")) as f:
            config = json.load(f)
        tipo = config.get("red", "mlp")
        red = TIPOS_RED[tipo]["crear"](config["hidden"]).to(device)
        red.load_state_dict(torch.load(os.path.join(dir_ckpt, f"{nombre}.pt"), map_location=device))
        red.tipo = tipo
        redes.append(red)
    return redes


def agente_g1(redes):
    """Como agente_desde_redes, pero con el filtro de seguridad G1 (agentes.filtro_g sin espacio) encima."""
    features = features_de(redes)
    for red in redes:
        red.eval()

    def agente(obs, yo):
        x = torch.as_tensor(features(obs, yo), device=device).unsqueeze(0)
        with torch.no_grad():
            q = (sum(red(x)[0] for red in redes) / len(redes)).cpu().numpy()
        acciones, ctx = analizar_acciones(obs, yo)
        return filtro_g(q, acciones, len(ctx["tab"]["cuerpo"]), con_espacio=False)

    return agente


def agente_g3(redes, K=5, cola=False):
    """Como agente_desde_redes, pero con el filtro G3 (agentes.filtro_g3: horizonte garantizado a K jugadas
    calculado con agente2/busqueda.py) encima. Es la referencia en PyTorch de la entrega."""
    features = features_de(redes)
    for red in redes:
        red.eval()

    def agente(obs, yo):
        f = features(obs, yo)
        x = torch.as_tensor(f, device=device).unsqueeze(0)
        with torch.no_grad():
            q = (sum(red(x)[0] for red in redes) / len(redes)).cpu().numpy()
        if cola:                                   # G4: desempate por cola alcanzable ([14:17])
            return filtro_g4(q, horizontes(obs, yo, K), f[14:17])
        return filtro_g3(q, horizontes(obs, yo, K))

    return agente


def agente_por_nombre(nombre):
    """'b3' (agentes.py), 'red:c_base_0' (una red), 'ens:c_base' (media de las semillas 0, 1 y 2),
    'g1:ens:d2_fruta' / 'g1:red:...' (la red o el ensamble con el filtro G1 encima) o
    'g3:ens:d2_fruta' / 'g3:red:...' (con el filtro G3, K = 5) o 'g4:ens:...' (G3 + cola alcanzable: el
    de la entrega). 'g3:mix:d5_fruta005_0+d6_fruta0075_1+...' = G3 sobre un ensamble de redes elegidas
    una a una (ensamble mezcla, paso 7). 'g3k7:ens:...' = G3 con otro K (aquí 7)."""
    if nombre.startswith("g3k") and ":" in nombre:
        prefijo, resto = nombre.split(":", 1)
        K = int(prefijo[3:])
        redes = resto[4:].split("+") if resto.startswith("mix:") else [f"{resto[4:]}_{s}" for s in range(3)]
        return agente_g3(cargar_redes(redes), K=K)
    if nombre[:3] in ("g3:", "g4:"):
        cola = nombre.startswith("g4:")
        nombre = nombre[3:]
        if nombre.startswith("mix:"):
            return agente_g3(cargar_redes(nombre[4:].split("+")), cola=cola)
        semillas = [nombre[4:]] if nombre.startswith("red:") else [f"{nombre[4:]}_{s}" for s in range(3)]
        return agente_g3(cargar_redes(semillas), cola=cola)
    if nombre.startswith("g1:"):
        nombre = nombre[3:]
        semillas = [nombre[4:]] if nombre.startswith("red:") else [f"{nombre[4:]}_{s}" for s in range(3)]
        return agente_g1(cargar_redes(semillas))
    if nombre.startswith("red:"):
        return agente_desde_redes(cargar_redes([nombre[4:]]))
    if nombre.startswith("ens:"):
        return agente_desde_redes(cargar_redes([f"{nombre[4:]}_{s}" for s in range(3)]))
    return AGENTES[nombre]


def evaluar(agente, n_partidas=200):
    """% de victorias / empates / derrotas contra cada rival de GRUPO_EVAL y GRUPO_REF, y la media
    de victorias de cada grupo. pct_gana_medio (la métrica para decidir) es la de GRUPO_EVAL."""
    res = {}
    for r in GRUPO_EVAL + GRUPO_REF:
        res[r] = enfrentar(agente, agente_por_nombre(r), n_partidas)
        print(f"   contra {r:>13}: gana {res[r]['pct_gana']:5.1f} % | empate {res[r]['pct_empate']:5.1f} % | "
              f"pierde {res[r]['pct_pierde']:5.1f} % | frutas {res[r]['frutas_a']:4.1f} / {res[r]['frutas_b']:4.1f}")
    res["pct_gana_medio"] = float(np.mean([res[r]["pct_gana"] for r in GRUPO_EVAL]))
    res["pct_gana_medio_ref"] = float(np.mean([res[r]["pct_gana"] for r in GRUPO_REF]))
    print(f"   media de victorias: nunca vistos {res['pct_gana_medio']:.1f} % | referencia {res['pct_gana_medio_ref']:.1f} %")
    return res


def run(exp, seed, hp=None, double=True, hidden=128, rivales=None, recompensa=None, n_partidas=200, carpeta=None,
        log_every=200, red="mlp", desde=None):
    """Entrena una semilla, guarda curva, configuración y pesos, y la evalúa. Devuelve (history, eval)."""
    hp = {**HP_BASE, **(hp or {})}
    rivales = rivales or RIVALES_BASE
    # El shaping usa el mismo γ que DQN (si no, deja de ser neutral para la política óptima)
    recompensa = {**(recompensa or {}), "gamma": hp["gamma"]}
    torch.set_num_threads(1)      # red pequeña: 1 hilo es más rápido y permite procesos en paralelo
    dir_res, dir_ckpt = carpetas(carpeta)
    os.makedirs(dir_res, exist_ok=True)
    os.makedirs(dir_ckpt, exist_ok=True)
    nombre = f"{exp}_{seed}"

    # 1. Entrenar
    tipo = TIPOS_RED[red]
    env = DuelEnv([agente_por_nombre(r) for r in rivales], tipo["features"], tipo["n"], recompensa=recompensa)

    # Warm start (E2): la híbrida arranca con la MLP {desde}_{seed} copiada (red_hibrida.desde_mlp)
    origen = None
    if desde is not None:
        assert red == "hibrida", "--desde solo tiene sentido con --red hibrida"
        origen = f"{desde}_{seed}"
        mlp = cargar_redes([origen])[0].cpu()

        def crear():
            return desde_mlp(tipo["crear"](hidden), mlp)
    else:
        def crear():
            return tipo["crear"](hidden)

    t = time.time()
    history, q_net = train_dqn(env, crear, double=double, seed=seed,
                               buffer_cls=tipo["buffer"], log_every=log_every, **hp)
    q_net.tipo = red
    t_train = time.time() - t
    print(f"[{nombre}] entrenamiento: {t_train / 60:.1f} min, {len(history['returns'])} partidas")

    # 2. Guardar curva, configuración y pesos
    np.savez(os.path.join(dir_res, f"{nombre}.npz"), **history)
    config = dict(exp=exp, seed=seed, hp=hp, double=double, hidden=hidden, rivales=rivales, recompensa=recompensa,
                  red=red, desde=origen, n_features=tipo["n"], minutos_entrenamiento=t_train / 60)
    with open(os.path.join(dir_res, f"{nombre}.json"), "w") as f:
        json.dump(config, f, indent=1)
    torch.save(q_net.state_dict(), os.path.join(dir_ckpt, f"{nombre}.pt"))

    # 3. Evaluar contra el grupo fijo
    print(f"[{nombre}] evaluación ({n_partidas} partidas por rival):")
    res = evaluar(agente_desde_redes([q_net]), n_partidas)
    with open(os.path.join(dir_res, f"eval_{nombre}.json"), "w") as f:
        json.dump(res, f, indent=1)
    return history, res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default="c_base")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=HP_BASE["total_steps"])
    p.add_argument("--dqn", action="store_true", help="DQN normal en lugar de Double DQN")
    p.add_argument("--rivales", default=",".join(RIVALES_BASE),
                   help="compañeros de entrenamiento: nombres de AGENTES, red:{exp}_{seed} o ens:{exp}")
    p.add_argument("--hp", type=json.loads, default=None, help="cambios sobre HP_BASE, en JSON")
    p.add_argument("--recompensa", type=json.loads, default=None,
                   help='añadidos de la fase D, p. ej. \'{"coef_fruta": 0.1}\' o \'{"coef_largo": 0.1}\'')
    p.add_argument("--red", choices=list(TIPOS_RED), default="mlp", help="mlp (31 características) o hibrida (CNN + MLP, fase E)")
    p.add_argument("--desde", default=None, help="warm start (E2): experimento MLP del que arranca, p. ej. d2_fruta")
    p.add_argument("--n-partidas", type=int, default=200)
    p.add_argument("--dir", default=None, help="carpeta de salida (para pruebas rápidas)")
    p.add_argument("--solo-evaluar", action="store_true", help="no entrena: evalúa el checkpoint {exp}_{seed}")
    a = p.parse_args()
    if a.solo_evaluar:
        torch.set_num_threads(1)
        res = evaluar(agente_desde_redes(cargar_redes([f"{a.exp}_{a.seed}"], a.dir)), a.n_partidas)
        sys.exit()
    hp = {"total_steps": a.steps, **(a.hp or {})}
    if a.steps < HP_BASE["learning_starts"] * 2:          # prueba rápida: que llegue a entrenar
        hp.update(learning_starts=500, eps_decay_steps=a.steps // 2)
    run(a.exp, a.seed, hp=hp, double=not a.dqn, rivales=a.rivales.split(","), recompensa=a.recompensa,
        n_partidas=a.n_partidas, carpeta=a.dir, red=a.red, desde=a.desde)
