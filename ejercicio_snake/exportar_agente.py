"""
Copia los pesos de una o varias redes entrenadas (checkpoints/{nombre}.pt) al archivo de pesos
de la entrega, snake_agents_pesos.npz (junto a snake_agents.py). NumPy no necesita PyTorch para leerlo.

Uso:
    python3 ejercicio_snake/exportar_agente.py --agente 1 --ckpt f3_ddqn_1
    python3 ejercicio_snake/exportar_agente.py --agente 1 --ckpt f3_ddqn_0 f3_ddqn_1 f3_ddqn_2   # ensamble

Claves del .npz: a{agente}_r{red}_W{capa} y a{agente}_r{red}_b{capa} (W de forma (salidas, entradas)),
más a{agente}_origen con los nombres de los checkpoints. Solo se reescriben las claves del agente
indicado: las del otro agente se conservan.
Si cambian las características, hay que copiarlas a mano en snake_agents.py.
"""

import argparse
import os

import numpy as np
import torch

CARPETA = os.path.dirname(os.path.abspath(__file__))
ARCHIVO_PESOS = os.path.join(CARPETA, "snake_agents_pesos.npz")


def pesos_de_red(state_dict, agente, r):
    """state_dict de QNetwork -> {clave: array float32} de la red r del agente."""
    capas = [k[:-len(".weight")] for k in state_dict if k.endswith(".weight")]   # net.0, net.2, net.4
    pesos = {}
    for c, capa in enumerate(capas):
        pesos[f"a{agente}_r{r}_W{c}"] = state_dict[capa + ".weight"].cpu().numpy().astype(np.float32)
        pesos[f"a{agente}_r{r}_b{c}"] = state_dict[capa + ".bias"].cpu().numpy().astype(np.float32)
    return pesos


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agente", type=int, choices=[1, 2], required=True)
    p.add_argument("--ckpt", nargs="+", required=True, help="nombres de checkpoints, p. ej. f3_ddqn_1")
    a = p.parse_args()

    # Conservar las claves del otro agente
    datos = {}
    if os.path.exists(ARCHIVO_PESOS):
        with np.load(ARCHIVO_PESOS) as viejo:
            datos = {k: viejo[k] for k in viejo.files if not k.startswith(f"a{a.agente}_")}

    for r, nombre in enumerate(a.ckpt):
        state_dict = torch.load(os.path.join(CARPETA, "checkpoints", f"{nombre}.pt"), map_location="cpu")
        datos.update(pesos_de_red(state_dict, a.agente, r))
    datos[f"a{a.agente}_origen"] = np.array(a.ckpt)

    np.savez(ARCHIVO_PESOS, **datos)
    n = sum(v.size for k, v in datos.items() if k.startswith(f"a{a.agente}_r"))
    print(f"Agente {a.agente}: {len(a.ckpt)} red(es) ({n} números) de {a.ckpt} -> {ARCHIVO_PESOS} "
          f"({os.path.getsize(ARCHIVO_PESOS) / 1024:.0f} KB)")
