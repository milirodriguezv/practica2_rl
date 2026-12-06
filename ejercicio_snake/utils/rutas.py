"""
Rutas de ejercicio_snake/ en un solo sitio, calculadas a partir de la ubicación de este archivo
(los scripts se pueden lanzar desde cualquier carpeta).

Cada script de agente1/ o agente2/ empieza con:
    RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
    sys.path.insert(0, RAIZ)
y ya puede importar utils.*, entornos.*, agente1.*, agente2.* y snake_agents.
"""

import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # ejercicio_snake/
DIR_DQN = os.path.join(os.path.dirname(RAIZ), "ejercicio_dqn")         # para importar dqn.py
ARCHIVO_PESOS = os.path.join(RAIZ, "snake_agents_pesos.npz")           # pesos de la entrega

if DIR_DQN not in sys.path:
    sys.path.insert(0, DIR_DQN)


def resultados(agente):
    """results/agente{1|2}/: curvas (.npz), configuraciones y evaluaciones (.json), logs/."""
    return os.path.join(RAIZ, "results", f"agente{agente}")


def checkpoints(agente):
    """checkpoints/agente{1|2}/: pesos de las redes entrenadas (.pt)."""
    return os.path.join(RAIZ, "checkpoints", f"agente{agente}")
