"""
Mide una candidata a entrega del agente 2 con la FIRMA OFICIAL, sin tocar la entrega ni su .npz.

Carga una copia propia de snake_agents.py (con su propia memoria de identidad) y sustituye en memoria
las redes (REDES_2) y el horizonte K de G3. Así se mide exactamente lo que se entregaría.

Uso:
    python3 ejercicio_snake/agente2/medir_candidata.py REDES K PRUEBA N MAX_STEPS [RIVALES]

    REDES    'v9' (las 12 redes de la referencia, sin cambios) o nombres de checkpoints de checkpoints/agente2/
             separados por '+'; 'v9+d11_x_0+d11_x_1' = las 12 de la v9 más esas.
    K        horizonte de G3 (la v9 usa 7).
    PRUEBA   cara     contra la v9 congelada (results/agente2/referencia_v9/), N partidas
             val2     contra el grupo de validación 2 (ya usado para elegir la v9: solo como referencia)
             val3     contra el grupo de validación 3 (nunca usado para decidir), N partidas por rival
             decision contra el grupo de decisión (rivales débiles), N partidas por rival
    RIVALES  (opcional, val2 / val3) subconjunto del grupo, separado por comas, para reanudar.

Variables de entorno (paso 9.2):
    CODIGO=entrega   la candidata usa el snake_agents.py actual de la entrega (por defecto, la copia de la v9).
                     Las redes siguen siendo las de REDES ('v9' = las del .npz de esa carpeta).
    PRESUPUESTO=s    presupuesto de tiempo por acción (solo si el código lo tiene, p. ej. 0.005).
Paso 10:
    CODIGO=p10       la candidata usa agente2/candidata_p10/snake_agents.py (entrega + interruptores).
    IDEA1=0|1|2      victoria forzada en la búsqueda (0 = como la v9; 1 = k + 1; 2 = 2k + 1, "ganar antes").
    IDEA1B=0|1       victoria forzada con una búsqueda aparte, con el tiempo sobrante (1 = activada).
"""

import importlib.util
import os
import sys
import time

import torch

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # ejercicio_snake/
sys.path.insert(0, RAIZ)
from utils.exportar_agente import pesos_de_red
from utils.rutas import checkpoints, resultados
from agente2.torneo import enfrentar
from agente2.train import agente_por_nombre
from agente2.evaluar_grupo import evaluar_grupo

DIR_V9 = os.path.join(resultados(2), "referencia_v9")
DIR_P10 = os.path.join(RAIZ, "agente2", "candidata_p10")
CARPETAS = {"entrega": RAIZ, "p10": DIR_P10}
IDEAS = ("IDEA1", "IDEA1B", "IDEA2")     # interruptores del paso 10 que se leen del entorno
REDES_V9 = [f"d5_fruta005_{s}" for s in range(6)] + [f"d7_hambre_{s}" for s in range(6)]

GRUPOS = {
    "val2": ["g3:ens:d8_dist_hambre", "g3:ens:d8_dist_hambre_bucle", "g3:ens:d7_bucle", "g3:ens:d7_choque", "cazador"],
    # Paso 9: ensambles (G3, K = 7) que nunca fueron rivales de entrenamiento ni sirvieron para decidir.
    # d5_400k salió el 8 dic (pasa a ser candidata para mezclar) y entró d5_fruta02.
    "val3": ["g3k7:ens:d9_largo005", "g3k7:ens:d10_liga", "g3k7:ens:d6_fruta003", "g3k7:ens:d5_fruta02"],
}


def cargar_modulo(nombre, carpeta):
    """Copia independiente de snake_agents.py (cada copia tiene su propia memoria de identidad)."""
    spec = importlib.util.spec_from_file_location(nombre, os.path.join(carpeta, "snake_agents.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lista_redes(texto):
    """'v9+d11_x_0' -> las 12 redes de la v9 + d11_x_0."""
    redes = []
    for r in texto.split("+"):
        redes += REDES_V9 if r == "v9" else [r]
    return redes


def candidata(texto_redes, K):
    """Copia de la v9 congelada (o de la entrega, con CODIGO=entrega) con las redes y el K pedidos."""
    mod = cargar_modulo("candidata", CARPETAS.get(os.environ.get("CODIGO"), DIR_V9))
    if texto_redes != "v9":
        nuevas = []
        for r in lista_redes(texto_redes):
            pes = pesos_de_red(torch.load(os.path.join(checkpoints(2), f"{r}.pt"), map_location="cpu"), 2, 0)
            nuevas.append([(pes[f"a2_r0_W{c}"], pes[f"a2_r0_b{c}"]) for c in range(len(pes) // 2)])
        mod.REDES_2[:] = nuevas
    mod.horizontes.__defaults__ = (K,)
    mod.K_BUSQUEDA = K                       # código con presupuesto de tiempo (9.2): K máximo
    if "PRESUPUESTO" in os.environ:
        mod.PRESUPUESTO_S = float(os.environ["PRESUPUESTO"])
    for idea in IDEAS:
        if idea in os.environ:
            assert hasattr(mod, idea), f"{idea} pedida, pero el código de la candidata no la tiene"
            setattr(mod, idea, int(os.environ[idea]))
    return mod


if __name__ == "__main__":
    texto_redes, K, prueba = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    n, ms = int(sys.argv[4]), int(sys.argv[5])
    torch.set_num_threads(1)
    mod = candidata(texto_redes, K)
    yo = lambda obs, j: mod.snake_agent_2(obs, j)        # firma oficial (enunciado v04)
    ideas = " ".join(f"{i}={getattr(mod, i)}" for i in IDEAS if hasattr(mod, i))
    print(f"candidata: {len(mod.REDES_2)} redes ({texto_redes}), K = {K} {ideas} | {prueba}, {n} partidas, "
          f"max_steps = {ms}", flush=True)
    t0 = time.time()
    if prueba == "cara":
        v9 = cargar_modulo("v9", DIR_V9)
        otro = lambda obs, j: v9.snake_agent_2(obs, j)
        x = enfrentar(yo, otro, n, ms)
        print(f"   contra v9: gana {x['pct_gana']:.1f} % | empate {x['pct_empate']:.1f} % | pierde {x['pct_pierde']:.1f} % "
              f"| frutas {x['frutas_a']:.1f} / {x['frutas_b']:.1f} | errores {mod.ERRORES} / v9 {v9.ERRORES}")
    elif prueba in GRUPOS:
        res = []
        for r in (sys.argv[6].split(",") if len(sys.argv) > 6 else GRUPOS[prueba]):
            x = enfrentar(yo, agente_por_nombre(r), n, ms)
            res.append(x["pct_gana"])
            print(f"   contra {r:>28}: gana {x['pct_gana']:5.1f} % | empate {x['pct_empate']:4.1f} % "
                  f"| pierde {x['pct_pierde']:5.1f} % | frutas {x['frutas_a']:4.1f} / {x['frutas_b']:4.1f}", flush=True)
        print(f"   MEDIA {prueba}: {sum(res) / len(res):.1f} % | errores {mod.ERRORES}")
    else:
        evaluar_grupo(yo, n, ms)
        print(f"   errores {mod.ERRORES}")
    if hasattr(mod, "CORTES"):
        print(f"   cortes por tiempo: {mod.CORTES} (presupuesto {mod.PRESUPUESTO_S} s)")
    print(f"   {time.time() - t0:.0f} s")
