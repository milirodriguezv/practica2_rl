"""
Prueba rápida del paso 11, M2 (comprobar la acción elegida con K + 2; PLAN.md, Paso 11).

  1. Con JUGADAS_EXTRA = 0, la entrega decide EXACTAMENTE igual que la de referencia (presupuesto 10 s).
  2. Con JUGADAS_EXTRA = 2 y el presupuesto real (50 ms) y uno bajo (20 ms): tiempo por acción, decisiones
     que cambian frente a M2 apagada (en sombra), cambios hechos por M2, cortes y ERRORES.
  3. Las partidas perdidas de la evaluación externa (evaluar_rivales.py): agresivo 4056 / 4065 / 4068 y
     goloso 2012, con M2 apagada y encendida.

Uso: python3 ejercicio_snake/agente2/test_m2.py --ref CARPETA_REFERENCIA [--n 20]
"""

import argparse
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from agente2.medir_candidata import cargar_modulo
from agente2.test_m1 import sombra

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--n", type=int, default=20, help="partidas por rival")
    a = p.parse_args()

    print("1. JUGADAS_EXTRA = 0 frente a la entrega de referencia (presupuesto 10 s en las dos)")
    nueva, ref = cargar_modulo("nueva", RAIZ), cargar_modulo("ref", a.ref)
    nueva.PRESUPUESTO_S = ref.PRESUPUESTO_S = 10.0
    acc, dist, *_ = sombra(nueva, ref, a.n // 3 + 1)
    print(f"   acciones {acc}, distintas {dist}, ERRORES {nueva.ERRORES} / {ref.ERRORES}", flush=True)

    print("2. M2 frente a M2 apagada (en sombra, mismo presupuesto en las dos)")
    for presupuesto in (0.05, 0.02):
        for extra in (0, 2):
            cand, base = cargar_modulo(f"c{extra}{presupuesto}", RAIZ), cargar_modulo(f"b{extra}{presupuesto}", RAIZ)
            cand.JUGADAS_EXTRA = extra
            cand.PRESUPUESTO_S = base.PRESUPUESTO_S = presupuesto
            acc, dist, media, p99, maximo = sombra(cand, base, a.n)
            print(f"   presupuesto {1000 * presupuesto:.0f} ms, extra {extra}: acciones {acc}, distintas {dist} "
                  f"({100 * dist / acc:.1f} %), cambios de M2 {cand.USOS_EXTRA}, cortes de M2 {cand.CORTES_EXTRA} | "
                  f"tiempo media {media:.1f} ms, p99 {p99:.1f}, máx. {maximo:.1f} | ERRORES {cand.ERRORES}", flush=True)

    print("3. Partidas perdidas de la evaluación externa (presupuesto real)")
    sys.argv = sys.argv[:1]                      # evaluar_rivales lee sys.argv al importarse
    import evaluar_rivales as er
    for extra in (0, 2):
        er.sa.JUGADAS_EXTRA = extra
        for rival, semilla, lado in (("agresivo", 4056, 0), ("agresivo", 4065, 1), ("agresivo", 4068, 0),
                                     ("goloso", 2012, 0)):
            er.sa.reiniciar_memoria()
            r = er.jugar(rival, semilla, lado, 200)
            print(f"   extra {extra}: {rival} {semilla} lado {lado}: {r['res']} ({r['como']}, {r['causa']}) en "
                  f"{r['pasos']} pasos, frutas {r['frutas']}, t_max {1000 * r['t_max']:.1f} ms")
    print(f"   ERRORES: {er.sa.ERRORES}")
