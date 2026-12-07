"""
Fase G3 (paso 4b, PLAN.md 6.5): mirar K jugadas por delante.

  estado_desde_obs(obs, yo)            el duelo visto desde mi serpiente, en un formato fácil de simular
  simular_paso(estado, a_mia, a_rival) un paso del duelo con las MISMAS reglas que double_snake.py
  horizontes(obs, yo, K)               para cada acción (izquierda, recto, derecha): cuántas jugadas
                                       (hasta K) aseguro sobrevivir empezando por ella, haga lo que
                                       haga el rival (minimax de supervivencia)

Minimax: en cada jugada yo elijo lo MEJOR para mí y el rival lo PEOR para mí.
  f(estado, a, b, k) = resultado de un paso con mi acción a y la del rival b, quedando k jugadas por mirar:
      0                 si muero (también si morimos los dos y no soy más largo: empate = perder)
      k                 si muere solo el rival (o los dos y soy más largo): gano, no hay nada más que mirar
      1 + V(sig, k − 1) si seguimos los dos
  V(estado, k) = máx. sobre mis acciones a de [mín. sobre las del rival b de f(estado, a, b, k)];  V(·, 0) = 0
  horizonte(a) = mín. sobre b de f(estado, a, b, K)            (un número entre 0 y K)

Poda: en el mínimo sobre b se para en cuanto una respuesta me mata (ya vale 0); en el máximo sobre a,
en cuanto una acción llega al máximo posible (k).

Fruta: cuando una serpiente come, el entorno pone otra al azar en un sitio que no conocemos. En la
simulación, la fruta simplemente desaparece (no se puede volver a comer dentro del horizonte).
"""

import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # ejercicio_snake/
sys.path.insert(0, RAIZ)

from utils.tablero import DIRS

SIN_FRUTA = (-1, -1)


def estado_desde_obs(obs, yo):
    """Diccionario con los cuerpos (listas de celdas, cabeza primero) y direcciones: índice 0 = yo,
    índice 1 = el rival. Más la fruta y el tablero."""
    rival = 1 - yo

    def cuerpo(j):
        n = int(obs[f"length_{j}"])
        return [tuple(int(v) for v in seg) for seg in obs[f"snake_body_{j}"][:n]]

    return {
        "cuerpos": (cuerpo(yo), cuerpo(rival)),
        "dirs": (int(obs[f"direction_{yo}"]), int(obs[f"direction_{rival}"])),
        "fruta": tuple(int(v) for v in obs["fruit"]),
        "h": int(obs["height"]),
        "w": int(obs["width"]),
        "periodic": bool(int(obs["periodic"])),
    }


def simular_paso(e, a_mia, a_rival):
    """Un paso del duelo con las reglas de double_snake.py. Devuelve (estado siguiente, muero, muere_rival).
    Reglas (por orden, como en el entorno):
      1. Las dos cabezas avanzan a la vez en su nueva dirección (dir + acción − 1) % 4.
      2. Cada serpiente come si su cabeza llega a la fruta.
      3. Cuerpos que bloquean: el de cada serpiente entero (cabeza incluida) salvo su cola, que se libera
         si esa serpiente NO come.
      4. Muere quien sale del tablero o entra en un cuerpo que bloquea (el suyo o el del otro). Por la
         regla 3, en un intercambio de celdas cada una entra en la cabeza de la otra: mueren las dos.
      5. Misma celda de destino: sobrevive la más larga; si miden igual, mueren las dos.
    Si alguna muere, el estado siguiente no importa (la partida acaba) y se devuelve None."""
    h, w = e["h"], e["w"]
    nuevas, dentro, dirs = [], [], []
    for j, a in ((0, a_mia), (1, a_rival)):
        d = (e["dirs"][j] + a - 1) % 4
        r, c = e["cuerpos"][j][0]
        r, c = r + DIRS[d][0], c + DIRS[d][1]
        if e["periodic"]:
            r, c = r % h, c % w
        nuevas.append((r, c))
        dentro.append(0 <= r < h and 0 <= c < w)
        dirs.append(d)

    come = [dentro[j] and nuevas[j] == e["fruta"] for j in (0, 1)]
    bloquea = set()
    for j, cuerpo in enumerate(e["cuerpos"]):
        bloquea.update(cuerpo if come[j] else cuerpo[:-1])
    muere = [not dentro[j] or nuevas[j] in bloquea for j in (0, 1)]

    if dentro[0] and dentro[1] and nuevas[0] == nuevas[1]:
        largo_0, largo_1 = len(e["cuerpos"][0]), len(e["cuerpos"][1])
        if largo_0 > largo_1:
            muere[1] = True
        elif largo_1 > largo_0:
            muere[0] = True
        else:
            muere[0] = muere[1] = True

    if muere[0] or muere[1]:
        return None, muere[0], muere[1]
    cuerpos = tuple([nuevas[j]] + (cuerpo if come[j] else cuerpo[:-1]) for j, cuerpo in enumerate(e["cuerpos"]))
    fruta = SIN_FRUTA if (come[0] or come[1]) else e["fruta"]
    return {**e, "cuerpos": cuerpos, "dirs": tuple(dirs), "fruta": fruta}, False, False


def _f(e, a, b, k):
    """Resultado de un paso (mi acción a, la del rival b) con k jugadas por mirar (ver el docstring)."""
    sig, muero, muere_rival = simular_paso(e, a, b)
    if muero and muere_rival:                          # morimos los dos: gana la más larga
        return k if len(e["cuerpos"][0]) > len(e["cuerpos"][1]) else 0
    if muero:
        return 0
    if muere_rival:
        return k
    return 1 + _V(sig, k - 1)


def _peor_respuesta(e, a, k):
    """mín. sobre las 3 acciones del rival de f(e, a, b, k). Para en cuanto una me mata."""
    peor = k
    for b in range(3):
        peor = min(peor, _f(e, a, b, k))
        if peor == 0:
            break
    return peor


def _V(e, k):
    """Jugadas que aseguro sobrevivir (hasta k) eligiendo bien. Para en cuanto una acción llega a k."""
    if k == 0:
        return 0
    mejor = 0
    for a in range(3):
        mejor = max(mejor, _peor_respuesta(e, a, k))
        if mejor == k:
            break
    return mejor


def horizontes(obs, yo, K):
    """[horizonte(izquierda), horizonte(recto), horizonte(derecha)], cada uno entre 0 y K."""
    e = estado_desde_obs(obs, yo)
    return [_peor_respuesta(e, a, K) for a in range(3)]
