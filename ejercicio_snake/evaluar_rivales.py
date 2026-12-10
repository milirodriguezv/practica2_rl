"""Evaluación independiente del agente 2 de la entrega contra rivales "tipo compañero".

Uso (desde ejercicio_snake/): python3 evaluar_rivales.py RIVAL N_PARTIDAS MAX_STEPS SEMILLA_BASE [CARPETA_AGENTE]
RIVAL: aleatorio | goloso | goloso_espacio | agresivo | espejo. Lado: partida i -> nuestro agente es la serpiente i % 2.
Árbitro con las reglas del enunciado: si muere una, gana la otra; si mueren las dos o se acaba el tiempo,
gana la más larga; misma longitud = pierden las dos.
"""
import sys, os, time, json, random
from collections import deque

AQUI = os.path.dirname(os.path.abspath(__file__))
ENTREGA = sys.argv[5] if len(sys.argv) > 5 else AQUI
sys.path.insert(0, ENTREGA)
sys.path.insert(1, os.path.join(AQUI, "..", "entornos"))
sys.path.insert(2, os.path.join(AQUI, "entornos"))   # en este repo: ejercicio_snake/entornos/
import numpy as np
from double_snake import TwoSnakeGymEnv
import snake_agents as sa

DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]


def cuerpo(obs, j):
    n = int(obs[f"length_{j}"])
    return [tuple(int(v) for v in s) for s in obs[f"snake_body_{j}"][:n]]


def bloqueadas(obs, j):
    """Celdas que matan a la serpiente j en el próximo paso (las colas se liberan)."""
    yo, rv = cuerpo(obs, j), cuerpo(obs, 1 - j)
    return set(yo[:-1]) | set(rv[:-1])


def mover(p, d):
    return (p[0] + DIRS[d][0], p[1] + DIRS[d][1])


def dentro(p, h, w):
    return 0 <= p[0] < h and 0 <= p[1] < w


def seguras(obs, j):
    h, w = int(obs["height"]), int(obs["width"])
    head, d = cuerpo(obs, j)[0], int(obs[f"direction_{j}"])
    bl = bloqueadas(obs, j)
    res = []
    for a in range(3):
        n = mover(head, (d + a - 1) % 4)
        if dentro(n, h, w) and n not in bl:
            res.append((a, n))
    return res


def espacio(inicio, obs, j, extra=()):
    h, w = int(obs["height"]), int(obs["width"])
    bl = bloqueadas(obs, j) | set(extra)
    vis, q = {inicio}, deque([inicio])
    while q:
        p = q.popleft()
        for d in range(4):
            n = mover(p, d)
            if dentro(n, h, w) and n not in bl and n not in vis:
                vis.add(n); q.append(n)
    return len(vis)


def dist_bfs(inicio, meta, obs, j, extra=()):
    h, w = int(obs["height"]), int(obs["width"])
    bl = bloqueadas(obs, j) | set(extra)
    dist, q = {inicio: 0}, deque([inicio])
    while q:
        p = q.popleft()
        if p == meta:
            return dist[p]
        for d in range(4):
            n = mover(p, d)
            if dentro(n, h, w) and n not in bl and n not in dist:
                dist[n] = dist[p] + 1; q.append(n)
    return None


class Aleatorio:
    def __init__(self, rng): self.rng = rng
    def __call__(self, obs, j):
        s = seguras(obs, j)
        return self.rng.choice(s)[0] if s else 1


class Goloso:
    """Camino más corto a la fruta (cuerpos como pared); si no hay, la acción con más espacio."""
    def __init__(self, rng, control_espacio=False, agresivo=False):
        self.rng, self.ce, self.ag = rng, control_espacio, agresivo
    def __call__(self, obs, j):
        s = seguras(obs, j)
        if not s:
            return 1
        fruta = tuple(int(v) for v in obs["fruit"])
        head = cuerpo(obs, j)[0]
        yo_l, rv_l = int(obs[f"length_{j}"]), int(obs[f"length_{1-j}"])
        rv = cuerpo(obs, 1 - j)
        # evitar cabezas del rival si no soy más larga
        if rv and yo_l <= rv_l:
            drv = int(obs[f"direction_{1-j}"])
            peligro = {mover(rv[0], (drv + b - 1) % 4) for b in range(3)}
            s2 = [x for x in s if x[1] not in peligro]
            s = s2 or s
        cand = []
        for a, n in s:
            esp = espacio(n, obs, j, extra=(head,))
            dfr = dist_bfs(n, fruta, obs, j, extra=(head,)) if fruta[0] >= 0 else None
            cand.append((a, n, esp, dfr))
        if self.ag and rv and yo_l > rv_l:
            # perseguir la cabeza del rival
            cand.sort(key=lambda x: (abs(x[1][0]-rv[0][0]) + abs(x[1][1]-rv[0][1]), -x[2]))
            if cand[0][2] >= yo_l:
                return cand[0][0]
        con_fruta = [c for c in cand if c[3] is not None and (not self.ce or c[2] >= yo_l + 1)]
        if con_fruta:
            m = min(c[3] for c in con_fruta)
            return self.rng.choice([c for c in con_fruta if c[3] == m])[0]
        return max(cand, key=lambda c: (c[2], self.rng.random()))[0]


def nuestro(obs, j):
    return sa.snake_agent_2(obs, j)


def fabricar(nombre, rng):
    if nombre == "aleatorio": return Aleatorio(rng)
    if nombre == "goloso": return Goloso(rng)
    if nombre == "goloso_espacio": return Goloso(rng, control_espacio=True)
    if nombre == "agresivo": return Goloso(rng, control_espacio=True, agresivo=True)
    if nombre == "espejo": return nuestro
    raise ValueError(nombre)


def jugar(rival_nombre, semilla, lado, max_steps):
    rng = random.Random(semilla)
    rival = fabricar(rival_nombre, rng)
    env = TwoSnakeGymEnv(rows=8, cols=8, max_steps=max_steps)
    obs, _ = env.reset(seed=semilla)
    tiempos, pasos = [], 0
    while True:
        t = time.perf_counter()
        a_yo = nuestro(obs, lado)
        tiempos.append(time.perf_counter() - t)
        a_rv = rival(obs, 1 - lado)
        acc = [0, 0]; acc[lado] = a_yo; acc[1 - lado] = a_rv
        prev = obs
        obs, r, term, trunc, info = env.step(np.array(acc))
        pasos += 1
        if term or trunc:
            break
    vivo = info["alive"]; sc = info["scores"]
    yo_vivo, rv_vivo = vivo[lado], vivo[1 - lado]
    if yo_vivo and not rv_vivo:
        res, como = "gana", "rival_muere"
    elif rv_vivo and not yo_vivo:
        res, como = "pierde", "muero"
    else:
        causa = "ambos_mueren" if (not yo_vivo and not rv_vivo) else "tiempo"
        if sc[lado] > sc[1 - lado]: res = "gana"
        elif sc[lado] < sc[1 - lado]: res = "pierde"
        else: res = "empate"
        como = causa
    # causa de mi muerte
    causa_muerte = None
    if not yo_vivo:
        h, w = 8, 8
        head = cuerpo(prev, lado)[0]; d = (int(prev[f"direction_{lado}"]) + a_yo - 1) % 4
        n = mover(head, d)
        rvb = cuerpo(prev, 1 - lado)
        n_rv = mover(rvb[0], (int(prev[f"direction_{1-lado}"]) + a_rv - 1) % 4)
        if not dentro(n, h, w): causa_muerte = "borde"
        elif n == n_rv: causa_muerte = "cabeza"
        elif n in set(cuerpo(prev, lado)): causa_muerte = "mi_cuerpo"
        else: causa_muerte = "cuerpo_rival"
    return {"res": res, "como": como, "causa": causa_muerte, "pasos": pasos,
            "frutas": [sc[lado], sc[1 - lado]], "t_max": max(tiempos), "t_med": float(np.mean(tiempos))}


if __name__ == "__main__":
    rival, n, ms, base = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    out = []
    for i in range(n):
        out.append(jugar(rival, base + i, i % 2, ms))
    res = [o["res"] for o in out]
    print(json.dumps({
        "rival": rival, "max_steps": ms, "n": n,
        "gana": res.count("gana") / n, "empata": res.count("empate") / n, "pierde": res.count("pierde") / n,
        "como_no_gana": {k: sum(1 for o in out if o["res"] != "gana" and (o["causa"] or o["como"]) == k)
                         for k in ["borde", "cabeza", "mi_cuerpo", "cuerpo_rival", "tiempo", "ambos_mueren"]},
        "frutas": [float(np.mean([o["frutas"][0] for o in out])), float(np.mean([o["frutas"][1] for o in out]))],
        "pasos_medios": float(np.mean([o["pasos"] for o in out])),
        "t_med_ms": 1000 * float(np.mean([o["t_med"] for o in out])),
        "t_max_ms": 1000 * float(max(o["t_max"] for o in out)),
        "errores": sa.ERRORES,
    }, ensure_ascii=False))
    with open(f"rivales_{rival}_{ms}_{base}.json", "w") as fh:
        json.dump(out, fh)
