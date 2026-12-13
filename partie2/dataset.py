"""Ensemble d'apprentissage : matrices de gains -> équilibres de Nash.

Cinq familles de jeux :
  random    gains uniformes, équilibre calculé par le solveur de la Partie I
  mixed     idem, mais sans aucun équilibre pur (équilibre forcément mixte)
  zero_sum  jeux à somme nulle (B = -A), équilibre calculé par le solveur
  planted   équilibre mixte choisi d'avance, gains construits autour de lui
  classic   jeux classiques à équilibres connus, agrandis avec des stratégies
            strictement dominées (cela ne change pas les équilibres)

Un jeu peut avoir plusieurs équilibres : on en garde jusqu'à K par jeu (tous
les équilibres purs trouvés, plus celui du solveur ou de la construction).

Lancer : python dataset.py   (crée data/train.npz et data/val.npz)
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "partie1"))
from games import classic_games, random_game  # noqa: E402
from metrics import normalize, regret  # noqa: E402
from solver import solve  # noqa: E402

DATA = HERE / "data"
# Toutes les tailles jusqu'à 6x6, puis un échantillon jusqu'à 10x10.
TRAIN_SIZES = [(m, n) for m in range(2, 7) for n in range(2, 7)] + [
    (7, 7), (8, 8), (9, 9), (10, 10), (2, 8), (8, 2), (3, 9), (9, 3), (4, 7),
    (7, 4), (5, 10), (10, 5), (6, 8), (8, 6), (10, 8)]
K = 6                                   # nombre maximal d'équilibres gardés
MIX = {"random": .35, "mixed": .25, "zero_sum": .10, "planted": .20,
       "classic": .10}


def pure_equilibria(A, B):
    """Cases où chaque joueur joue une meilleure réponse à l'autre."""
    best = (A >= A.max(0, keepdims=True)) & (B >= B.max(1, keepdims=True))
    m, n = A.shape
    return [(np.eye(m)[i], np.eye(n)[j]) for i, j in np.argwhere(best)]


def mixed_game(m, n, rng):
    """Jeu aléatoire sans équilibre pur."""
    while True:
        A, B = random_game(m, n, rng)
        if not pure_equilibria(A, B):
            return A, B


def zero_sum_game(m, n, rng):
    A = rng.random((m, n))
    return A, -A


def planted_game(m, n, rng):
    """Construit un jeu dont (x, y) est un équilibre par construction."""
    A, B = random_game(m, n, rng)
    k = rng.integers(1, min(m, n) + 1)
    x, y = np.zeros(m), np.zeros(n)
    x[rng.choice(m, k, replace=False)] = rng.dirichlet(np.ones(k))
    y[rng.choice(n, k, replace=False)] = rng.dirichlet(np.ones(k))
    # Gain 0 dans le support (indifférence), gain négatif en dehors.
    A -= (A @ y + (x == 0) * rng.uniform(0, .5, m))[:, None]
    B -= (x @ B + (y == 0) * rng.uniform(0, .5, n))[None, :]
    return A, B, [(x, y)]


def classic_game(m, n, rng):
    """Jeu classique complété par des stratégies dominées jusqu'à m x n."""
    fits = [g for g in classic_games() if g[1].shape[0] <= m and g[1].shape[1] <= n]
    _, A, B, eqs = fits[rng.integers(len(fits))]
    A, B = normalize(A), normalize(B)
    while A.shape != (m, n):
        add_row = A.shape[1] == n or (A.shape[0] < m and rng.random() < .5)
        if add_row:                     # ligne dominée pour le joueur 1
            k, c = rng.integers(A.shape[0]), A.shape[1]
            A = np.vstack([A, A[k] - rng.uniform(.05, .5, c)])
            B = np.vstack([B, rng.random(c)])
            eqs = [(np.append(x, 0), y) for x, y in eqs]
        else:                           # colonne dominée pour le joueur 2
            k, r = rng.integers(A.shape[1]), A.shape[0]
            B = np.column_stack([B, B[:, k] - rng.uniform(.05, .5, r)])
            A = np.column_stack([A, rng.random(r)])
            eqs = [(x, np.append(y, 0)) for x, y in eqs]
    p, q = rng.permutation(m), rng.permutation(n)
    return A[np.ix_(p, q)], B[np.ix_(p, q)], [(x[p], y[q]) for x, y in eqs]


GENERATORS = {"random": random_game, "mixed": mixed_game,
              "zero_sum": zero_sum_game, "planted": planted_game,
              "classic": classic_game}


def labelled_game(family, m, n, rng):
    """(A, B, équilibres) avec des gains dans [0, 1], ou None si échec."""
    A, B, *known = GENERATORS[family](m, n, rng)
    A, B = normalize(A), normalize(B)
    if known:
        eqs = list(known[0])
    else:
        s = solve(A, B, seed=int(rng.integers(2 ** 31)))
        if not s["converged"]:
            return None
        eqs = [(s["x"], s["y"])]
    for x, y in pure_equilibria(A, B):
        if all(np.abs(x - a).max() + np.abs(y - b).max() > 1e-4 for a, b in eqs):
            eqs.append((x, y))
    eqs = eqs[:K]
    assert all(regret(A, B, x, y) < 1e-6 for x, y in eqs), family
    return A, B, eqs


def make_shape(args):
    """Tous les jeux d'une taille m x n. Renvoie (tableaux, nb d'échecs)."""
    m, n, count, seed = args
    rng = np.random.default_rng([seed, m, n])
    games, families, failures = [], [], 0
    for f, (family, share) in enumerate(MIX.items()):
        for _ in range(round(share * count)):
            g = None
            while g is None:
                g = labelled_game(family, m, n, rng)
                failures += g is None
            games.append(g)
            families.append(f)
    # Moins de K équilibres : on répète le premier (sans effet sur un minimum).
    pad = [eqs + [eqs[0]] * (K - len(eqs)) for _, _, eqs in games]
    out = {"A": [g[0] for g in games], "B": [g[1] for g in games],
           "X": [[e[0] for e in p] for p in pad],
           "Y": [[e[1] for e in p] for p in pad]}
    out = {k: np.array(v, np.float32) for k, v in out.items()}
    out["family"] = np.array(families)
    return (m, n), out, failures


def build(name, per_shape, seed):
    t = time.time()
    with Pool(3) as pool:
        res = pool.map(make_shape, [(m, n, per_shape, seed) for m, n in TRAIN_SIZES],
                       chunksize=1)
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / f"{name}.npz", **{
        f"{m}x{n}_{k}": v for (m, n), out, _ in res for k, v in out.items()})
    total = sum(len(o["A"]) for _, o, _ in res)
    print(f"{name} : {total} jeux, {sum(f for *_, f in res)} échecs du solveur "
          f"(jeux remplacés), {time.time() - t:.0f} s", flush=True)


def load(name):
    """{(m, n): {"A", "B", "X", "Y", "family"}}"""
    d, out = np.load(DATA / f"{name}.npz"), {}
    for key in d.files:
        shape, field = key.split("_")
        out.setdefault(tuple(map(int, shape.split("x"))), {})[field] = d[key]
    return out


if __name__ == "__main__":
    build("val", 100, seed=2)
    build("train", 1000, seed=1)
