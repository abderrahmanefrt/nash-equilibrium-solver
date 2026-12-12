"""Validation de la Partie I. Lancer : python tests.py"""
import time

import numpy as np

from games import classic_games, random_game
from metrics import regret
from solver import solve, system


def test_jacobian():
    """Compare la jacobienne à des différences finies."""
    rng = np.random.default_rng(0)
    A, B = random_game(4, 6, rng)
    z, h = rng.random(12), 1e-6
    J = system(A, B, z)[1]
    num = np.column_stack([
        (system(A, B, z + h * e)[0] - system(A, B, z - h * e)[0]) / (2 * h)
        for e in np.eye(12)])
    err = np.abs(J - num).max()
    print(f"1) Jacobienne : écart max avec les différences finies = {err:.1e}")
    assert err < 1e-7


def test_classic_games(seeds=20):
    """Chaque solution doit coïncider avec un équilibre connu du jeu."""
    print(f"\n2) Jeux classiques ({seeds} graines par jeu)")
    for name, A, B, known in classic_games():
        for x, y in known:
            assert regret(A, B, x, y) < 1e-12, f"équilibre connu faux : {name}"
        found, worst = set(), 0.0
        for seed in range(seeds):
            s = solve(A, B, seed=seed)
            dist = [max(np.abs(s["x"] - x).max(), np.abs(s["y"] - y).max())
                    for x, y in known]
            assert s["converged"], name
            found.add(int(np.argmin(dist)))
            worst = max(worst, min(dist))
        print(f"   {name:24s} écart max {worst:.1e}   "
              f"équilibres trouvés {len(found)}/{len(known)}")
        assert worst < 1e-4, name


def test_random_games(games=50):
    """Taux de réussite et temps sur des jeux aléatoires de taille croissante."""
    print(f"\n3) Jeux aléatoires ({games} par taille, au plus 200 départs)")
    print("   taille   réussite   départs (médiane/max)   regret max   temps moyen")
    for m, n in [(2, 2), (3, 3), (3, 7), (5, 5), (10, 10), (8, 15), (20, 20),
                 (30, 30)]:
        rng = np.random.default_rng(1000 * m + n)
        t = time.perf_counter()
        sols = [solve(*random_game(m, n, rng), seed=k) for k in range(games)]
        t = (time.perf_counter() - t) / games
        ok = sum(s["converged"] for s in sols)
        starts = [s["starts"] for s in sols]
        print(f"   {m:2d}x{n:<2d}    {ok:3d}/{games}     "
              f"{np.median(starts):6.1f} / {max(starts):<4d}          "
              f"{max(s['regret'] for s in sols):.1e}     {t:.3f} s", flush=True)


if __name__ == "__main__":
    test_jacobian()
    test_classic_games()
    test_random_games()
