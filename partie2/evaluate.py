"""Évaluation sur de nouveaux jeux, de tailles vues puis jamais vues.

Lancer : python evaluate.py [nom du modèle : combined par défaut, ou v1]

On mesure le regret (gains dans [0, 1]) sur deux familles :
  random  gains uniformes
  mixed   sans équilibre pur : le cas difficile
et on compare avec deux références simples :
  uniforme       toutes les stratégies ont la même probabilité
  meilleur pur   le couple de stratégies pures de plus petit regret
"""
import json
import sys
import time

import numpy as np
import torch

from dataset import HERE, classic_games, mixed_game, random_game
from metrics import normalize
from model import CellNet, NashNet, batch_regret

SIZES = [(3, 3), (4, 6), (6, 6), (8, 8), (10, 10),
         (5, 12), (15, 15), (20, 20), (30, 30), (50, 50)]
SEEN = {"v1": 6, "default": 10}         # plus grande taille à l'entraînement


def best_pure_regret(A, B):
    r = (A.amax(1, keepdim=True) - A) + (B.amax(2, keepdim=True) - B)
    return r.amin((1, 2))


def load_net(name="combined"):
    net = CellNet() if name == "v1" else NashNet()
    net.load_state_dict(torch.load(HERE / "results" / f"{name}.pt", weights_only=True))
    return net.eval()


@torch.no_grad()
def main(name="combined", games=300):
    net, table = load_net(name), []
    print("famille  taille  vue | regret moyen : réseau  uniforme  meilleur pur | "
          "réseau <0.05 | ms/jeu")
    for family, make in [("random", random_game), ("mixed", mixed_game)]:
        for m, n in SIZES:
            rng = np.random.default_rng([99, m, n])     # graine jamais utilisée
            G = [make(m, n, rng) for _ in range(games)]
            A, B = (torch.tensor(np.array([normalize(g[k]) for g in G]),
                                 dtype=torch.float32) for k in (0, 1))
            t = time.perf_counter()
            x, y = net(A, B)
            ms = 1000 * (time.perf_counter() - t) / games
            r = batch_regret(A, B, x, y)
            u = batch_regret(A, B, torch.full_like(x, 1 / m), torch.full_like(y, 1 / n))
            row = {"family": family, "m": m, "n": n, "seen": max(m, n) <= SEEN.get(name, SEEN["default"]),
                   "net": r.mean().item(), "uniform": u.mean().item(),
                   "pure": best_pure_regret(A, B).mean().item(),
                   "ok": (r < 0.05).float().mean().item(), "ms": ms}
            table.append(row)
            print(f"{family:7s}  {m:2d}x{n:<2d}   {'oui' if row['seen'] else 'non'} | "
                  f"{row['net']:22.4f}  {row['uniform']:8.4f}  {row['pure']:12.4f} | "
                  f"{row['ok']:12.1%} | {ms:.2f}", flush=True)
    (HERE / "results" / f"eval_{name}.json").write_text(json.dumps(table))

    print("\nJeux classiques (présents à l'entraînement, donc à titre d'illustration)")
    for title, A, B, _ in classic_games():
        A, B = (torch.tensor(normalize(M), dtype=torch.float32)[None] for M in (A, B))
        x, y = net(A, B)
        print(f"  {title:24s} x={x[0].numpy().round(3)} y={y[0].numpy().round(3)} "
              f"regret={batch_regret(A, B, x, y).item():.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
