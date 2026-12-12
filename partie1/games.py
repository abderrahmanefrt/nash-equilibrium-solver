"""Jeux à deux joueurs : jeux classiques à équilibres connus et jeux aléatoires.

Un jeu est un couple de matrices (A, B) de taille m x n :
A[i, j] = gain du joueur 1 et B[i, j] = gain du joueur 2 quand le joueur 1
joue la ligne i et le joueur 2 la colonne j.
"""
import numpy as np


def classic_games():
    """Liste de (nom, A, B, équilibres), où équilibres = tous les (x, y) connus."""
    t = 1 / 3
    games = [
        ("Dilemme du prisonnier",
         [[3, 0], [5, 1]], [[3, 5], [0, 1]],
         [([0, 1], [0, 1])]),
        ("Pile ou face",
         [[1, -1], [-1, 1]], [[-1, 1], [1, -1]],
         [([.5, .5], [.5, .5])]),
        ("Bataille des sexes",
         [[2, 0], [0, 1]], [[1, 0], [0, 2]],
         [([1, 0], [1, 0]), ([0, 1], [0, 1]), ([2 * t, t], [t, 2 * t])]),
        ("Chasse au cerf",
         [[4, 0], [3, 2]], [[4, 3], [0, 2]],
         [([1, 0], [1, 0]), ([0, 1], [0, 1]), ([2 * t, t], [2 * t, t])]),
        ("Pierre-feuille-ciseaux",
         [[0, -1, 1], [1, 0, -1], [-1, 1, 0]],
         [[0, 1, -1], [-1, 0, 1], [1, -1, 0]],
         [([t, t, t], [t, t, t])]),
        # Pierre-feuille-ciseaux plus une 4e ligne dominée, jamais jouée :
        # teste le cas d'une stratégie hors du support (jeu rectangulaire 4x3).
        ("PFC + ligne dominée",
         [[0, -1, 1], [1, 0, -1], [-1, 1, 0], [-2, -2, -2]],
         [[0, 1, -1], [-1, 0, 1], [1, -1, 0], [0, 0, 0]],
         [([t, t, t, 0], [t, t, t])]),
    ]
    return [(name, np.array(A, float), np.array(B, float),
             [(np.array(x, float), np.array(y, float)) for x, y in eqs])
            for name, A, B, eqs in games]


def random_game(m, n, rng):
    """Jeu aléatoire m x n, gains indépendants et uniformes dans [0, 1]."""
    return rng.random((m, n)), rng.random((m, n))
