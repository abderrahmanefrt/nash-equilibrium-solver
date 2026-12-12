"""Mesure de la qualité d'un couple de stratégies (x, y)."""
import numpy as np


def normalize(M):
    """Ramène les gains dans [0, 1]. Cela ne change pas les équilibres de Nash."""
    span = M.max() - M.min()
    return (M - M.min()) / span if span > 0 else np.zeros_like(M)


def regret(A, B, x, y):
    """Somme de ce que chaque joueur gagnerait en déviant seul.

    Toujours >= 0, et nul si et seulement si (x, y) est un équilibre de Nash.
    """
    Ay, xB = A @ y, x @ B
    return (Ay.max() - x @ Ay) + (xB.max() - xB @ y)
