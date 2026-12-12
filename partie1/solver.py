"""Équilibre de Nash en stratégies mixtes : système d'équations + optimisation.

Inconnues : z = (x, y, u, v), soit m + n + 2 nombres
    x, y : stratégies mixtes des joueurs 1 et 2
    u, v : gains des joueurs 1 et 2 à l'équilibre

Système F(z) = 0 (autant d'équations que d'inconnues) :
    phi(x_i, u - (A y)_i)  = 0    pour chaque ligne i
    phi(y_j, v - (x'B)_j)  = 0    pour chaque colonne j
    somme(x) - 1 = 0  et  somme(y) - 1 = 0

phi(a, b) = a + b - sqrt(a^2 + b^2) est la fonction de Fischer-Burmeister :
    phi(a, b) = 0  <=>  a >= 0, b >= 0 et a*b = 0.
Donc une stratégie jouée (x_i > 0) rapporte exactement u (indifférence au
support), et une stratégie non jouée (x_i = 0) ne rapporte pas plus que u.
Le support n'a pas à être deviné : il se déduit de la solution.

Objectif : minimiser 1/2 ||F(z)||^2 par la méthode de Levenberg-Marquardt,
depuis plusieurs départs aléatoires (l'objectif n'est pas convexe).
"""
import numpy as np

from metrics import normalize, regret


def fischer_burmeister(a, b):
    """phi(a, b) et ses dérivées partielles par rapport à a et b."""
    r = np.hypot(a, b)
    safe = np.where(r > 0, r, 1.0)
    # En (0, 0) phi n'est pas dérivable : on prend un sous-gradient valide.
    ca = np.where(r > 0, a / safe, np.sqrt(0.5))
    cb = np.where(r > 0, b / safe, np.sqrt(0.5))
    return a + b - r, 1 - ca, 1 - cb


def system(A, B, z):
    """Valeur F(z) et jacobienne J(z) du système."""
    m, n = A.shape
    x, y, u, v = z[:m], z[m:m + n], z[-2], z[-1]
    f1, dx, dr = fischer_burmeister(x, u - A @ y)
    f2, dy, ds = fischer_burmeister(y, v - x @ B)
    F = np.concatenate([f1, f2, [x.sum() - 1, y.sum() - 1]])

    J = np.zeros((m + n + 2, m + n + 2))
    J[:m, :m] = np.diag(dx)                    # équations du joueur 1
    J[:m, m:m + n] = -dr[:, None] * A
    J[:m, -2] = dr
    J[m:m + n, m:m + n] = np.diag(dy)          # équations du joueur 2
    J[m:m + n, :m] = -ds[:, None] * B.T
    J[m:m + n, -1] = ds
    J[-2, :m] = 1                              # somme(x) = 1
    J[-1, m:m + n] = 1                         # somme(y) = 1
    return F, J


def levenberg_marquardt(A, B, z, max_iter=200, tol=1e-12):
    """Minimise 1/2 ||F(z)||^2 à partir de z. Renvoie (z, historique)."""
    F, J = system(A, B, z)
    cost, lam = 0.5 * F @ F, 1e-2
    history = [cost]
    for _ in range(max_iter):
        g = J.T @ F                            # gradient de l'objectif
        if np.sqrt(2 * cost) < tol or np.linalg.norm(g) < 1e-14:
            break
        # lam grand : petit pas de gradient ; lam petit : pas de Gauss-Newton.
        step = np.linalg.solve(J.T @ J + lam * np.eye(len(z)), -g)
        F_new, J_new = system(A, B, z + step)
        cost_new = 0.5 * F_new @ F_new
        if cost_new < cost:                    # progrès : pas accepté
            stalled = cost - cost_new < 1e-10 * cost
            z, F, J, cost = z + step, F_new, J_new, cost_new
            lam = max(lam / 5, 1e-15)
            history.append(cost)
            if stalled:
                break                          # minimum local
        else:                                  # échec : pas plus prudent
            lam *= 4
            if lam > 1e12:
                break
    return z, history


def to_probabilities(p):
    """Supprime les erreurs d'arrondi : probabilités >= 0 et de somme 1."""
    p = np.maximum(p, 0)
    return p / p.sum() if p.sum() > 0 else np.full(len(p), 1 / len(p))


# Concentration des départs aléatoires (loi de Dirichlet), utilisée à tour de
# rôle : 1 = uniforme sur le simplexe ; petit = proche des stratégies pures.
# Les départs uniformes seuls échouent sur certains jeux dont l'unique
# équilibre est pur, car ils tombent dans des minimums locaux intérieurs.
ALPHAS = (1.0, 0.3, 0.1)


def solve(A, B, max_starts=200, tol=1e-6, seed=0):
    """Cherche un équilibre de Nash du jeu (A, B).

    Un départ est accepté si son regret, calculé sur les gains ramenés dans
    [0, 1], est < tol. Renvoie un dictionnaire : x, y, u, v (gains d'origine),
    regret, converged, starts (départs utilisés), history (dernier départ
    retenu).
    """
    rng = np.random.default_rng(seed)
    A, B = np.asarray(A, float), np.asarray(B, float)
    An, Bn = normalize(A), normalize(B)
    m, n = A.shape
    best = {"regret": np.inf}

    for start in range(1, max_starts + 1):
        alpha = ALPHAS[(start - 1) % len(ALPHAS)]
        x, y = rng.dirichlet(np.full(m, alpha)), rng.dirichlet(np.full(n, alpha))
        z0 = np.concatenate([x, y, [(An @ y).max(), (x @ Bn).max()]])
        z, history = levenberg_marquardt(An, Bn, z0)
        x, y = to_probabilities(z[:m]), to_probabilities(z[m:m + n])
        r = regret(An, Bn, x, y)
        if r < best["regret"]:
            best = {"x": x, "y": y, "u": x @ A @ y, "v": x @ B @ y,
                    "regret": r, "history": history}
        if r < tol:
            break

    best["converged"] = bool(best["regret"] < tol)
    best["starts"] = start
    return best
