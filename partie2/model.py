"""Réseaux qui prédisent un équilibre de Nash (x, y) à partir de (A, B).

NashNet (v2, modèle final) : réseau récurrent. Chaque stratégie a un vecteur
d'état. À chaque étape, les joueurs proposent des stratégies mixtes, observent
les gains espérés obtenus, puis ajustent leurs états. Les règles d'ajustement
sont apprises.
CellNet (v1, première version) : met à jour les cases du tableau m x n à partir
de résumés de lignes et de colonnes. Gardé pour la comparaison.

Dans les deux cas, les mêmes poids servent à toutes les stratégies, donc :
  - le réseau accepte n'importe quelle taille m x n ;
  - permuter les stratégies du jeu permute la prédiction de la même façon.
Aucun système d'équations n'est résolu et aucun équilibre n'est recherché : le
réseau fait un nombre d'opérations fixé à l'avance.
"""
import torch
from torch import nn


def canonical(A, B):
    """Représentation d'entrée, de taille (S, m, n, 2).

    Ajouter une constante à une colonne de A (ou à une ligne de B) ne change
    pas les équilibres. On code donc chaque gain par son écart à la meilleure
    réponse : 0 = meilleure réponse, négatif = moins bon. On divise ensuite par
    l'écart moyen du joueur pour ne pas dépendre de l'échelle des gains.
    """
    A = A - A.amax(1, keepdim=True)
    B = B - B.amax(2, keepdim=True)
    A = A / A.abs().mean((1, 2), keepdim=True).clamp_min(1e-6)
    B = B / B.abs().mean((1, 2), keepdim=True).clamp_min(1e-6)
    return torch.stack([A, B], -1)


class GameLayer(nn.Module):
    """Échange d'information entre cases d'une même ligne ou colonne.

    Résumés utilisés : moyenne, maximum et moyenne pondérée. Les poids de cette
    dernière sont appris (softmax sur les lignes ou les colonnes) : elle imite
    un gain espéré contre une stratégie mixte de l'adversaire.
    """

    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.row_weight, self.col_weight = nn.Linear(d, 1), nn.Linear(d, 1)
        self.mix = nn.Sequential(nn.Linear(7 * d, 2 * d), nn.GELU(),
                                 nn.Linear(2 * d, d))

    def forward(self, H):                             # H : (S, m, n, d)
        Z = self.norm(H)
        p = self.row_weight(Z.mean(2, keepdim=True)).softmax(1)   # (S, m, 1, 1)
        q = self.col_weight(Z.mean(1, keepdim=True)).softmax(2)   # (S, 1, n, 1)
        rows = [Z.mean(2, keepdim=True), Z.amax(2, keepdim=True),
                (Z * q).sum(2, keepdim=True)]
        cols = [Z.mean(1, keepdim=True), Z.amax(1, keepdim=True),
                (Z * p).sum(1, keepdim=True)]
        return H + self.mix(torch.cat([Z] + [t.expand_as(Z) for t in rows + cols], -1))


class CellNet(nn.Module):
    def __init__(self, d=48, layers=6):
        super().__init__()
        self.inp = nn.Linear(2, d)
        self.layers = nn.ModuleList(GameLayer(d) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.row_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.col_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, A, B):
        """A, B : (S, m, n). Renvoie x : (S, m) et y : (S, n)."""
        H = self.inp(canonical(A, B))
        for layer in self.layers:
            H = layer(H)
        H = self.norm(H)
        r = self.row_head(torch.cat([H.mean(2), H.amax(2)], -1)).squeeze(-1)
        c = self.col_head(torch.cat([H.mean(1), H.amax(1)], -1)).squeeze(-1)
        return r.softmax(-1), c.softmax(-1)


class NashNet(nn.Module):
    """Les deux joueurs partagent les mêmes poids : échanger leurs rôles dans
    le jeu échange exactement les prédictions."""

    def __init__(self, d=64, heads=16):
        super().__init__()
        self.cell = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.init = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)
        # La tête 0 est la réponse ; les autres sont des stratégies « d'essai »
        # que le réseau utilise librement pour sonder le jeu.
        self.heads = nn.Linear(d, heads + 1)
        self.update = nn.Sequential(nn.Linear(d + 4 * (heads + 1), 2 * d),
                                    nn.GELU(), nn.Linear(2 * d, d))

    def start(self, own, opp):
        """État initial de chaque stratégie : résumé de sa ligne de gains."""
        C = self.cell(torch.stack([own, opp], -1))
        return self.init(torch.cat([C.mean(2), C.amax(2)], -1))

    def step(self, state, own, opp, P, Q):
        """own, opp : (S, m, n) mes gains et ceux de l'adversaire.
        P : (S, m, h) mes stratégies, Q : (S, n, h) celles de l'adversaire."""
        U, W = own @ Q, opp @ Q                        # gains espérés
        info = [U - U.amax(1, keepdim=True),           # écart à ma meilleure réponse
                U - (P * U).sum(1, keepdim=True),      # écart à mon gain moyen
                W - (P * W).sum(1, keepdim=True),      # effet sur l'adversaire
                torch.log(P * P.shape[1] + 1e-4)]      # probabilité actuelle
        return state + self.update(torch.cat([self.norm(state)] + info, -1))

    def forward(self, A, B, steps=48, history=False):
        """Renvoie (x, y), ou la liste des (x, y) de chaque étape."""
        a, b = canonical(A, B).unbind(-1)
        r, c = self.start(a, b), self.start(b.mT, a.mT)
        out = []
        for k in range(steps + 1):
            P = self.heads(self.norm(r)).softmax(1)
            Q = self.heads(self.norm(c)).softmax(1)
            out.append((P[..., 0], Q[..., 0]))
            if k < steps:
                r, c = (self.step(r, a, b, P, Q), self.step(c, b.mT, a.mT, Q, P))
        return out if history else out[-1]


def batch_regret(A, B, x, y):
    """Regret total des deux joueurs pour chaque jeu : (S,)."""
    Ay = torch.einsum("smn,sn->sm", A, y)
    xB = torch.einsum("sm,smn->sn", x, B)
    return (Ay.amax(1) - (x * Ay).sum(1)) + (xB.amax(1) - (xB * y).sum(1))


def nearest_distance(x, y, X, Y):
    """Distance au carré à l'équilibre connu le plus proche. X, Y : (S, K, .)"""
    d = ((x[:, None] - X) ** 2).sum(-1) + ((y[:, None] - Y) ** 2).sum(-1)
    return d.amin(1)


def single_distance(x, y, X, Y):
    """Erreur quadratique classique, vers un seul équilibre fixé (le premier)."""
    return ((x - X[:, 0]) ** 2).sum(-1) + ((y - Y[:, 0]) ** 2).sum(-1)


LOSSES = {
    "combined": lambda A, B, x, y, X, Y:
        batch_regret(A, B, x, y) + 0.1 * nearest_distance(x, y, X, Y),
    "regret": lambda A, B, x, y, X, Y: batch_regret(A, B, x, y),
    "mse": lambda A, B, x, y, X, Y: single_distance(x, y, X, Y),
}
