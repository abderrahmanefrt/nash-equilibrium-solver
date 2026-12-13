"""Vérifications du modèle et de la perte. Lancer : python tests.py"""
import numpy as np
import torch

from dataset import load
from metrics import regret
from model import LOSSES, NashNet, batch_regret

torch.manual_seed(0)
net = NashNet().double().eval()
A, B = torch.rand(5, 4, 7, dtype=torch.double), torch.rand(5, 4, 7, dtype=torch.double)
x, y = net(A, B)

# 1. Sorties : de vraies probabilités, de la bonne taille.
assert x.shape == (5, 4) and y.shape == (5, 7)
assert torch.allclose(x.sum(1), torch.ones(5).double()) and (x >= 0).all()

# 2. Permuter les stratégies permute la prédiction.
p, q = torch.randperm(4), torch.randperm(7)
xp, yp = net(A[:, p][:, :, q], B[:, p][:, :, q])
assert torch.allclose(xp, x[:, p]) and torch.allclose(yp, y[:, q])

# 3. Transformations qui ne changent pas les équilibres : même prédiction.
x2, y2 = net(3 * A + torch.rand(5, 1, 7), 2 * B + torch.rand(5, 4, 1))
assert torch.allclose(x2, x) and torch.allclose(y2, y)

# 3 bis. Échanger les deux joueurs échange les prédictions.
y3, x3 = net(B.mT, A.mT)
assert torch.allclose(x3, x) and torch.allclose(y3, y)

# 4. Le regret par lot est identique à celui de la Partie I.
r = [regret(*(t[i].detach().numpy() for t in (A, B, x, y))) for i in range(5)]
assert np.allclose(r, batch_regret(A, B, x, y).detach().numpy())

# 5. La perte « combined » est nulle sur tous les équilibres enregistrés.
for d in load("val").values():
    A, B, X, Y = (torch.from_numpy(d[k]).double() for k in "ABXY")
    for k in range(X.shape[1]):
        assert LOSSES["combined"](A, B, X[:, k], Y[:, k], X, Y).max() < 1e-5
print("Tous les tests passent.")
