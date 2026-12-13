"""Entraînement du modèle. Exemple : python train.py --loss combined

Reprise automatique : l'état complet est enregistré après chaque époque dans
results/<perte>.ckpt. Si l'entraînement est interrompu, relancer la même
commande reprend à la dernière époque terminée. Un entraînement déjà terminé
n'est pas refait, sauf avec --restart.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from dataset import DATA, HERE, load
from model import LOSSES, NashNet, batch_regret


def tensors(name):
    return {s: {k: torch.from_numpy(d[k]) for k in "ABXY"}
            for s, d in load(name).items()}


def validate(net, val):
    net.eval()
    with torch.no_grad():
        r = torch.cat([batch_regret(d["A"], d["B"], *net(d["A"], d["B"]))
                       for d in val.values()])
    net.train()
    return r.mean().item(), (r < 0.05).float().mean().item()


def training_loss(net, loss_fn, game, steps):
    """Moyenne pondérée de la perte sur les 8 dernières étapes du réseau.

    Le poids augmente vers la fin : la réponse doit s'améliorer puis rester
    stable quand on ajoute des étapes.
    """
    A, B, X, Y = game
    outs = net(A, B, steps=steps, history=True)[-8:]
    w = [0.7 ** (len(outs) - 1 - k) for k in range(len(outs))]
    return sum(wk * loss_fn(A, B, x, y, X, Y).mean()
               for wk, (x, y) in zip(w, outs)) / sum(w)


def train(loss_name, epochs, batch=200, lr=2e-3, seed=0, restart=False):
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    weights, logfile, ckpt = (out / f"{loss_name}.{e}" for e in ("pt", "json", "ckpt"))
    if restart:
        ckpt.unlink(missing_ok=True)
    elif not ckpt.exists() and weights.exists() and logfile.exists() \
            and len(json.loads(logfile.read_text())) == epochs:
        print(f"{loss_name} : déjà entraîné ({epochs} époques). "
              "Ajouter --restart pour recommencer.")
        return

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data, val = tensors("train"), tensors("val")
    net, loss_fn = NashNet(), LOSSES[loss_name]
    # Un lot ne contient que des jeux de même taille : pas de remplissage.
    steps = epochs * sum(-(-len(d["A"]) // batch) for d in data.values())
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps,
                                                pct_start=0.1)
    print(f"perte={loss_name}, {sum(p.numel() for p in net.parameters())} "
          f"paramètres, {steps} pas", flush=True)
    best, log, t = np.inf, [], time.time()
    if ckpt.exists():
        # Fichier créé par ce script : il contient aussi les états aléatoires.
        c = torch.load(ckpt, weights_only=False)
        if c["steps"] != steps:
            raise SystemExit(f"{ckpt.name} vient d'un entraînement de durée "
                             "différente : même --epochs, ou --restart.")
        net.load_state_dict(c["net"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        torch.set_rng_state(c["torch_rng"])
        rng.bit_generator.state = c["numpy_rng"]
        best, log = c["best"], c["log"]
        print(f"reprise après l'époque {len(log)}", flush=True)
    for epoch in range(len(log) + 1, epochs + 1):
        batches = [(s, i) for s, d in data.items()
                   for i in torch.randperm(len(d["A"])).split(batch)]
        rng.shuffle(batches)
        total = 0.0
        for s, i in batches:
            # Nombre d'étapes aléatoire : le réseau n'en dépend pas trop.
            loss = training_loss(net, loss_fn, [data[s][k][i] for k in "ABXY"],
                                 steps=int(rng.integers(12, 25)))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        reg, ok = validate(net, val)
        log.append({"epoch": epoch, "loss": total / len(batches),
                    "val_regret": reg, "val_ok": ok})
        if reg < best:                  # on garde le meilleur sur la validation
            best = reg
            torch.save(net.state_dict(), weights)
        print(f"époque {epoch:3d}  perte {log[-1]['loss']:.4f}  regret val "
              f"{reg:.4f}  (<0.05 : {ok:.1%})  {time.time() - t:.0f} s", flush=True)
        logfile.write_text(json.dumps(log))
        # Écriture puis renommage : une coupure n'abîme pas la sauvegarde.
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "steps": steps, "best": best,
                    "log": log, "torch_rng": torch.get_rng_state(),
                    "numpy_rng": rng.bit_generator.state}, tmp)
        os.replace(tmp, ckpt)
    ckpt.unlink(missing_ok=True)        # terminé : plus besoin de reprendre


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--loss", choices=LOSSES, default="combined")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--restart", action="store_true")
    a = p.parse_args()
    train(a.loss, a.epochs, restart=a.restart)
