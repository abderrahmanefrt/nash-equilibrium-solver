# nash-equilibrium-solver

Calcul et prédiction d'équilibres de Nash en stratégies mixtes pour des jeux à deux joueurs.

Projet TP du module **Théorie des jeux** (Master 2 Informatique Visuelle, 2026/2027). Il comporte deux parties :

- **Partie I** : calculer un équilibre en résolvant un système d'équations par une méthode d'optimisation.
- **Partie II** : prédire un équilibre directement à partir des matrices de gains, avec un réseau de neurones.

## Notions

Un jeu est donné par deux matrices de gains **A** et **B** de taille m × n. Le joueur 1 choisit une ligne, le joueur 2 une colonne. Une stratégie mixte est une distribution de probabilité : **x** sur les lignes, **y** sur les colonnes.

(x, y) est un **équilibre de Nash** si aucun joueur ne peut gagner plus en changeant seul de stratégie. Pour mesurer la distance à l'équilibre, on utilise le **regret**, c'est-à-dire ce que chaque joueur gagnerait en déviant :

```
regret(x, y) = [max(A y) − xᵀA y] + [max(xᵀB) − xᵀB y]
```

Le regret est toujours ≥ 0, et il vaut 0 **si et seulement si** (x, y) est un équilibre de Nash. Tous les résultats ci-dessous sont des regrets calculés avec des gains ramenés dans [0, 1].

## Installation

Python 3.12, NumPy et PyTorch (le processeur suffit, pas besoin de GPU).

```bash
pip install numpy torch
```

## Partie I : résolution par optimisation

### Le système d'équations

Inconnues : z = (x, y, u, v), où u et v sont les gains des deux joueurs à l'équilibre, soit m + n + 2 inconnues.

À l'équilibre, chaque stratégie i du joueur 1 vérifie :

- si elle est jouée (xᵢ > 0), elle rapporte exactement u : c'est l'**indifférence au support** ;
- si elle n'est pas jouée (xᵢ = 0), elle ne rapporte pas plus que u.

La fonction de **Fischer-Burmeister** φ(a, b) = a + b − √(a² + b²) regroupe ces deux cas en une seule équation, car φ(a, b) = 0 ⇔ a ≥ 0, b ≥ 0 et ab = 0. On obtient un système carré :

| Équations | Nombre |
|---|---|
| φ(xᵢ, u − (Ay)ᵢ) = 0 | m |
| φ(yⱼ, v − (xᵀB)ⱼ) = 0 | n |
| Σx = 1 et Σy = 1 | 2 |

**Avantage :** le support n'a pas à être deviné, il se déduit de la solution.

### La méthode

On minimise ½‖F(z)‖² par la méthode de **Levenberg-Marquardt**, codée à la main avec une jacobienne exacte. Cette méthode est prudente loin de la solution, comme une descente de gradient, et généralement très rapide près d'elle, comme Gauss-Newton.

L'objectif n'est pas convexe. On relance donc depuis **plusieurs départs aléatoires**, en alternant départs uniformes et départs proches des stratégies pures, jusqu'à obtenir un regret < 10⁻⁶.

### Résultats

```bash
cd partie1
python tests.py
```

- **Jacobienne :** elle coïncide avec les différences finies (écart 5 × 10⁻¹⁰).
- **Jeux classiques :** prisonnier, pile ou face, bataille des sexes, chasse au cerf, pierre-feuille-ciseaux, et pierre-feuille-ciseaux avec une stratégie dominée. Les solutions coïncident avec les équilibres connus à 10⁻¹² près. Pour la bataille des sexes et la chasse au cerf, les 3 équilibres sont retrouvés selon le départ.
- **Jeux aléatoires** (50 jeux par taille) :

| Taille | Réussite | Départs (médiane / max) | Temps moyen |
|---|---|---|---|
| 2×2 | 50/50 | 1 / 4 | 0,004 s |
| 5×5 | 50/50 | 1 / 27 | 0,03 s |
| 10×10 | 50/50 | 2 / 15 | 0,06 s |
| 20×20 | 50/50 | 5 / 24 | 0,5 s |
| 30×30 | 50/50 | 13,5 / 64 | 1,8 s |

**Limites :**
- La méthode trouve un équilibre par exécution, pas tous.
- La convergence n'est pas garantie en théorie, et le nombre de départs augmente avec la taille.

## Partie II : prédiction par réseau de neurones

### Les données

```bash
cd partie2
python dataset.py
```

Cette commande crée 40 000 jeux d'entraînement et 4 000 de validation, de 2×2 à 10×10, répartis en cinq familles :

| Famille | Part | Équilibre |
|---|---|---|
| Aléatoires | 35 % | calculé par le solveur de la Partie I |
| Sans équilibre pur | 25 % | calculé par le solveur (forcément mixte) |
| À somme nulle | 10 % | calculé par le solveur |
| Équilibre construit | 20 % | choisi d'avance, gains construits autour de lui |
| Jeux classiques | 10 % | connu, jeu agrandi avec des stratégies strictement dominées |

Chaque jeu garde jusqu'à 6 équilibres (tous les équilibres purs, plus celui du solveur ou de la construction). Tous sont vérifiés par leur regret.

### Les tailles variables

Le modèle `NashNet` ([partie2/model.py](partie2/model.py)) est **récurrent**. Chaque stratégie a un vecteur d'état. À chaque étape, les joueurs proposent des stratégies mixtes, observent les gains espérés obtenus, puis ajustent leur état avec une **règle apprise**, la même pour toutes les stratégies et toutes les étapes.

Conséquences :
- il accepte **n'importe quelle taille** m × n, sans remplissage ;
- permuter les stratégies permute la prédiction, et échanger les joueurs échange les prédictions ;
- il a 43 281 paramètres et fait 48 étapes en prédiction.

En entrée, chaque gain est codé par son écart à la meilleure réponse, puis normalisé. Le modèle ne dépend donc ni de l'échelle des gains ni des constantes qui ne changent pas les équilibres.

Le réseau ne résout aucun système d'équations : il fait un nombre d'opérations fixé à l'avance.

### La fonction de perte

```
perte = regret(x̂, ŷ) + 0,1 × distance à l'équilibre connu le plus proche
```

Un jeu peut avoir plusieurs équilibres. Une erreur quadratique vers un seul équilibre peut pénaliser une réponse correcte, et pousser le réseau vers une moyenne d'équilibres qui n'est pas un équilibre. Le regret, lui, accepte n'importe quel équilibre.

### Entraînement et évaluation

```bash
python tests.py                     # vérifications du modèle et de la perte
python train.py --loss combined     # ou mse, ou regret
python evaluate.py combined
```

L'entraînement prend environ 45 minutes sur processeur. Il reprend automatiquement après une interruption : il suffit de relancer la même commande. Les modèles entraînés sont fournis dans `partie2/results/`.

L'évaluation porte sur 300 nouveaux jeux par ligne, générés avec des graines jamais utilisées. Les tailles marquées * n'ont jamais été vues à l'entraînement. On compare avec deux références :
- **uniforme** : toutes les stratégies ont la même probabilité ;
- **meilleur pur** : le couple de stratégies pures de plus petit regret.

Regret moyen, et entre parenthèses la part des jeux avec un regret < 0,05 :

| Jeux | Taille | **Réseau** | Uniforme | Meilleur pur |
|---|---|---|---|---|
| Aléatoires | 3×3 | **0,0006** (100,0 %) | 0,360 | 0,028 |
| | 10×10 | **0,0046** (98,3 %) | 0,289 | 0,009 |
| | 15×15 * | **0,0098** (95,3 %) | 0,258 | 0,011 |
| | 30×30 * | 0,0250 (81,3 %) | 0,213 | **0,005** |
| | 50×50 * | 0,0439 (59,3 %) | 0,182 | **0,002** |
| Sans équilibre pur | 3×3 | **0,0029** (99,7 %) | 0,309 | 0,118 |
| | 10×10 | **0,0084** (97,3 %) | 0,285 | 0,038 |
| | 15×15 * | **0,0153** (93,3 %) | 0,258 | 0,027 |
| | 30×30 * | 0,0282 (78,0 %) | 0,214 | **0,014** |
| | 50×50 * | 0,0455 (58,7 %) | 0,183 | **0,007** |

### Comparaisons

**Première version contre version finale.** La première version (`CellNet`, entraînée jusqu'à 6×6) se dégradait vite sur les grandes tailles. Le passage au modèle récurrent, avec des données jusqu'à 10×10, divise le regret par 3 à 6 sur les tailles de 15×15 à 50×50, avec 5 fois moins de paramètres. Comme l'architecture et les données ont changé en même temps, la part exacte de chacune n'est pas mesurée.

**Les trois pertes** (même modèle, mêmes données, 30 époques chacun) :

| Jeux | Taille | Erreur quadratique seule | Regret seul | Combinée |
|---|---|---|---|---|
| Aléatoires | 6×6 | 0,084 | 0,0018 | 0,0016 |
| | 15×15 * | 0,139 | 0,0103 | 0,0098 |
| | 50×50 * | 0,125 | 0,0391 | 0,0439 |
| Sans équilibre pur | 6×6 | 0,055 | 0,0045 | 0,0049 |
| | 15×15 * | 0,130 | 0,0137 | 0,0153 |
| | 50×50 * | 0,124 | 0,0394 | 0,0455 |

- L'erreur quadratique seule donne un regret 10 à 50 fois plus élevé : viser un seul équilibre ne convient pas quand il y en a plusieurs.
- C'est le regret qui fait marcher l'apprentissage. Le terme de distance n'apporte pas de gain mesurable, et les écarts entre « regret seul » et « combinée » restent dans la marge d'un seul entraînement.

### Limites

- À partir de 20×20 à 30×30 selon la famille, la simple recherche du meilleur couple pur fait mieux que le réseau. Elle est forte sur les grands jeux aléatoires, où un couple pur proche de l'équilibre existe presque toujours.
- Le réseau traite les deux joueurs de façon symétrique. Sur la bataille des sexes, il vise l'équilibre mixte et l'approche avec un regret de 0,02.
- Chaque modèle n'a été entraîné qu'une seule fois : les petits écarts entre modèles ne sont pas significatifs.

## Structure

```
partie1/
  games.py      jeux classiques à équilibres connus et jeux aléatoires
  metrics.py    regret et normalisation des gains
  solver.py     système de Fischer-Burmeister et Levenberg-Marquardt
  tests.py      validation
partie2/
  dataset.py    génération et résolution des jeux
  model.py      NashNet (modèle final), CellNet (première version), pertes
  train.py      entraînement avec reprise automatique
  evaluate.py   évaluation et comparaison avec les références
  tests.py      vérifications du modèle et de la perte
  results/      modèles entraînés (.pt), journaux et évaluations (.json)
```
