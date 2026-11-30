# TP1 · Apprendre avec PyTorch

Younes Radouani · EMSI Casablanca · 5IA G2

La première partie reprend la démonstration en exécutant `uv run python demo.py` (tenseurs, régression, classification binaire, frontière et sauvegarde du réseau). Pour les quatre exercices de la seconde partie, ouvrir **PyTorch.ipynb**. Avec Python 3.11 et uv, lancer `uv sync --python 3.11` puis `uv run jupyter lab PyTorch.ipynb`. Exécuter les cellules dans l’ordre. Le premier lancement télécharge MNIST.

| Expérience | Résultat à examiner |
|---|---|
| Salaire mensuel (DH) | Coefficients en unités d’origine, MAE, RMSE et prédiction à 7 ans d’ancienneté |
| Iris | Matrices de confusion du modèle linéaire et du MLP sur le même test stratifié |
| MNIST avec un MLP | Cinq époques, précision, rappel, F1 par classe et erreurs illustrées |
| MNIST avec un CNN | Cartes 7 × 7, dropout, comparaison sur le même test et rechargement des poids |

Les données de salaire sont simulées. Les images et les paramètres entraînés restent dans le répertoire de travail après l’exécution.

## Résultats mesurés

Le modèle salarial estime 14 202 DH pour le salarié de l’exemple (7 ans, expertise 4/5). Sa MAE sur le test est de 382 DH. Sur les 30 fleurs du test Iris, le MLP classe correctement 29 fleurs et le modèle linéaire 26. Sur les 10 000 chiffres du test MNIST, le MLP atteint 97,57 % et le CNN 98,77 %. Le CNN commet 120 erreurs de moins dans cette exécution. Les matrices, les exemples mal classés et les courbes figurent dans le notebook.
