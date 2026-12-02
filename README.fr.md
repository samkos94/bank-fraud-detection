[English](README.md) | Français

# Détection de fraude bancaire (hackathon)

Projet réalisé lors d'un hackathon à l'EFREI Paris. L'objectif était de repérer les transactions frauduleuses, puis de présenter les résultats dans un dashboard Streamlit.

## Les données

- 210 000 transactions par carte de 2016 à 2018 pour l'entraînement, avec 56 variables
- seulement 315 fraudes (0,15 %), donc des classes très déséquilibrées
- 90 000 transactions de 2019 à prédire

Chaque transaction contient des infos sur le paiement (montant, heure, puce / piste / en ligne), le marchand, le client (score de crédit, revenus, âge, plafond) et les éventuelles erreurs (mauvais code PIN, CVV erroné, solde insuffisant).

## Ce que j'ai fait

J'ai ajouté des variables qui décrivent l'utilisation habituelle de chaque carte : nombre de transactions, moyenne et écart-type glissants des montants, montant par rapport au plafond. J'ai ensuite entraîné un modèle LightGBM.

Pour la validation, j'ai séparé les données par client (`GroupShuffleSplit`) : le modèle est toujours testé sur des clients qu'il n'a jamais vus. C'est plus exigeant qu'un découpage aléatoire, mais plus proche de la réalité.

## Résultats

Sur la validation, le modèle obtient un ROC-AUC de 0,67 et détecte 35 fraudes sur 76 (rappel de 46 %). La précision est faible, ce qui est normal avec 0,15 % de fraudes : ce genre de score sert surtout à choisir quelles transactions contrôler en premier, pas à bloquer les paiements automatiquement.

Les variables les plus utiles sont le nombre de transactions sur la carte, le score de crédit et la moyenne glissante des montants.

## Le dashboard

`app.py` contient quatre pages : une vue d'ensemble des données, une analyse des transactions (montants, heures, type de paiement, erreurs), la performance du modèle (métriques, matrice de confusion, importance des variables) et les prédictions sur 2019, avec le fichier de soumission à télécharger.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Les fichiers de transactions (`train_enriched.csv` et `eval_enriched.csv`, environ 100 Mo) ne sont pas dans le dépôt.

Fait avec Python, pandas, LightGBM, scikit-learn, Streamlit et Plotly.
