# Recherche contextuelle avec attention personnalisée

## Installation
1. Créer un environnement Python 3.8+
2. pip install -r requirements.txt

## Fichiers
- encoder.py : Bi-encodeur (BERT + positional encoding)
- attention.py : couche d'attention croisée personnalisée
- train.py : boucle d'entraînement (margin loss, batch <=16)
- evaluate.py : métriques (MRR, Recall@K), baseline TF-IDF, visualisations

## Exécution (exemples)
- Préparer JSON de documents: docs.json (list of {"id","text","title","abstract"})
- Préparer jeu d'entraînement: labeled_pairs.json (list of (query, pos_doc_text, neg_doc_text))
- Lancer entraînement:
    python train.py
- Évaluer:
    python evaluate.py

## Paramètres
- Batch size maximal: 16
- Seed fixé (42) pour reproductibilité
