#!/usr/bin/env python3
"""Exemple ultra-simple de sentence-transformers.

Trois idées, rien de plus :
1. Le modèle transforme une phrase en une liste de nombres (un vecteur).
2. Deux phrases qui veulent dire la même chose ont des vecteurs proches.
3. On peut donc chercher la phrase la plus proche d'une question.
"""

import numpy as np
from sentence_transformers import SentenceTransformer


def similarite(a, b):
    """Similarité entre deux vecteurs : proche de 1 = même sens, proche de 0 = rien à voir."""
    return (a * b).sum()


def main():
    # 1. Charger le modèle (multilingue : il comprend le français)
    modele = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    # 2. Nos phrases
    phrases = [
        "Le chat dort sur le canapé.",
        "Un félin se repose sur le sofa.",
        "Le train arrive en retard à la gare.",
    ]

    # 3. Une phrase -> un vecteur
    vecteurs = []
    for phrase in phrases:
        vecteur = modele.encode(phrase, normalize_embeddings=True)
        vecteurs.append(vecteur)
        print("«", phrase, "»")
        print("   nombre de dimensions :", len(vecteur))
        print("   premiers nombres :", np.round(vecteur[:4], 2))
        print()

    # 4. Comparer deux phrases
    print("Similarité chat / sofa :", round(similarite(vecteurs[0], vecteurs[1]), 3))
    print("Similarité chat / train :", round(similarite(vecteurs[0], vecteurs[2]), 3))

    # 5. Chercher la phrase la plus proche d'une question
    question = "Un animal se repose"
    vecteur_question = modele.encode(question, normalize_embeddings=True)

    meilleure_phrase = ""
    meilleur_score = -1
    print("\nQuestion :", question)
    for i in range(len(phrases)):
        score = similarite(vecteurs[i], vecteur_question)
        print("  ", round(score, 3), "«", phrases[i], "»")
        if score > meilleur_score:
            meilleur_score = score
            meilleure_phrase = phrases[i]

    print("\nRéponse :", meilleure_phrase)


if __name__ == "__main__":
    main()
