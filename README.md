# 📰 Détection de fake news par NLP

> Classifier un article de presse comme **fiable** ou **fake news** à partir de son texte, de son titre et de son auteur, avec une vectorisation **TF-IDF** et plusieurs modèles de Machine Learning.

---

## 📊 Résultats

| Modèle | Accuracy | F1-score |
|---|:---:|:---:|
| **SVM linéaire** | **99,7 %** | **99,7 %** |
| Passive Aggressive | 99,5 % | 99,5 % |
| Régression logistique | 99,5 % | 99,5 % |
| Naive Bayes | 98,5 % | 98,5 % |

*Jeu de test : 4 160 articles (20 % des données, séparation stratifiée).*

---

## 🗂️ Données

- **Source** : compétition Kaggle *Fake News* (`train.csv`)
- **20 800 articles** avec les colonnes `title`, `author`, `text` et `label` (1 = fake, 0 = fiable)
- **Classes équilibrées** : 10 387 articles fiables, 10 413 fake news

> Le fichier `train.csv` (environ 100 Mo) n'est pas inclus dans le dépôt. Téléchargez-le sur [Kaggle](https://www.kaggle.com/c/fake-news/data) et placez-le à la racine du projet.

---

## ⚙️ Démarche

```
1. Exploration ──► 2. Nettoyage ──► 3. TF-IDF ──► 4. Modèles ──► 5. Évaluation
```

| Étape | Description |
|---|---|
| **1. Exploration** | Valeurs manquantes, répartition des classes, longueur des textes, mots fréquents. |
| **2. Nettoyage** | Remplissage des valeurs manquantes, suppression des URLs, des chiffres et de la ponctuation, mise en minuscules. |
| **3. Vectorisation** | TF-IDF sur le texte (10 000 mots), le titre (5 000) et l'auteur (5 000), combinés en une matrice creuse. |
| **4. Modèles** | Régression logistique, SVM linéaire, Passive Aggressive, Naive Bayes. |
| **5. Évaluation** | Accuracy, précision, rappel, F1-score, matrice de confusion, analyse d'ablation. |

---

## 🔍 Ce que montrent les données

- **Les fake news sont deux fois plus courtes** : 372 mots en médiane, contre 755 pour les articles fiables.
- **Mots typiques des articles fiables** : *mr*, *said*, *ms*, *president*. On reconnaît le style journalistique classique.
- **Mots typiques des fake news** : *hillary*, *clinton*, *fbi*, *october*, *november*. Beaucoup d'articles du jeu de données portent sur l'élection américaine de 2016.

---

## 🧪 Analyse critique : d'où vient la performance ?

| Informations utilisées | Accuracy (SVM linéaire) |
|---|:---:|
| Titre seul | 93,1 % |
| Texte seul | 95,1 % |
| Texte + titre | 97,7 % |
| Texte + titre + auteur | **99,7 %** |

Le texte seul donne déjà de bons résultats. En revanche, **l'auteur est un raccourci** : 18,5 % des fake news n'ont pas d'auteur, contre 0,25 % des articles fiables. Le score de 99,7 % dépend donc en partie de cet indice, qui n'aurait pas forcément la même valeur sur d'autres sources.

---

## 🚀 Utilisation

```bash
# 1. Cloner le dépôt
git clone https://github.com/<votre-compte>/<nom-du-depot>.git
cd <nom-du-depot>

# 2. Installer les dépendances
pip install pandas numpy scikit-learn scipy matplotlib seaborn

# 3. Placer train.csv à la racine, puis lancer l'entraînement
python entrainement_fake_news.py
```

Les métriques sont enregistrées dans `resultats.json`.

---

## 📁 Structure du projet

```
├── projetml.ipynb               # exploration et visualisations
├── entrainement_fake_news.py    # nettoyage, TF-IDF, entraînement et évaluation
└── README.md
```

---

## 🛠️ Technologies

Python · Pandas · NumPy · Scikit-learn · SciPy · Matplotlib · Seaborn

---

## 🔮 Améliorations possibles
- Tester un modèle Transformer (BERT, DistilBERT).
- Évaluer le modèle sur un autre jeu de données (par exemple ISOT : `Fake.csv` / `True.csv`) pour vérifier qu'il se généralise.
- Créer une petite application web où l'on colle un article pour obtenir une prédiction.

---

## 👩‍💻 Auteure

**Yousra Najjat** · Master Data Science & Big Data (DSBD), Faculté des Sciences Ben M'Sick, Université Hassan II de Casablanca
