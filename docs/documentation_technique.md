# 📚 Documentation Technique - Système IDS Intelligent

## Table des Matières

1. [Architecture du Système](#architecture)
2. [Modules de Données](#modules-données)
3. [Modèles de Détection](#modèles)
4. [Évaluation et Métriques](#évaluation)
5. [Interface Utilisateur](#interface)
6. [Guide d'Installation](#installation)
7. [API Reference](#api)

---

## 1. Architecture du Système {#architecture}

### Vue d'ensemble

```
┌─────────────────────────────────────────────────────────────────┐
│                    IDS INTELLIGENT                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │   Dataset    │──▶│ Prétraitement│──▶│   Modèles    │          │
│  │  CICIDS2017  │  │   Pipeline   │  │    ML/DL     │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│                                              │                   │
│                                              ▼                   │
│                    ┌──────────────┐  ┌──────────────┐          │
│                    │  Évaluation  │◀─│  Prédictions │          │
│                    │   Métriques  │  │              │          │
│                    └──────────────┘  └──────────────┘          │
│                           │                                     │
│                           ▼                                     │
│                    ┌──────────────┐                             │
│                    │  Dashboard   │                             │
│                    │  Streamlit   │                             │
│                    └──────────────┘                             │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### Structure des Fichiers

```
projet_sécurité/
├── src/
│   ├── data/           # Chargement et prétraitement
│   │   ├── loader.py
│   │   ├── preprocessor.py
│   │   └── feature_extractor.py
│   ├── models/         # Modèles ML/DL
│   │   ├── supervised/
│   │   ├── unsupervised/
│   │   └── deep_learning/
│   └── evaluation/     # Métriques
├── app/                # Interface Streamlit
├── notebooks/          # Exploration
├── models/             # Modèles sauvegardés
└── reports/            # Résultats
```

---

## 2. Modules de Données {#modules-données}

### DataLoader (`src/data/loader.py`)

Gère le chargement du dataset CICIDS2017.

```python
from src.data.loader import DataLoader, create_sample_dataset

# Charger depuis des fichiers CSV
loader = DataLoader(data_dir=Path("data/raw"))
df = loader.load_all_files()

# Ou créer un dataset synthétique pour tests
df = create_sample_dataset(n_samples=10000)
```

### DataPreprocessor (`src/data/preprocessor.py`)

Pipeline complet de prétraitement:
- Gestion des valeurs manquantes/infinies
- Suppression des doublons
- Encodage des labels
- Normalisation (StandardScaler)
- Division train/val/test

```python
from src.data.preprocessor import DataPreprocessor

preprocessor = DataPreprocessor()
data = preprocessor.preprocess_pipeline(df, balance=False)

# data contient: X_train, y_train, X_val, y_val, X_test, y_test
```

---

## 3. Modèles de Détection {#modèles}

### Modèles Supervisés

| Modèle | Classe | Fichier |
|--------|--------|---------|
| Random Forest | `RandomForestIDS` | `supervised/random_forest.py` |
| XGBoost | `XGBoostIDS` | `supervised/xgboost_model.py` |
| SVM | `SVMIDS` | `supervised/svm.py` |

**Exemple:**
```python
from src.models.supervised import RandomForestIDS

model = RandomForestIDS()
model.train(X_train, y_train, X_val, y_val)
predictions = model.predict(X_test)
model.save()
```

### Modèles Non Supervisés

| Modèle | Classe | Usage |
|--------|--------|-------|
| Isolation Forest | `IsolationForestIDS` | Détection d'anomalies |
| K-Means | `KMeansIDS` | Clustering |

### Modèles Deep Learning

| Modèle | Classe | Architecture |
|--------|--------|--------------|
| MLP | `MLPIDS` | Dense + Dropout + BatchNorm |
| LSTM | `LSTMIDS` | Bidirectional LSTM |
| Autoencoder | `AutoencoderIDS` | Encoder-Decoder |

---

## 4. Évaluation et Métriques {#évaluation}

### ModelEvaluator (`src/evaluation/metrics.py`)

```python
from src.evaluation.metrics import ModelEvaluator

evaluator = ModelEvaluator(class_names=['Normal', 'Attack'])
metrics = evaluator.evaluate_model(model, X_test, y_test, 'MonModele')
```

### Métriques Calculées

- **Accuracy**: Pourcentage de prédictions correctes
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: Moyenne harmonique Precision/Recall
- **ROC-AUC**: Aire sous la courbe ROC

---

## 5. Interface Utilisateur {#interface}

### Dashboard Streamlit

Lancer le dashboard:
```bash
streamlit run app/main.py
```

Fonctionnalités:
- ✅ Visualisation en temps réel du trafic
- ✅ Distribution des types d'attaques
- ✅ Score d'anomalie par port
- ✅ Table des alertes avec filtrage
- ✅ Export des résultats

---

## 6. Guide d'Installation {#installation}

### Prérequis

- Python 3.9+
- pip ou conda

### Installation

```bash
# 1. Cloner le projet
cd projet_sécurité

# 2. Créer l'environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Lancer les tests
python -m pytest tests/

# 5. Entraîner les modèles
python -m src.models.train_all --sample-size 10000

# 6. Lancer le dashboard
streamlit run app/main.py
```

---

## 7. API Reference {#api}

### Entraînement Complet

```python
from src.models.train_all import ModelTrainer

trainer = ModelTrainer()
trainer.prepare_data(sample_size=10000)
results = trainer.train_all(epochs=20)

print(f"Meilleur modèle: {results['best_model']}")
```

### Prédiction

```python
# Charger un modèle sauvegardé
from src.models import RandomForestIDS

model = RandomForestIDS()
model.load()

# Prédire
predictions = model.predict(X_new)
probabilities = model.predict_proba(X_new)
```

---

## Annexes

### Types d'Attaques Détectées

| Catégorie | Attaques |
|-----------|----------|
| DoS/DDoS | DDoS, DoS Hulk, DoS GoldenEye, DoS slowloris |
| Brute Force | FTP-Patator, SSH-Patator |
| Web Attack | XSS, SQL Injection, Brute Force |
| Reconnaissance | PortScan |
| Botnet | Bot |
| Infiltration | Infiltration |

### Configuration

Modifier `config.py` pour ajuster:
- Paramètres des modèles
- Chemins des données
- Seuils de détection
