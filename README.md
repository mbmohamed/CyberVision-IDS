# 🛡️ IDS Intelligent - Système de Détection d'Intrusions

Système IDS basé sur Machine Learning et Deep Learning pour la détection d'intrusions réseau, entraîné sur le dataset CICIDS2017.

## � Résultats des Modèles

| Modèle | Macro-F1 | Accuracy | Type |
|--------|----------|----------|------|
| **XGBoost** | **98.50%** | 99.96% | Supervisé |
| RandomForest | 98.46% | 99.93% | Supervisé |
| Autoencoder | 71.76% | 88.04% | Anomalie |
| IsolationForest | 62.91% | 82.90% | Anomalie |

> 📌 **Note**: Macro-F1 est la métrique principale pour les données déséquilibrées.

## �📋 Fonctionnalités

- ✅ **Détection multi-classes** : DDoS, PortScan, Brute Force, Web Attacks, Botnet
- ✅ **Modèles supervisés** : XGBoost (class-weighted), RandomForest (balanced_subsample)
- ✅ **Détection d'anomalies** : IsolationForest, Autoencoder
- ✅ **Prétraitement intelligent** : Feature pruning, log transforms, class balancing
- ✅ **Dashboard temps réel** : Interface Streamlit avec alertes et métriques
- ✅ **Architecture SOC** : Ensemble XGBoost + IsolationForest + Autoencoder

## 🚀 Installation

```bash
# Cloner et installer
cd projet_sécurité
python -m venv venv
source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt

# Télécharger le dataset CICIDS2017 dans data/
```

## 📁 Structure du Projet

```
projet_sécurité/
├── app.py              # Dashboard Streamlit
├── train.py            # Script d'entraînement
├── config.py           # Configuration
├── data/               # Dataset CICIDS2017 (CSV)
├── models/             # Modèles sauvegardés (.pkl, .h5)
├── notebooks/          # Demos Jupyter par modèle
│   ├── 01_eda_analysis.ipynb
│   ├── 02_demo_xgboost.ipynb
│   ├── 03_demo_random_forest.ipynb
│   ├── 04_demo_mlp.ipynb
│   ├── 05_demo_autoencoder.ipynb
│   ├── 06_demo_isolation_forest.ipynb
│   ├── 07_demo_kmeans.ipynb
│   └── 08_demo_soc_ensemble.ipynb
├── src/
│   ├── data.py         # DataManager, FeatureAnalyzer
│   ├── models.py       # Tous les modèles ML/DL
│   ├── ensemble.py     # SOCEnsemble
│   └── utils.py        # Métriques, visualisations
└── docs/               # Documentation
```

## 🎯 Utilisation

### Entraînement des modèles
```bash
# Sur données réelles (50k samples par défaut)
python train.py

# Avec options
python train.py --sample-size 100000 --epochs 30 --ensemble

# Avec données synthétiques (tests rapides)
python train.py --synthetic --sample-size 5000
```

### Lancer le dashboard
```bash
streamlit run app.py
```

### Notebooks de démonstration
```bash
jupyter notebook notebooks/
```

## 📈 Améliorations Clés

1. **Class Weighting** : Pondération équilibrée pour classes minoritaires
2. **Feature Engineering** : 
   - Suppression features basse variance
   - Suppression features corrélées (>0.95)
   - Log transforms pour distributions long-tail
3. **Macro-F1** : Métrique principale (pas accuracy)
4. **Early Stopping** : Évite l'overfitting
5. **Chunked Loading** : Lecture par blocs pour économiser la RAM

## 🔮 Perspectives

- [ ] SMOTE/ADASYN pour attaques rares (SQL Injection, XSS)
- [ ] Sliding window LSTM pour séquences temporelles
- [ ] ONNX export pour déploiement production
- [ ] Intégration API REST/gRPC

## 📊 Dataset

**CICIDS2017** - Canadian Institute for Cybersecurity
- ~2.8M flux réseau
- 78 features extraites
- 14 types d'attaques + BENIGN

## 📄 Licence

Projet académique- Mohamed Ben Madhi & Aymen Satouri - Cybersécurité
