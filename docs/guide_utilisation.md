# 📖 Guide d'Utilisation - IDS Intelligent

## Démarrage Rapide

### 1. Installation

```bash
# Activer l'environnement
cd projet_sécurité
source venv/bin/activate

# Vérifier l'installation
python -c "import src; print('OK')"
```

### 2. Entraîner les Modèles

```bash
# Avec données synthétiques (démo)
python -m src.models.train_all --sample-size 10000 --epochs 20

# Avec dataset réel CICIDS2017
# Placer les CSV dans data/raw/ puis:
python -m src.models.train_all
```

### 3. Lancer le Dashboard

```bash
streamlit run app/main.py
```

Ouvrir dans le navigateur: http://localhost:8501

---

## Utilisation du Dashboard

### Page Principale

1. **Métriques en haut**: Vue d'ensemble (flux total, alertes, score)
2. **Graphique temporel**: Évolution du trafic Normal vs Attaques
3. **Distribution**: Répartition des types de trafic détectés
4. **Score par port**: Identification des ports à risque
5. **Table d'alertes**: Détails des intrusions détectées

### Sidebar (Contrôles)

- **Modèle**: Sélectionner le modèle de détection
- **Simulation**: Ajuster le nombre de flux et le ratio d'attaques
- **Seuils**: Configurer le seuil d'anomalie
- **Export**: Télécharger les alertes en CSV

---

## Utilisation par API

### Prédiction Simple

```python
from src.models import RandomForestIDS
from src.data.preprocessor import DataPreprocessor
import pandas as pd

# Charger le modèle
model = RandomForestIDS()
model.load()

# Préparer les données
preprocessor = DataPreprocessor()
preprocessor.load_preprocessors()

# Prédire
X_new = preprocessor.scaler.transform(new_features)
predictions = model.predict(X_new)
probabilities = model.predict_proba(X_new)

# Interpréter
class_names = preprocessor.label_encoder.classes_
for i, (pred, proba) in enumerate(zip(predictions, probabilities)):
    print(f"Flux {i}: {class_names[pred]} (confiance: {proba.max():.2%})")
```

### Comparaison de Modèles

```python
from src.models.train_all import ModelTrainer

trainer = ModelTrainer()
trainer.prepare_data(sample_size=5000)

# Entraîner uniquement les modèles supervisés
trainer.train_supervised_models(['random_forest', 'xgboost'])

# Évaluer
results = trainer.evaluate_all_models()

# Afficher la comparaison
comparison = trainer.generate_comparison_report(results)
print(comparison)
```

---

## Bonnes Pratiques

### Performance

- **Dataset volumineux**: Utiliser `mini_batch=True` pour K-Means
- **SVM lent**: Limiter `sample_limit` à 20000
- **Deep Learning**: Activer GPU si disponible

### Détection

- **Seuil d'anomalie**: Commencer par 0.7, ajuster selon les faux positifs
- **Modèle recommandé**: XGBoost pour le meilleur compromis vitesse/précision
- **Mise à jour**: Ré-entraîner périodiquement sur de nouvelles données

---

## Dépannage

| Problème | Solution |
|----------|----------|
| `ModuleNotFoundError` | Vérifier que `venv` est activé |
| Modèle non trouvé | Lancer `train_all.py` d'abord |
| Dashboard lent | Réduire `n_samples` |
| Pas de GPU | Le code fonctionne sur CPU |

---

## Contact Support

En cas de problème: vérifier les logs dans `logs/ids.log`
