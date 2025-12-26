"""
Configuration du Système de Détection d'Intrusions Intelligente (IDS)
"""
import os
from pathlib import Path

# Répertoires du projet
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Création des répertoires si nécessaire
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Configuration du Dataset CICIDS2017
DATASET_CONFIG = {
    "name": "CICIDS2017",
    "url_base": "https://www.unb.ca/cic/datasets/ids-2017.html",
    "files": [
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        "Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "Monday-WorkingHours.pcap_ISCX.csv",
        "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
        "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "Tuesday-WorkingHours.pcap_ISCX.csv",
        "Wednesday-workingHours.pcap_ISCX.csv",
    ],
    "target_column": "Label",
    "benign_label": "BENIGN",
}

# Labels des attaques (mapping vers catégories)
ATTACK_CATEGORIES = {
    "BENIGN": "Normal",
    "DDoS": "DoS/DDoS",
    "DoS Hulk": "DoS/DDoS",
    "DoS GoldenEye": "DoS/DDoS",
    "DoS slowloris": "DoS/DDoS",
    "DoS Slowhttptest": "DoS/DDoS",
    "Heartbleed": "DoS/DDoS",
    "PortScan": "Reconnaissance",
    "FTP-Patator": "Brute Force",
    "SSH-Patator": "Brute Force",
    "Web Attack – Brute Force": "Web Attack",
    "Web Attack – XSS": "Web Attack",
    "Web Attack – Sql Injection": "Web Attack",
    "Infiltration": "Infiltration",
    "Bot": "Botnet",
}

# Configuration de prétraitement
PREPROCESSING_CONFIG = {
    "test_size": 0.15,
    "validation_size": 0.15,
    "random_state": 42,
    "scaling_method": "standard",  # 'standard', 'minmax', 'robust'
    "handle_infinity": True,
    "handle_missing": "drop",  # 'drop', 'mean', 'median'
}

# Features à exclure (identifiants, timestamps)
EXCLUDED_FEATURES = [
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Timestamp",
    "Label",
]

# Configuration des modèles (Enhanced with class weighting and optimal params)
MODELS_CONFIG = {
    "random_forest": {
        "n_estimators": 500,  # Increased from 100
        "max_depth": 20,
        "min_samples_split": 5,
        "min_samples_leaf": 5,  # Added for stability
        "class_weight": "balanced_subsample",  # Critical for imbalanced data
        "n_jobs": -1,
        "random_state": 42,
    },
    "xgboost": {
        "n_estimators": 200,  # Increased from 100
        "max_depth": 10,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "grow_policy": "lossguide",  # Better for large tabular data
        "max_bin": 128,  # Faster training
        "tree_method": "hist",  # GPU-friendly
        "eval_metric": "mlogloss",  # Proper multiclass metric
        "random_state": 42,
    },
    "svm": {
        "C": 1.0,
        "kernel": "rbf",
        "gamma": "scale",
        "class_weight": "balanced",  # Added class balancing
        "random_state": 42,
    },
    "isolation_forest": {
        "n_estimators": 200,  # Increased from 100
        "contamination": 0.1,
        "max_features": 0.8,  # Feature subsampling
        "random_state": 42,
    },
    "kmeans": {
        "n_clusters": 10,
        "n_init": 10,
        "max_iter": 300,
        "random_state": 42,
    },
    "mlp": {
        "hidden_layers": [256, 128, 64, 32],  # Deeper network
        "dropout_rate": 0.4,
        "epochs": 100,
        "batch_size": 256,
        "learning_rate": 0.001,
    },
    "lstm": {
        "units": 64,
        "dropout_rate": 0.3,
        "epochs": 50,
        "batch_size": 256,
    },
    "autoencoder": {
        "encoding_dim": 16,  # Bottleneck
        "epochs": 100,
        "batch_size": 256,
        "threshold_percentile": 95,
    },
}


# Configuration de l'interface Streamlit
APP_CONFIG = {
    "title": "IDS Intelligent - Détection d'Intrusions",
    "theme": "dark",
    "refresh_rate": 5,  # secondes
    "max_alerts_display": 100,
}

# Configuration des logs
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": BASE_DIR / "logs" / "ids.log",
}
