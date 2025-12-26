"""
Module de gestion des données (Chargement, Prétraitement, Features, EDA)
Enhanced with feature analysis, class weighting, and stability checks
"""
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import logging
import joblib
import warnings
from config import DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, DATASET_CONFIG, ATTACK_CATEGORIES, EXCLUDED_FEATURES, MODELS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureAnalyzer:
    """Analyse des features pour EDA et preprocessing intelligent"""
    
    def __init__(self, df, target_col='Label'):
        self.df = df
        self.target_col = target_col
        self._numeric_cols = [c for c in df.columns if df[c].dtype in [np.float64, np.int64, np.float32, np.int32] 
                              and c != target_col]
    
    def get_class_distribution(self):
        """Retourne la distribution des classes avec pourcentages"""
        counts = self.df[self.target_col].value_counts()
        percentages = (counts / len(self.df) * 100).round(2)
        return pd.DataFrame({'count': counts, 'percentage': percentages})
    
    def get_low_variance_features(self, threshold=1e-5):
        """Trouve les features avec variance < threshold (quasi-constantes)"""
        variances = self.df[self._numeric_cols].var()
        return variances[variances < threshold].index.tolist()
    
    def get_binary_skewed_features(self, skew_threshold=0.99):
        """Trouve les features binaires avec > skew_threshold% même valeur"""
        skewed = []
        for col in self._numeric_cols:
            unique_vals = self.df[col].nunique()
            if unique_vals == 2:  # Binary features
                mode_pct = self.df[col].value_counts(normalize=True).max()
                if mode_pct > skew_threshold:
                    skewed.append(col)
        return skewed
    
    def get_correlated_features(self, threshold=0.95):
        """Trouve les paires de features très corrélées (>threshold)"""
        corr = self.df[self._numeric_cols].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        drop_cols = [c for c in upper.columns if any(upper[c] > threshold)]
        return drop_cols
    
    def get_long_tailed_features(self, skewness_threshold=2.0):
        """Identifie les features à distribution long-tail (pour log transform)"""
        long_tailed = []
        for col in self._numeric_cols:
            if self.df[col].min() >= 0:  # Only positive features can be log-transformed
                skew = self.df[col].skew()
                if abs(skew) > skewness_threshold:
                    long_tailed.append((col, skew))
        return long_tailed
    
    def get_feature_summary(self):
        """Résumé complet de l'analyse des features"""
        return {
            'total_features': len(self._numeric_cols),
            'low_variance': len(self.get_low_variance_features()),
            'binary_skewed': len(self.get_binary_skewed_features()),
            'highly_correlated': len(self.get_correlated_features()),
            'long_tailed': len(self.get_long_tailed_features()),
            'class_distribution': self.get_class_distribution()
        }


class DataManager:
    """Gestionnaire unique pour le chargement et le prétraitement"""
    
    def __init__(self):
        self.scaler = None
        self.label_encoder = None
        self.feature_names = None
        self.class_weights = None
        self.dropped_features = []
        
    def load_data(self, sample_size=None, use_synthetic=False, max_files=None, chunk_size=50000):
        """
        Charge les données depuis le dossier data/raw avec lecture par chunks pour éviter la surcharge RAM.
        
        Args:
            sample_size: Si spécifié, échantillonne ce nombre de lignes du dataset complet
            use_synthetic: Force l'utilisation de données synthétiques (pour tests rapides)
            max_files: Limite le nombre de fichiers CSV à charger (pour tests rapides)
            chunk_size: Taille des chunks pour la lecture (default: 50000 lignes)
        
        Returns:
            DataFrame avec les données
        """
        # Option pour forcer les données synthétiques
        if use_synthetic:
            logger.info("Utilisation de données synthétiques (use_synthetic=True)")
            return self._create_synthetic_data(sample_size or 10000)
        
        # Chercher les fichiers CSV réels (plusieurs emplacements possibles)
        csv_files = list((RAW_DATA_DIR / "archive").glob("*.csv"))
        if not csv_files:
            csv_files = list(RAW_DATA_DIR.glob("*.csv"))
        if not csv_files:
            csv_files = list(DATA_DIR.glob("*.csv"))  # Check data/ directly
        
        if not csv_files:
            logger.warning("Aucun fichier CSV trouvé, génération de données synthétiques.")
            return self._create_synthetic_data(sample_size or 10000)
        
        # Limiter le nombre de fichiers si spécifié
        if max_files and max_files < len(csv_files):
            csv_files = csv_files[:max_files]
            logger.info(f"Chargement limité à {max_files} fichiers")
        
        logger.info(f"Chargement de {len(csv_files)} fichiers CSV (chunks de {chunk_size:,} lignes)...")
        
        # Si sample_size est spécifié, on échantillonne au fur et à mesure
        target_per_file = (sample_size // len(csv_files)) + 1 if sample_size else None
        
        sampled_dfs = []
        total_rows_read = 0
        total_rows_sampled = 0
        
        for f in tqdm(csv_files, desc="Chargement"):
            file_samples = []
            file_rows = 0
            
            try:
                # Lecture par chunks pour économiser la RAM
                for chunk in pd.read_csv(f, encoding='utf-8', low_memory=False, chunksize=chunk_size):
                    # Normalize column names (some have leading spaces)
                    chunk.columns = chunk.columns.str.strip()
                    file_rows += len(chunk)
                    
                    if sample_size:
                        # Échantillonnage proportionnel par chunk
                        if target_per_file and len(file_samples) < target_per_file:
                            # Frac à prendre de ce chunk
                            needed = target_per_file - sum(len(s) for s in file_samples)
                            frac = min(1.0, needed / len(chunk) * 1.5)  # 1.5x pour assurer assez de samples
                            if frac > 0:
                                sampled = chunk.sample(frac=min(frac, 1.0), random_state=42)
                                file_samples.append(sampled)
                    else:
                        # Pas d'échantillonnage, garder tout (attention RAM!)
                        file_samples.append(chunk)
                    
                    # Early stop si on a assez de samples pour ce fichier
                    if sample_size and sum(len(s) for s in file_samples) >= target_per_file:
                        break
                
                if file_samples:
                    file_df = pd.concat(file_samples, ignore_index=True)
                    # Limit to target if oversampled
                    if target_per_file and len(file_df) > target_per_file:
                        file_df = file_df.sample(n=target_per_file, random_state=42)
                    sampled_dfs.append(file_df)
                    total_rows_sampled += len(file_df)
                
                total_rows_read += file_rows
                logger.info(f"  {f.name}: {file_rows:,} lignes lues, {len(file_df) if file_samples else 0:,} échantillonnées")
                
            except Exception as e:
                logger.error(f"Erreur {f}: {e}")
        
        if not sampled_dfs:
            logger.warning("Aucune donnée chargée, utilisation de données synthétiques")
            return self._create_synthetic_data(sample_size or 10000)
        
        df = pd.concat(sampled_dfs, ignore_index=True)
        
        # Ajustement final si on a trop ou pas assez
        if sample_size:
            if len(df) > sample_size:
                # Échantillonnage stratifié final
                try:
                    from sklearn.model_selection import train_test_split
                    df, _ = train_test_split(df, train_size=sample_size, 
                                              stratify=df['Label'], random_state=42)
                except ValueError:
                    df = df.sample(n=sample_size, random_state=42)
        
        logger.info(f"Total: {total_rows_read:,} lignes lues, {len(df):,} conservées")
        
        return df

    def analyze_features(self, df, target_col='Label'):
        """Effectue l'analyse EDA des features"""
        analyzer = FeatureAnalyzer(df, target_col)
        return analyzer.get_feature_summary()
    
    def drop_unstable_features(self, df, drop_low_var=True, drop_correlated=True, 
                               var_threshold=1e-5, corr_threshold=0.95):
        """Supprime les features instables (basse variance, très corrélées)"""
        exclude = set(EXCLUDED_FEATURES + ['Label', 'Category', 'is_attack'])
        numeric_cols = [c for c in df.columns if c not in exclude and df[c].dtype in [np.float64, np.int64]]
        
        to_drop = []
        
        if drop_low_var:
            variances = df[numeric_cols].var()
            low_var = variances[variances < var_threshold].index.tolist()
            to_drop.extend(low_var)
            if low_var:
                logger.info(f"Dropped {len(low_var)} low-variance features")
        
        if drop_correlated:
            remaining_cols = [c for c in numeric_cols if c not in to_drop]
            corr = df[remaining_cols].corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            corr_drop = [c for c in upper.columns if any(upper[c] > corr_threshold)]
            to_drop.extend(corr_drop)
            if corr_drop:
                logger.info(f"Dropped {len(corr_drop)} highly-correlated features")
        
        self.dropped_features = list(set(to_drop))
        return df.drop(columns=self.dropped_features, errors='ignore')
    
    def apply_log_transforms(self, df, features=None, auto_detect=True, skewness_threshold=2.0):
        """Applique log1p aux features long-tail"""
        if features is None and auto_detect:
            exclude = set(EXCLUDED_FEATURES + ['Label', 'Category', 'is_attack'])
            numeric_cols = [c for c in df.columns if c not in exclude and df[c].dtype in [np.float64, np.int64]]
            features = []
            for col in numeric_cols:
                if df[col].min() >= 0 and abs(df[col].skew()) > skewness_threshold:
                    features.append(col)
        
        if features:
            logger.info(f"Applying log1p to {len(features)} long-tailed features")
            for col in features:
                df[col] = np.log1p(df[col])
        
        return df
    
    def compute_class_weights(self, y):
        """Calcule les poids de classe pour équilibrage"""
        classes = np.unique(y)
        weights = compute_class_weight('balanced', classes=classes, y=y)
        self.class_weights = dict(zip(classes, weights))
        return self.class_weights
    
    def get_sample_weights(self, y):
        """Génère les poids par échantillon basés sur les class_weights"""
        if self.class_weights is None:
            self.compute_class_weights(y)
        return np.array([self.class_weights[label] for label in y])

    def preprocess(self, df, target_col='Label', clean_features=True, apply_log=False, 
                   time_based_split=False):
        """Pipeline complet de prétraitement avec options avancées"""
        # 1. Nettoyage
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        df = df.drop_duplicates()
        
        # 2. Feature cleaning (optionnel)
        if clean_features:
            df = self.drop_unstable_features(df)
        
        # 3. Log transforms (optionnel)
        if apply_log:
            df = self.apply_log_transforms(df)
        
        # 4. Features & Target
        exclude = set(EXCLUDED_FEATURES + [target_col, 'Category', 'is_attack'])
        feature_cols = [c for c in df.columns if c not in exclude and df[c].dtype in [np.float64, np.int64]]
        self.feature_names = feature_cols
        
        X = df[feature_cols].values
        y = df[target_col].values
        
        # 5. Encodage
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        
        # 6. Split (time-based ou stratifié)
        if time_based_split and 'Timestamp' in df.columns:
            # Preserve temporal order
            n = len(X)
            train_end = int(n * 0.7)
            val_end = int(n * 0.85)
            X_train, y_train = X[:train_end], y_encoded[:train_end]
            X_val, y_val = X[train_end:val_end], y_encoded[train_end:val_end]
            X_test, y_test = X[val_end:], y_encoded[val_end:]
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_encoded, test_size=0.3, stratify=y_encoded, random_state=42
            )
            X_val, X_test, y_val, y_test = train_test_split(
                X_test, y_test, test_size=0.5, stratify=y_test, random_state=42
            )
        
        # 7. Scaling
        self.scaler = StandardScaler()
        X_train = self.scaler.fit_transform(X_train)
        X_val = self.scaler.transform(X_val)
        X_test = self.scaler.transform(X_test)
        
        # 8. Compute class weights
        self.compute_class_weights(y_train)
        
        return {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test,
            'class_names': list(self.label_encoder.classes_),
            'n_classes': len(self.label_encoder.classes_),
            'class_weights': self.class_weights,
            'sample_weights': self.get_sample_weights(y_train),
            'feature_names': self.feature_names
        }

    def save_artifacts(self):
        joblib.dump(self.scaler, MODELS_DIR / 'scaler.pkl')
        joblib.dump(self.label_encoder, MODELS_DIR / 'label_encoder.pkl')
        joblib.dump(self.feature_names, MODELS_DIR / 'feature_names.pkl')
        if self.class_weights:
            joblib.dump(self.class_weights, MODELS_DIR / 'class_weights.pkl')

    def load_artifacts(self):
        self.scaler = joblib.load(MODELS_DIR / 'scaler.pkl')
        self.label_encoder = joblib.load(MODELS_DIR / 'label_encoder.pkl')
        self.feature_names = joblib.load(MODELS_DIR / 'feature_names.pkl')
        try:
            self.class_weights = joblib.load(MODELS_DIR / 'class_weights.pkl')
        except:
            pass

    def _create_synthetic_data(self, n_samples):
        """Génère des données de test réalistes pour la démo"""
        np.random.seed(42)
        
        # Features réalistes CICIDS2017-like
        data = {
            # Rate features (important pour détection)
            'Flow Duration': np.random.exponential(100000, n_samples),
            'Flow Bytes/s': np.random.exponential(10000, n_samples),
            'Flow Packets/s': np.random.exponential(100, n_samples),
            
            # Count features
            'Total Fwd Packets': np.random.poisson(10, n_samples),
            'Total Backward Packets': np.random.poisson(8, n_samples),
            'Total Length of Fwd Packets': np.random.exponential(5000, n_samples),
            'Total Length of Bwd Packets': np.random.exponential(6000, n_samples),
            
            # Packet length features
            'Fwd Packet Length Max': np.random.exponential(1500, n_samples),
            'Fwd Packet Length Min': np.random.exponential(40, n_samples),
            'Fwd Packet Length Mean': np.random.exponential(200, n_samples),
            'Fwd Packet Length Std': np.random.exponential(100, n_samples),
            'Bwd Packet Length Max': np.random.exponential(1500, n_samples),
            'Bwd Packet Length Min': np.random.exponential(40, n_samples),
            'Bwd Packet Length Mean': np.random.exponential(250, n_samples),
            'Bwd Packet Length Std': np.random.exponential(120, n_samples),
            
            # Ratio features (crucial pour cyber)
            'Down/Up Ratio': np.random.exponential(1.2, n_samples),
            'Fwd/Bwd Packet Ratio': np.random.exponential(1.0, n_samples),
            
            # Flag counts
            'Fwd PSH Flags': np.random.poisson(2, n_samples),
            'Bwd PSH Flags': np.random.poisson(1, n_samples),
            'Fwd URG Flags': np.random.poisson(0.1, n_samples),
            'Bwd URG Flags': np.random.poisson(0.1, n_samples),
            'SYN Flag Count': np.random.poisson(3, n_samples),
            'RST Flag Count': np.random.poisson(0.5, n_samples),
            'ACK Flag Count': np.random.poisson(10, n_samples),
            'FIN Flag Count': np.random.poisson(1, n_samples),
            
            # Timing features
            'Flow IAT Mean': np.random.exponential(50000, n_samples),
            'Flow IAT Std': np.random.exponential(30000, n_samples),
            'Flow IAT Max': np.random.exponential(200000, n_samples),
            'Flow IAT Min': np.random.exponential(100, n_samples),
            'Fwd IAT Total': np.random.exponential(100000, n_samples),
            'Fwd IAT Mean': np.random.exponential(5000, n_samples),
            'Bwd IAT Total': np.random.exponential(80000, n_samples),
            'Bwd IAT Mean': np.random.exponential(4000, n_samples),
            
            # Active/Idle
            'Active Mean': np.random.exponential(10000, n_samples),
            'Active Std': np.random.exponential(5000, n_samples),
            'Active Max': np.random.exponential(50000, n_samples),
            'Active Min': np.random.exponential(100, n_samples),
            'Idle Mean': np.random.exponential(50000, n_samples),
            'Idle Std': np.random.exponential(20000, n_samples),
            'Idle Max': np.random.exponential(200000, n_samples),
            'Idle Min': np.random.exponential(1000, n_samples),
            
            # Subflow features
            'Subflow Fwd Packets': np.random.poisson(5, n_samples),
            'Subflow Fwd Bytes': np.random.exponential(2000, n_samples),
            'Subflow Bwd Packets': np.random.poisson(4, n_samples),
            'Subflow Bwd Bytes': np.random.exponential(2500, n_samples),
            
            # Init window
            'Init_Win_bytes_forward': np.random.choice([0, 8192, 16384, 65535], n_samples),
            'Init_Win_bytes_backward': np.random.choice([0, 8192, 16384, 65535], n_samples),
            
            # Additional features
            'act_data_pkt_fwd': np.random.poisson(5, n_samples),
            'min_seg_size_forward': np.random.choice([20, 32, 40, 60], n_samples),
            'Average Packet Size': np.random.exponential(400, n_samples),
            'Avg Fwd Segment Size': np.random.exponential(200, n_samples),
            'Avg Bwd Segment Size': np.random.exponential(250, n_samples),
        }
        
        # Add 20 more random features
        for i in range(20):
            data[f'Feature_{i}'] = np.random.rand(n_samples)
            
        df = pd.DataFrame(data)
        
        # Distribution réaliste des labels (BENIGN dominant, attaques minoritaires)
        attack_types = list(ATTACK_CATEGORIES.keys())
        # 80% BENIGN, 20% réparti entre attaques
        n_attacks = len(attack_types) - 1
        probs = [0.80] + [0.20 / n_attacks] * n_attacks
        labels = np.random.choice(attack_types, size=n_samples, p=probs)
        df['Label'] = labels
        
        return df
