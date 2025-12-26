"""
Module contenant tous les modèles (Supervisés, Non-supervisés, Deep Learning)
Enhanced with class weighting, proper metrics, and deprecation warnings
"""
import numpy as np
import joblib
import logging
import warnings
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model, load_model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input, LSTM, Bidirectional
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from config import MODELS_CONFIG, MODELS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseModel:
    """Classe de base pour simplifier la gestion des modèles"""
    def __init__(self, name, config_key):
        self.name = name
        self.config = MODELS_CONFIG.get(config_key, {})
        self.model = None

    def save(self):
        path = MODELS_DIR / f'{self.name}.pkl'
        joblib.dump(self.model, path)
        logger.info(f"Modèle sauvegardé: {path}")

    def load(self):
        path = MODELS_DIR / f'{self.name}.pkl'
        if path.exists():
            self.model = joblib.load(path)
            return True
        return False


# --- Modèles Supervisés ---

class RandomForestModel(BaseModel):
    """RandomForest with balanced class weights for imbalanced data"""
    def __init__(self):
        super().__init__('random_forest', 'random_forest')

    def train(self, X_train, y_train, class_weight='balanced_subsample'):
        config = self.config.copy()
        # Apply class weighting for imbalanced multiclass
        config['class_weight'] = class_weight
        # Better defaults for security data
        config.setdefault('n_estimators', 500)
        config.setdefault('min_samples_leaf', 5)
        
        self.model = RandomForestClassifier(**config)
        self.model.fit(X_train, y_train)
        logger.info(f"RandomForest trained with class_weight={class_weight}")

    def predict(self, X): return self.model.predict(X)
    def predict_proba(self, X): return self.model.predict_proba(X)
    
    def get_feature_importance(self):
        """Returns feature importances for analysis"""
        return self.model.feature_importances_


class XGBoostModel(BaseModel):
    """XGBoost with class weighting, early stopping, and proper eval metric"""
    def __init__(self):
        super().__init__('xgboost', 'xgboost')

    def train(self, X_train, y_train, X_val=None, y_val=None, 
              class_weight=None, sample_weight=None, early_stopping_rounds=50):
        config = self.config.copy()
        
        # Better defaults for large tabular security data
        config.setdefault('grow_policy', 'lossguide')
        config.setdefault('max_bin', 128)
        config.setdefault('tree_method', 'hist')  # Faster for large data
        
        self.model = XGBClassifier(**config)
        
        # Compute sample weights from class weights if provided
        if sample_weight is None and class_weight is not None:
            sample_weight = np.array([class_weight.get(y, 1.0) for y in y_train])
            logger.info("Using class-weighted sample weights for XGBoost")
        
        fit_params = {
            'sample_weight': sample_weight,
            'verbose': False
        }
        
        # Early stopping with validation set
        if X_val is not None:
            fit_params['eval_set'] = [(X_val, y_val)]
            fit_params['verbose'] = False
            # Note: early_stopping_rounds is set in XGBClassifier constructor for newer versions
            self.model.set_params(early_stopping_rounds=early_stopping_rounds)
        
        self.model.fit(X_train, y_train, **fit_params)
        logger.info(f"XGBoost trained with class weighting and early stopping")

    def predict(self, X): return self.model.predict(X)
    def predict_proba(self, X): return self.model.predict_proba(X)
    
    def get_feature_importance(self):
        """Returns feature importances for analysis"""
        return self.model.feature_importances_


class SVMModel(BaseModel):
    """SVM - DEPRECATED for multiclass security data due to scalability issues"""
    def __init__(self):
        super().__init__('svm', 'svm')
        warnings.warn(
            "SVMModel is deprecated for large-scale multiclass IDS. "
            "Consider using XGBoost or RandomForest instead. "
            "SVM may work for binary (benign vs attack) classification on small datasets.",
            DeprecationWarning
        )

    def train(self, X_train, y_train, binary_mode=False):
        # Limit for SVM as it's too slow on large datasets
        if len(X_train) > 20000:
            logger.warning("SVM subsampling to 20000 samples - may lose minority classes!")
            idx = np.random.choice(len(X_train), 20000, replace=False)
            X_train, y_train = X_train[idx], y_train[idx]
        
        config = self.config.copy()
        config['class_weight'] = 'balanced'  # At least use balanced weights
        
        self.model = SVC(**config, probability=True)
        self.model.fit(X_train, y_train)
        logger.info("SVM trained (deprecated - consider using XGBoost)")

    def predict(self, X): return self.model.predict(X)
    def predict_proba(self, X): return self.model.predict_proba(X)


# --- Modèles Non Supervisés ---

class IsolationForestModel(BaseModel):
    """IsolationForest with improved anomaly scoring for ensemble use"""
    def __init__(self):
        super().__init__('isolation_forest', 'isolation_forest')

    def train(self, X_train, y_train=None):
        """Train on normal data only if labels provided"""
        if y_train is not None:
            # Train only on benign traffic (label 0)
            X_normal = X_train[y_train == 0]
            logger.info(f"Training IsolationForest on {len(X_normal)} benign samples")
        else:
            X_normal = X_train
            
        self.model = IsolationForest(**self.config)
        self.model.fit(X_normal)

    def predict(self, X):
        """Binary prediction: 0=normal, 1=anomaly"""
        return (self.model.predict(X) == -1).astype(int)
    
    def get_anomaly_score(self, X):
        """Returns raw anomaly scores (for ensemble use)"""
        # Score function returns negative values, lower = more anomalous
        # We invert so higher = more anomalous (for ensemble weighting)
        return -self.model.score_samples(X)
    
    def get_anomaly_proba(self, X):
        """Returns normalized anomaly probability (0-1 range)"""
        scores = self.get_anomaly_score(X)
        # Normalize to 0-1 using sigmoid-like transform
        proba = 1 / (1 + np.exp(-scores))
        return proba


class KMeansModel(BaseModel):
    """KMeans with percentile-based anomaly detection"""
    def __init__(self):
        super().__init__('kmeans', 'kmeans')
        self.threshold = None
        self.percentile = 95

    def train(self, X_train, y_train=None, percentile=95):
        """Train on normal data if labels provided"""
        self.percentile = percentile
        
        if y_train is not None:
            X_normal = X_train[y_train == 0]
            logger.info(f"Training KMeans on {len(X_normal)} benign samples")
        else:
            X_normal = X_train
            
        self.model = KMeans(**self.config)
        self.model.fit(X_normal)
        
        # Compute threshold from training data
        dists = np.min(self.model.transform(X_normal), axis=1)
        self.threshold = np.percentile(dists, percentile)
        logger.info(f"KMeans threshold set at {percentile}th percentile: {self.threshold:.4f}")

    def predict(self, X):
        dists = np.min(self.model.transform(X), axis=1)
        return (dists > self.threshold).astype(int)
    
    def get_anomaly_score(self, X):
        """Returns distance to nearest centroid (for ensemble use)"""
        return np.min(self.model.transform(X), axis=1)
    
    def save(self):
        joblib.dump({'model': self.model, 'threshold': self.threshold, 
                     'percentile': self.percentile}, MODELS_DIR / f'{self.name}.pkl')

    def load(self):
        path = MODELS_DIR / f'{self.name}.pkl'
        if path.exists():
            data = joblib.load(path)
            self.model = data['model']
            self.threshold = data['threshold']
            self.percentile = data.get('percentile', 95)
            return True
        return False


# --- Deep Learning ---

class DLBaseModel(BaseModel):
    def save(self):
        self.model.save(MODELS_DIR / f'{self.name}.h5')
    
    def load(self):
        path = MODELS_DIR / f'{self.name}.h5'
        if path.exists():
            self.model = load_model(path)
            return True
        return False


class MLPModel(DLBaseModel):
    """MLP with class weighting support for imbalanced data"""
    def __init__(self):
        super().__init__('mlp', 'mlp')

    def train(self, X_train, y_train, X_val, y_val, epochs=20, class_weight=None):
        input_dim = X_train.shape[1]
        n_classes = len(np.unique(y_train))
        
        # Deeper architecture for better tabular feature interactions
        self.model = Sequential([
            Input(shape=(input_dim,)),
            Dense(256, activation='relu'),
            BatchNormalization(),
            Dropout(0.4),
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(n_classes, activation='softmax')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        ]
        
        self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=256,
            class_weight=class_weight,  # Apply class weighting
            callbacks=callbacks,
            verbose=1
        )
        logger.info("MLP trained with class weighting and early stopping")

    def predict(self, X): return np.argmax(self.model.predict(X, verbose=0), axis=1)
    def predict_proba(self, X): return self.model.predict(X, verbose=0)


class LSTMModel(DLBaseModel):
    """LSTM - DEPRECATED: Current implementation does not use true sequences"""
    def __init__(self):
        super().__init__('lstm', 'lstm')
        self.seq_len = 10
        warnings.warn(
            "LSTMModel is deprecated. Current implementation reshapes data to (n, 1, features) "
            "which defeats the purpose of sequence modeling. For true sequence modeling, "
            "implement sliding window over time-ordered sessions. Consider using MLP instead.",
            DeprecationWarning
        )

    def _prepare_seq(self, X):
        """Simple reshaping - NOT true sequences (deprecated)"""
        return X.reshape((X.shape[0], 1, X.shape[1]))

    def train(self, X_train, y_train, X_val, y_val, epochs=20, class_weight=None):
        X_train_seq = self._prepare_seq(X_train)
        X_val_seq = self._prepare_seq(X_val)
        
        self.model = Sequential([
            Input(shape=(1, X_train.shape[1])),
            Bidirectional(LSTM(64, return_sequences=True)),
            Bidirectional(LSTM(32)),
            Dropout(0.3),
            Dense(len(np.unique(y_train)), activation='softmax')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        ]
        
        self.model.fit(
            X_train_seq, y_train,
            validation_data=(X_val_seq, y_val),
            epochs=epochs,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=1
        )
        logger.info("LSTM trained (deprecated - consider using MLP)")

    def predict(self, X): return np.argmax(self.model.predict(self._prepare_seq(X), verbose=0), axis=1)
    def predict_proba(self, X): return self.model.predict(self._prepare_seq(X), verbose=0)


class AutoencoderModel(DLBaseModel):
    """Autoencoder with feature-weighted MSE for anomaly detection"""
    def __init__(self):
        super().__init__('autoencoder', 'autoencoder')
        self.threshold = None
        self.feature_weights = None

    def train(self, X_train, y_train=None, epochs=20, feature_weights=None):
        """Train on normal data only, with optional feature weighting"""
        # Train only on benign data
        if y_train is not None:
            X_normal = X_train[y_train == 0]
            logger.info(f"Training Autoencoder on {len(X_normal)} benign samples")
        else:
            X_normal = X_train
        
        self.feature_weights = feature_weights
            
        input_dim = X_normal.shape[1]
        
        # Deeper autoencoder for better reconstruction
        self.model = Sequential([
            Input(shape=(input_dim,)),
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dense(32, activation='relu'),
            Dense(16, activation='relu'),  # Bottleneck
            Dense(32, activation='relu'),
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dense(input_dim, activation='linear')
        ])
        
        self.model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
        
        callbacks = [
            EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
        ]
        
        self.model.fit(
            X_normal, X_normal,
            epochs=epochs,
            batch_size=256,
            callbacks=callbacks,
            verbose=1
        )
        
        # Compute threshold from reconstruction error
        reconstructions = self.model.predict(X_normal, verbose=0)
        mse = self._compute_weighted_mse(X_normal, reconstructions)
        self.threshold = np.percentile(mse, 95)
        logger.info(f"Autoencoder threshold set at 95th percentile: {self.threshold:.6f}")

    def _compute_weighted_mse(self, X, reconstructions):
        """Compute weighted MSE (weights rate/ratio features higher)"""
        mse = np.power(X - reconstructions, 2)
        
        if self.feature_weights is not None:
            mse = mse * self.feature_weights
        
        return np.mean(mse, axis=1)
    
    def predict(self, X):
        """Binary prediction: 0=normal, 1=anomaly"""
        reconstructions = self.model.predict(X, verbose=0)
        mse = self._compute_weighted_mse(X, reconstructions)
        return (mse > self.threshold).astype(int)
    
    def get_anomaly_score(self, X):
        """Returns reconstruction error (for ensemble use)"""
        reconstructions = self.model.predict(X, verbose=0)
        return self._compute_weighted_mse(X, reconstructions)
    
    def get_anomaly_proba(self, X):
        """Returns normalized anomaly probability"""
        scores = self.get_anomaly_score(X)
        # Normalize based on threshold
        proba = np.minimum(scores / (2 * self.threshold), 1.0)
        return proba
        
    def save(self):
        self.model.save(MODELS_DIR / f'{self.name}.h5')
        joblib.dump({
            'threshold': self.threshold,
            'feature_weights': self.feature_weights
        }, MODELS_DIR / f'{self.name}_params.pkl')
        
    def load(self):
        if super().load():
            try:
                params = joblib.load(MODELS_DIR / f'{self.name}_params.pkl')
                self.threshold = params['threshold']
                self.feature_weights = params.get('feature_weights')
            except:
                pass
            return True
        return False
