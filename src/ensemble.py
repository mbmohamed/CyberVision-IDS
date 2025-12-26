"""
SOC-Grade Ensemble Architecture for IDS
Combines XGBoost (main), IsolationForest (anomaly), and Autoencoder (unknown attacks)
"""
import numpy as np
import logging
from src.models import XGBoostModel, IsolationForestModel, AutoencoderModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SOCEnsemble:
    """
    Security Operations Center (SOC) grade ensemble.
    
    Architecture:
    - XGBoost: Main classifier (weight=0.6) - best for known attack patterns
    - IsolationForest: Anomaly detector (weight=0.2) - catches outliers
    - Autoencoder: Reconstruction-based (weight=0.2) - good for unknown attacks
    """
    
    def __init__(self, xgb_weight=0.6, if_weight=0.2, ae_weight=0.2):
        self.xgb_model = XGBoostModel()
        self.if_model = IsolationForestModel()
        self.ae_model = AutoencoderModel()
        
        self.xgb_weight = xgb_weight
        self.if_weight = if_weight
        self.ae_weight = ae_weight
        
        assert abs(xgb_weight + if_weight + ae_weight - 1.0) < 0.01, "Weights must sum to 1"
        
        self.n_classes = None
        self.is_trained = False
    
    def train(self, data, epochs=20):
        """
        Train all ensemble components.
        
        Args:
            data: dict with X_train, y_train, X_val, y_val, class_weights, etc.
            epochs: number of epochs for deep learning models
        """
        X_train = data['X_train']
        y_train = data['y_train']
        X_val = data.get('X_val')
        y_val = data.get('y_val')
        class_weights = data.get('class_weights')
        
        self.n_classes = data.get('n_classes', len(np.unique(y_train)))
        
        logger.info("=== Training SOC Ensemble ===")
        
        # 1. XGBoost (main classifier)
        logger.info("Training XGBoost (main classifier)...")
        self.xgb_model.train(
            X_train, y_train,
            X_val=X_val, y_val=y_val,
            class_weight=class_weights
        )
        
        # 2. IsolationForest (trained on benign only)
        logger.info("Training IsolationForest (anomaly detector)...")
        self.if_model.train(X_train, y_train)
        
        # 3. Autoencoder (trained on benign only)
        logger.info("Training Autoencoder (reconstruction-based)...")
        self.ae_model.train(X_train, y_train, epochs=epochs)
        
        self.is_trained = True
        logger.info("=== SOC Ensemble Training Complete ===")
    
    def predict_proba(self, X):
        """
        Get weighted prediction probabilities.
        
        Returns:
            Combined probability matrix [n_samples, n_classes]
        """
        if not self.is_trained:
            raise ValueError("Ensemble not trained. Call train() first.")
        
        # XGBoost probabilities
        xgb_proba = self.xgb_model.predict_proba(X)  # [n_samples, n_classes]
        
        # IsolationForest anomaly scores (higher = more anomalous)
        if_scores = self.if_model.get_anomaly_proba(X)  # [n_samples]
        
        # Autoencoder anomaly scores
        ae_scores = self.ae_model.get_anomaly_proba(X)  # [n_samples]
        
        # Combine anomaly scores to boost attack probabilities
        anomaly_boost = (self.if_weight * if_scores + self.ae_weight * ae_scores)
        
        # Adjust XGBoost probabilities: reduce benign (class 0) when anomaly detected
        combined_proba = xgb_proba.copy()
        combined_proba[:, 0] *= (1 - anomaly_boost * 0.5)  # Reduce benign confidence
        
        # Redistribute to attack classes proportionally
        for i in range(1, self.n_classes):
            if xgb_proba.shape[1] > i:
                combined_proba[:, i] += anomaly_boost * xgb_proba[:, i] * 0.5
        
        # Renormalize
        combined_proba = combined_proba / combined_proba.sum(axis=1, keepdims=True)
        
        return combined_proba
    
    def predict(self, X):
        """Get class predictions"""
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)
    
    def get_anomaly_flags(self, X, threshold=0.5):
        """
        Get binary anomaly flags from unsupervised components.
        Useful for detecting unknown attacks not in training data.
        """
        if_flags = self.if_model.predict(X)
        ae_flags = self.ae_model.predict(X)
        
        # Flag as anomaly if either detector flags it
        combined = np.logical_or(if_flags, ae_flags).astype(int)
        
        return {
            'isolation_forest': if_flags,
            'autoencoder': ae_flags,
            'combined': combined
        }
    
    def get_confidence_scores(self, X):
        """
        Get confidence scores for SOC alert prioritization.
        Higher score = more urgent for analyst review.
        """
        proba = self.predict_proba(X)
        predictions = np.argmax(proba, axis=1)
        
        # Base confidence from XGBoost
        max_proba = np.max(proba, axis=1)
        
        # Anomaly scores
        if_scores = self.if_model.get_anomaly_proba(X)
        ae_scores = self.ae_model.get_anomaly_proba(X)
        
        # Combined confidence: high when classifier is confident AND it's an attack
        # or when anomaly detectors flag something
        is_attack = (predictions > 0).astype(float)
        
        confidence = (
            max_proba * is_attack * 0.5 +  # Classifier confidence for attacks
            if_scores * 0.25 +              # Anomaly signal
            ae_scores * 0.25                # Reconstruction anomaly
        )
        
        return confidence
    
    def save(self):
        """Save all ensemble components"""
        self.xgb_model.save()
        self.if_model.save()
        self.ae_model.save()
        logger.info("SOC Ensemble saved")
    
    def load(self):
        """Load all ensemble components"""
        success = (
            self.xgb_model.load() and
            self.if_model.load() and
            self.ae_model.load()
        )
        if success:
            self.is_trained = True
            logger.info("SOC Ensemble loaded")
        return success
