"""
Utilitaires et Métriques - Enhanced with macro-F1, per-class metrics, calibration
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.calibration import CalibratedClassifierCV


def evaluate_model(y_true, y_pred, model_name="Model", average='macro'):
    """Calcule les métriques principales avec macro-F1 par défaut"""
    metrics = {
        'Model': model_name,
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average=average, zero_division=0),
        'Recall': recall_score(y_true, y_pred, average=average, zero_division=0),
        'Macro-F1': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'Weighted-F1': f1_score(y_true, y_pred, average='weighted', zero_division=0)
    }
    return metrics


def evaluate_per_class(y_true, y_pred, class_names=None):
    """Retourne les métriques par classe (crucial pour détection d'attaques)"""
    report = classification_report(y_true, y_pred, target_names=class_names, 
                                    output_dict=True, zero_division=0)
    df = pd.DataFrame(report).transpose()
    # Keep only class rows, not averages
    if class_names:
        df = df.loc[class_names]
    return df


def plot_confusion_matrix(y_true, y_pred, class_names=None, figsize=(10, 8), 
                          normalize=False, save_path=None):
    """Affiche une matrice de confusion avec noms de classes"""
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'
    
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
    
    return plt.gcf()


def plot_class_distribution(y, class_names=None, figsize=(10, 6), save_path=None):
    """Visualise la distribution des classes"""
    plt.figure(figsize=figsize)
    
    if class_names is not None:
        labels = [class_names[i] for i in y] if isinstance(y[0], (int, np.integer)) else y
    else:
        labels = y
    
    ax = sns.countplot(y=labels, order=pd.Series(labels).value_counts().index)
    plt.xlabel('Count')
    plt.ylabel('Class')
    plt.title('Class Distribution')
    
    # Add percentage labels
    total = len(labels)
    for p in ax.patches:
        width = p.get_width()
        ax.text(width + 0.02*total, p.get_y() + p.get_height()/2,
                f'{width/total*100:.1f}%', ha='left', va='center')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
    
    return plt.gcf()


def plot_feature_importance(feature_names, importances, top_n=20, figsize=(10, 8), save_path=None):
    """Affiche l'importance des features"""
    indices = np.argsort(importances)[-top_n:]
    
    plt.figure(figsize=figsize)
    plt.barh(range(len(indices)), importances[indices])
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Importance')
    plt.title(f'Top {top_n} Feature Importances')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
    
    return plt.gcf()


def plot_correlation_matrix(df, figsize=(12, 10), save_path=None):
    """Affiche la matrice de corrélation des features"""
    plt.figure(figsize=figsize)
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap='coolwarm', center=0, 
                square=True, linewidths=.5)
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
    
    return plt.gcf()


def calibrate_model(model, X_train, y_train, method='isotonic', cv=3):
    """Calibre un modèle pour améliorer les probabilités (important pour SOC)"""
    calibrated = CalibratedClassifierCV(model, method=method, cv=cv)
    calibrated.fit(X_train, y_train)
    return calibrated


def compare_models(results_list):
    """Génère un tableau comparatif trié par Macro-F1"""
    df = pd.DataFrame(results_list).set_index('Model')
    # Sort by Macro-F1 (most important metric for imbalanced classes)
    sort_col = 'Macro-F1' if 'Macro-F1' in df.columns else 'F1-Score'
    return df.sort_values(sort_col, ascending=False)


def print_class_recall(y_true, y_pred, class_names=None):
    """Affiche le recall par classe (critique pour sécurité)"""
    unique_labels = np.unique(y_true)
    print("\n=== Per-Class Recall (Attack Detection Rate) ===")
    
    for label in unique_labels:
        mask = y_true == label
        if mask.sum() > 0:
            recall = (y_pred[mask] == label).sum() / mask.sum()
            name = class_names[label] if class_names else f"Class {label}"
            count = mask.sum()
            print(f"  {name:25s}: {recall:.2%} ({count} samples)")


def get_attack_detection_summary(y_true, y_pred, class_names, benign_label=0):
    """Résumé focalisé sur la détection d'attaques"""
    results = []
    
    for label in np.unique(y_true):
        if label == benign_label:
            category = "Benign"
        else:
            category = "Attack"
        
        mask = y_true == label
        count = mask.sum()
        
        if count > 0:
            recall = (y_pred[mask] == label).sum() / count
            results.append({
                'Class': class_names[label] if class_names else f"Class {label}",
                'Category': category,
                'Samples': count,
                'Detection Rate': recall,
                'Missed': count - (y_pred[mask] == label).sum()
            })
    
    return pd.DataFrame(results).sort_values('Detection Rate')
