"""
Script principal d'entraînement - Enhanced Version
With class weighting, macro-F1 evaluation, and ensemble support
"""
import argparse
import pandas as pd
import numpy as np
import warnings
from src.data import DataManager, FeatureAnalyzer
from src.models import (
    RandomForestModel, XGBoostModel,
    IsolationForestModel, KMeansModel,
    MLPModel, AutoencoderModel
)
from src.ensemble import SOCEnsemble
from src.utils import (
    evaluate_model, compare_models, print_class_recall,
    get_attack_detection_summary
)

# Suppress deprecation warnings for SVM/LSTM
warnings.filterwarnings('ignore', category=DeprecationWarning)


def main():
    parser = argparse.ArgumentParser(description='IDS Training Script')
    parser.add_argument('--sample-size', type=int, default=50000,
                        help='Number of samples to use (default: 50000)')
    parser.add_argument('--max-files', type=int, default=None,
                        help='Limit number of CSV files to load (for faster testing)')
    parser.add_argument('--synthetic', action='store_true',
                        help='Use synthetic data instead of real data')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Epochs for deep learning models')
    parser.add_argument('--ensemble', action='store_true',
                        help='Train SOC ensemble (recommended)')
    parser.add_argument('--skip-eda', action='store_true',
                        help='Skip EDA analysis printout')
    parser.add_argument('--clean-features', action='store_true', default=True,
                        help='Drop low-variance and correlated features')
    parser.add_argument('--log-transform', action='store_true', default=True,
                        help='Apply log1p to long-tailed features')
    args = parser.parse_args()

    # 1. Load Data (REAL data by default)
    print("=" * 60)
    print("🚀 IDS Training Pipeline")
    print("=" * 60)
    
    print("\n📊 Loading data from data/raw/...")
    dm = DataManager()
    df = dm.load_data(
        sample_size=args.sample_size,
        use_synthetic=args.synthetic,
        max_files=args.max_files
    )
    
    # 2. EDA (optional)
    if not args.skip_eda:
        print("\n📊 Feature Analysis:")
        analyzer = FeatureAnalyzer(df, target_col='Label')
        summary = analyzer.get_feature_summary()
        print(f"  Total features: {summary['total_features']}")
        print(f"  Low variance (dropped): {summary['low_variance']}")
        print(f"  Highly correlated (dropped): {summary['highly_correlated']}")
        print(f"  Long-tailed (log-transformed): {summary['long_tailed']}")
        print(f"\n📊 Class Distribution:")
        print(summary['class_distribution'])
    
    # 3. Preprocess with improvements
    print("\n🔧 Preprocessing...")
    data = dm.preprocess(
        df,
        clean_features=args.clean_features,
        apply_log=args.log_transform
    )
    dm.save_artifacts()
    
    print(f"  Train: {data['X_train'].shape}")
    print(f"  Val:   {data['X_val'].shape}")
    print(f"  Test:  {data['X_test'].shape}")
    print(f"  Classes: {data['n_classes']}")
    
    results = []
    
    # 4. SOC Ensemble (recommended)
    if args.ensemble:
        print("\n" + "=" * 60)
        print("🛡️  Training SOC Ensemble (Recommended)")
        print("=" * 60)
        
        ensemble = SOCEnsemble()
        ensemble.train(data, epochs=args.epochs)
        
        preds = ensemble.predict(data['X_test'])
        results.append(evaluate_model(data['y_test'], preds, 'SOC-Ensemble'))
        ensemble.save()
        
        print_class_recall(data['y_test'], preds, data['class_names'])
    
    # 5. Individual Supervised Models
    print("\n" + "=" * 60)
    print("📈 Training Supervised Models")
    print("=" * 60)
    
    # XGBoost (most important)
    print("\n🎯 XGBoost (class-weighted)...")
    xgb = XGBoostModel()
    xgb.train(
        data['X_train'], data['y_train'],
        X_val=data['X_val'], y_val=data['y_val'],
        class_weight=data['class_weights']
    )
    preds = xgb.predict(data['X_test'])
    results.append(evaluate_model(data['y_test'], preds, 'XGBoost'))
    xgb.save()
    
    # Random Forest
    print("🌲 Random Forest (balanced_subsample)...")
    rf = RandomForestModel()
    rf.train(data['X_train'], data['y_train'])
    preds = rf.predict(data['X_test'])
    results.append(evaluate_model(data['y_test'], preds, 'RandomForest'))
    rf.save()
    
    # 6. Unsupervised Models (Binary: Normal vs Attack)
    print("\n" + "=" * 60)
    print("🔍 Training Unsupervised Models")
    print("=" * 60)
    
    y_test_binary = (data['y_test'] > 0).astype(int)
    
    # Isolation Forest
    print("🌲 Isolation Forest...")
    iforest = IsolationForestModel()
    iforest.train(data['X_train'], data['y_train'])
    preds = iforest.predict(data['X_test'])
    results.append(evaluate_model(y_test_binary, preds, 'IsolationForest'))
    iforest.save()
    
    # KMeans
    print("📍 KMeans...")
    kmeans = KMeansModel()
    kmeans.train(data['X_train'], data['y_train'])
    preds = kmeans.predict(data['X_test'])
    results.append(evaluate_model(y_test_binary, preds, 'KMeans'))
    kmeans.save()
    
    # 7. Deep Learning
    print("\n" + "=" * 60)
    print("🧠 Training Deep Learning Models")
    print("=" * 60)
    
    # MLP
    print("🧠 MLP (class-weighted)...")
    mlp = MLPModel()
    mlp.train(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val'],
        epochs=args.epochs,
        class_weight=data['class_weights']
    )
    preds = mlp.predict(data['X_test'])
    results.append(evaluate_model(data['y_test'], preds, 'MLP'))
    mlp.save()
    
    # Autoencoder (binary)
    print("🔍 Autoencoder...")
    ae = AutoencoderModel()
    ae.train(data['X_train'], data['y_train'], epochs=args.epochs)
    preds = ae.predict(data['X_test'])
    results.append(evaluate_model(y_test_binary, preds, 'Autoencoder'))
    ae.save()
    
    # 8. Results Comparison
    print("\n" + "=" * 60)
    print("📊 RESULTS (Sorted by Macro-F1)")
    print("=" * 60)
    
    df_results = compare_models(results)
    print(df_results.to_string())
    df_results.to_csv('results.csv')
    
    # Best model recommendation
    best_model = df_results.index[0]
    best_f1 = df_results.iloc[0]['Macro-F1']
    
    print(f"\n✅ Best Model: {best_model} (Macro-F1: {best_f1:.4f})")
    print("=" * 60)


if __name__ == "__main__":
    main()
