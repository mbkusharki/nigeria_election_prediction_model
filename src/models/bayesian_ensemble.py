"""
Bayesian-style ensemble model for uncertainty quantification.
Uses bootstrap aggregation around random forests.
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


def prepare_training_data(features_path):
    df = pd.read_csv(features_path)
    if 'vote_share' not in df.columns:
        print("Target column 'vote_share' not found in features. Skipping model training.")
        return None, None

    df = df.dropna(subset=['vote_share'])
    if len(df) < 10:
        print(f'Only {len(df)} labeled rows available. Need at least 10 rows for a useful uncertainty ensemble.')
        return None, None

    leakage_cols = ['vote_share', 'votes', 'total_votes', 'source']
    X_raw = df.drop(leakage_cols, axis=1, errors='ignore')
    
    categorical_cols = [col for col in ['state', 'candidate', 'party'] if col in X_raw.columns]
    X = pd.get_dummies(X_raw, columns=categorical_cols, drop_first=False)
    X = X.loc[:, ~X.columns.duplicated()]
    X = X.select_dtypes(include=['number', 'bool']).astype(float)
    y = df['vote_share']
    return X, y


def train_bayesian_ensemble(features_path):
    """Train bagged random forests for uncertainty quantification."""
    X, y = prepare_training_data(features_path)
    if X is None:
        return None

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    base_estimator = RandomForestRegressor(n_estimators=50, random_state=42)
    ensemble_model = BaggingRegressor(estimator=base_estimator, n_estimators=10, random_state=42)
    ensemble_model.fit(X_train, y_train)

    predictions = np.array([estimator.predict(X_test) for estimator in ensemble_model.estimators_])
    mean_pred = np.mean(predictions, axis=0)
    std_pred = np.std(predictions, axis=0)

    mae = mean_absolute_error(y_test, mean_pred)
    print(f'Bayesian Ensemble MAE: {mae:.4f}')
    print(f'Average prediction uncertainty (std): {np.mean(std_pred):.2f}')

    os.makedirs('models', exist_ok=True)
    model_path = os.path.join('models', 'bayesian_ensemble.pkl')
    joblib.dump({'model': ensemble_model, 'feature_columns': X.columns.tolist()}, model_path)
    print(f'Model saved to {model_path}')
    return ensemble_model


def predict_with_uncertainty(model, X_new):
    predictions = np.array([estimator.predict(X_new) for estimator in model.estimators_])
    return np.mean(predictions, axis=0), np.std(predictions, axis=0)


if __name__ == '__main__':
    features_path = os.path.join('data', 'processed', 'engineered_features.csv')
    if os.path.exists(features_path):
        train_bayesian_ensemble(features_path)
    else:
        print('Features file not found. Run feature engineering first.')

