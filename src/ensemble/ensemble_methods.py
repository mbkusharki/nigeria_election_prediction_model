"""
Ensemble methods to combine predictions from trained tabular models.
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


def load_models():
    """Load trained models plus their expected feature columns."""
    models = {}
    model_files = {
        'xgboost': os.path.join('models', 'xgboost_model.pkl'),
        'bayesian': os.path.join('models', 'bayesian_ensemble.pkl'),
    }

    for name, path in model_files.items():
        try:
            payload = joblib.load(path)
            if isinstance(payload, dict) and 'model' in payload:
                models[name] = payload
            else:
                models[name] = {'model': payload, 'feature_columns': None}
        except Exception:
            print(f'{name} model not found')

    return models


def create_ensemble_predictions(features_path, models):
    """Create ensemble predictions from available trained models."""
    if not os.path.exists(features_path):
        print(f'Features file not found at {features_path}')
        return None

    df = pd.read_csv(features_path)
    leakage_cols = ['state', 'vote_share', 'votes', 'total_votes', 'source']
    X = df.drop(leakage_cols, axis=1, errors='ignore')
    X = pd.get_dummies(X, drop_first=True)
    X = X.loc[:, ~X.columns.duplicated()]
    X = X.select_dtypes(include=['number', 'bool']).astype(float)

    predictions = {}
    for name, payload in models.items():
        model = payload['model']
        feature_columns = payload.get('feature_columns')
        X_model = X.reindex(columns=feature_columns, fill_value=0) if feature_columns else X
        try:
            if hasattr(model, 'predict'):
                predictions[name] = model.predict(X_model)
        except Exception as e:
            print(f'Error predicting with {name}: {e}')

    if not predictions:
        print('No models available for ensemble')
        return None

    df['ensemble_prediction'] = np.mean(list(predictions.values()), axis=0)
    output_path = os.path.join('data', 'processed', 'ensemble_predictions.csv')
    df.to_csv(output_path, index=False)
    print(f'Ensemble predictions saved to {output_path}')
    return df


def evaluate_ensemble(predictions_df):
    if 'vote_share' in predictions_df.columns and 'ensemble_prediction' in predictions_df.columns:
        mae = mean_absolute_error(predictions_df['vote_share'], predictions_df['ensemble_prediction'])
        print(f'Ensemble MAE: {mae:.4f}')
        return mae
    print('Cannot evaluate: missing target or predictions')
    return None


if __name__ == '__main__':
    features_path = os.path.join('data', 'processed', 'engineered_features.csv')
    models = load_models()
    if models:
        predictions_df = create_ensemble_predictions(features_path, models)
        if predictions_df is not None:
            evaluate_ensemble(predictions_df)
    else:
        print('No trained models found. Train models first.')

