import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

for stream in [sys.stdout, sys.stderr]:
    if stream and hasattr(stream, 'reconfigure'):
        try:
            stream.reconfigure(encoding='utf-8')
        except Exception:
            pass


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


def transform_features_for_model(df, feature_columns):
    """Align input dataframe with model's expected one-hot feature schema."""
    leakage_cols = ['vote_share', 'votes', 'total_votes', 'source']
    X_raw = df.drop(leakage_cols, axis=1, errors='ignore')
    categorical_cols = [col for col in ['state', 'candidate', 'party'] if col in X_raw.columns]
    X = pd.get_dummies(X_raw, columns=categorical_cols, drop_first=False)
    X = X.loc[:, ~X.columns.duplicated()]
    X = X.select_dtypes(include=['number', 'bool']).astype(float)
    if feature_columns:
        X = X.reindex(columns=feature_columns, fill_value=0.0)
    return X


def normalize_vote_shares(df, pred_col='raw_prediction', out_col='ensemble_prediction'):
    """Normalize vote shares per (election_year, state) so candidate shares are non-negative and sum to 100%."""
    df = df.copy()
    preds = np.maximum(0.0, df[pred_col].fillna(0.0).to_numpy(dtype=float))
    df = df.assign(**{pred_col: preds})

    group_cols = [c for c in ['election_year', 'state'] if c in df.columns]
    if not group_cols and 'state' in df.columns:
        group_cols = ['state']

    if group_cols:
        group_sums = df.groupby(group_cols)[pred_col].transform('sum').to_numpy()
        group_counts = df.groupby(group_cols)[pred_col].transform('count').to_numpy()
        normalized = np.where(group_sums > 0, (preds / group_sums) * 100.0, 100.0 / np.maximum(1, group_counts))
        df = df.assign(**{out_col: normalized})
    else:
        total = np.sum(preds)
        norm = (preds / total * 100.0) if total > 0 else (100.0 / len(df))
        df = df.assign(**{out_col: norm})

    return df


def create_ensemble_predictions(features_path, models):
    """Create ensemble predictions from available trained models."""
    if not os.path.exists(features_path):
        print(f'Features file not found at {features_path}')
        return None

    df = pd.read_csv(features_path)
    predictions = {}
    for name, payload in models.items():
        model = payload['model']
        feature_columns = payload.get('feature_columns')
        X_model = transform_features_for_model(df, feature_columns)
        try:
            if hasattr(model, 'predict'):
                predictions[name] = model.predict(X_model)
                print(f"[OK] Model '{name}' generated predictions successfully.")
        except Exception as e:
            print(f'Error predicting with {name}: {e}')

    if not predictions:
        print('No models available for ensemble')
        return None

    df['raw_prediction'] = np.mean(list(predictions.values()), axis=0)
    df = normalize_vote_shares(df, pred_col='raw_prediction', out_col='ensemble_prediction')

    output_path = os.path.join('data', 'processed', 'ensemble_predictions.csv')
    df.to_csv(output_path, index=False)
    print(f'Ensemble predictions saved to {output_path}')
    return df


def evaluate_ensemble(predictions_df):
    """Evaluate MAE, R^2, and state winner accuracy."""
    if 'vote_share' in predictions_df.columns and 'ensemble_prediction' in predictions_df.columns:
        from sklearn.metrics import r2_score
        y_true = predictions_df['vote_share']
        y_pred = predictions_df['ensemble_prediction']
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        print(f'Ensemble Normalized Vote-Share MAE: {mae:.4f}%')
        print(f'Ensemble R^2 Score: {r2:.4f}')

        # Winner accuracy per state and election year
        group_cols = [c for c in ['election_year', 'state'] if c in predictions_df.columns]
        if group_cols and 'candidate' in predictions_df.columns:
            correct_winners = 0
            total_states = 0
            for _, group in predictions_df.groupby(group_cols):
                actual_winner = group.loc[group['vote_share'].idxmax()]['candidate']
                pred_winner = group.loc[group['ensemble_prediction'].idxmax()]['candidate']
                if actual_winner == pred_winner:
                    correct_winners += 1
                total_states += 1
            accuracy = (correct_winners / total_states) * 100.0 if total_states > 0 else 0.0
            print(f'State Winner Prediction Accuracy: {accuracy:.2f}% ({correct_winners}/{total_states} state-elections)')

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

