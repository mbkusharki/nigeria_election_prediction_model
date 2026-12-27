"""
XGBoost model for tabular election prediction data.
"""

import os

import joblib
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


def prepare_training_data(features_path):
    df = pd.read_csv(features_path)
    if 'vote_share' not in df.columns:
        print("Target column 'vote_share' not found in features. Skipping model training.")
        return None, None

    df = df.dropna(subset=['vote_share'])
    if len(df) < 5:
        print(f'Only {len(df)} labeled rows available. Need at least 5 rows to train/evaluate XGBoost safely.')
        return None, None

    leakage_cols = ['vote_share', 'votes', 'total_votes', 'source']
    X_raw = df.drop(leakage_cols, axis=1, errors='ignore')
    
    categorical_cols = [col for col in ['state', 'candidate', 'party'] if col in X_raw.columns]
    X = pd.get_dummies(X_raw, columns=categorical_cols, drop_first=False)
    X = X.loc[:, ~X.columns.duplicated()]
    X = X.select_dtypes(include=['number', 'bool']).astype(float)
    y = df['vote_share']
    return X, y


def train_xgboost_model(features_path):
    """Train XGBoost regression model for election vote-share prediction."""
    X, y = prepare_training_data(features_path)
    if X is None:
        return None

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        random_state=42,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    score = mean_absolute_error(y_test, y_pred)
    print(f'XGBoost MAE: {score:.4f}')

    os.makedirs('models', exist_ok=True)
    model_path = os.path.join('models', 'xgboost_model.pkl')
    joblib.dump({'model': model, 'feature_columns': X.columns.tolist()}, model_path)
    print(f'Model saved to {model_path}')
    return model


if __name__ == '__main__':
    features_path = os.path.join('data', 'processed', 'engineered_features.csv')
    if os.path.exists(features_path):
        train_xgboost_model(features_path)
    else:
        print('Features file not found. Run feature engineering first.')

