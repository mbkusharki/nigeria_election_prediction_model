"""
2027 Nigeria Presidential Election Scenario Forecaster.
Projects state-by-state vote shares, constitutional 25% threshold achievement,
and overall winner for 2027 using the trained ML ensemble.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd

# Add project root to path if needed
sys.path.insert(0, os.path.abspath('.'))

try:
    from src.ensemble.ensemble_methods import load_models, transform_features_for_model, normalize_vote_shares
except ImportError:
    from ensemble_methods import load_models, transform_features_for_model, normalize_vote_shares


NIGERIA_STATES = [
    'Abia', 'Adamawa', 'Akwa Ibom', 'Anambra', 'Bauchi', 'Bayelsa', 'Benue', 'Borno',
    'Cross River', 'Delta', 'Ebonyi', 'Edo', 'Ekiti', 'Enugu', 'FCT', 'Gombe',
    'Imo', 'Jigawa', 'Kaduna', 'Kano', 'Katsina', 'Kebbi', 'Kogi', 'Kwara',
    'Lagos', 'Nasarawa', 'Niger', 'Ogun', 'Ondo', 'Osun', 'Oyo', 'Plateau',
    'Rivers', 'Sokoto', 'Taraba', 'Yobe', 'Zamfara'
]

CANDIDATES_2027 = [
    {'candidate': 'Bola Tinubu', 'party': 'APC'},
    {'candidate': 'Atiku Abubakar', 'party': 'PDP'},
    {'candidate': 'Peter Obi', 'party': 'LP'},
    {'candidate': 'Rabiu Kwankwaso', 'party': 'NNPP'}
]


def build_2027_feature_matrix(base_features_path='data/processed/engineered_features.csv'):
    """Constructs the 2027 scenario feature dataframe using latest available indicators."""
    rows = []
    
    # Load existing engineered features to extract latest state-level demographics/economic baselines
    base_df = pd.DataFrame()
    if os.path.exists(base_features_path):
        try:
            base_df = pd.read_csv(base_features_path)
        except Exception:
            pass

    # State demographics lookup from latest recorded historical election
    state_baselines = {}
    if not base_df.empty and 'state' in base_df.columns:
        numeric_cols = base_df.select_dtypes(include=[np.number]).columns.tolist()
        cols_to_avg = [c for c in numeric_cols if c not in ['vote_share', 'election_year']]
        for state, group in base_df.groupby('state'):
            state_baselines[state] = group[cols_to_avg].mean().to_dict()

    for state in NIGERIA_STATES:
        baseline = state_baselines.get(state, {})
        for cand in CANDIDATES_2027:
            row = {
                'state': state,
                'candidate': cand['candidate'],
                'party': cand['party'],
                'election_year': 2027
            }
            row.update(baseline)
            rows.append(row)

    df_2027 = pd.DataFrame(rows)
    return df_2027


def run_2027_prediction():
    """Generates 2027 presidential election forecasts."""
    print("\n==========================================")
    print("Nigeria 2027 Presidential Election Forecast")
    print("==========================================")
    
    models = load_models()
    if not models:
        print("No trained models found. Train models first.")
        return None

    df_2027 = build_2027_feature_matrix()
    predictions = {}
    for name, payload in models.items():
        model = payload['model']
        feature_columns = payload.get('feature_columns')
        X_model = transform_features_for_model(df_2027, feature_columns)
        try:
            if hasattr(model, 'predict'):
                predictions[name] = model.predict(X_model)
        except Exception as e:
            print(f"Error predicting with {name}: {e}")

    if not predictions:
        print("No model predictions available for 2027.")
        return None

    df_2027['raw_prediction'] = np.mean(list(predictions.values()), axis=0)
    df_2027 = normalize_vote_shares(df_2027, pred_col='raw_prediction', out_col='predicted_vote_share')

    # Calculate state winners
    state_winners = []
    for state, group in df_2027.groupby('state'):
        top = group.sort_values(by='predicted_vote_share', ascending=False).iloc[0]
        state_winners.append({
            'state': state,
            'winning_candidate': top['candidate'],
            'winning_party': top['party'],
            'winning_vote_share': top['predicted_vote_share']
        })
    df_state_winners = pd.DataFrame(state_winners)

    # Calculate national summary
    national_summary = []
    total_states = len(NIGERIA_STATES)

    for cand in CANDIDATES_2027:
        c_name = cand['candidate']
        c_df = df_2027[df_2027['candidate'] == c_name]
        mean_share = c_df['predicted_vote_share'].mean()
        states_won = len(df_state_winners[df_state_winners['winning_candidate'] == c_name])
        states_25pct = len(c_df[c_df['predicted_vote_share'] >= 25.0])
        meets_constitutional_threshold = (states_25pct >= 24)

        national_summary.append({
            'candidate': c_name,
            'party': cand['party'],
            'national_mean_share': mean_share,
            'states_won': states_won,
            'states_at_or_above_25pct': states_25pct,
            'meets_25pct_threshold': meets_constitutional_threshold
        })

    df_national = pd.DataFrame(national_summary).sort_values(by='national_mean_share', ascending=False)
    
    # Save results
    os.makedirs(os.path.join('data', 'processed'), exist_ok=True)
    out_path = os.path.join('data', 'processed', 'prediction_2027.csv')
    df_2027.to_csv(out_path, index=False)
    
    summary_path = os.path.join('data', 'processed', 'prediction_2027_summary.csv')
    df_national.to_csv(summary_path, index=False)

    print("\n--- 2027 Projected National Results ---")
    for _, r in df_national.iterrows():
        status = "PASSED" if r['meets_25pct_threshold'] else "NOT MET"
        print(f"{r['candidate']:20s} ({r['party']:4s}): {r['national_mean_share']:5.2f}% avg share | States Won: {r['states_won']:2d} | 25% Threshold in {r['states_at_or_above_25pct']:2d}/37 states ({status})")

    projected_winner = df_national.iloc[0]
    print(f"\nProjected National Winner: {projected_winner['candidate']} ({projected_winner['party']})")
    print(f"Detailed 2027 projections saved to {out_path}")
    return df_2027


if __name__ == '__main__':
    run_2027_prediction()
