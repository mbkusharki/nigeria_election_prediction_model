"""
Feature engineering module.
Combines available data sources into a model-ready feature matrix.
"""

import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def clean_column_names(df):
    """Normalize source-specific column names into predictable snake_case names."""
    df = df.copy()
    df.columns = [
        str(col).strip().lower().replace(" ", "_").replace("-", "_")
        for col in df.columns
    ]
    return df


def load_csv_if_exists(path, description):
    if os.path.exists(path):
        try:
            df = clean_column_names(pd.read_csv(path))
            print(f"{description} loaded from {path}")
            return df
        except Exception as e:
            print(f"Warning: Could not load {description}: {e}")
            return pd.DataFrame()
    return pd.DataFrame()


def load_first_available(paths, description):
    for path in paths:
        df = load_csv_if_exists(path, description)
        if not df.empty:
            return df
    print(f"{description} not available")
    return pd.DataFrame()


def normalize_world_bank(df):
    if df.empty or 'year' in df.columns:
        return df

    year_cols = [col for col in df.columns if col.startswith('yr') and col[2:].isdigit()]
    if 'series' not in df.columns or not year_cols:
        return df

    indicator_names = {
        'ny.gdp.pcap.cd': 'gdp_per_capita',
        'fp.cpi.totl.zg': 'inflation',
        'sl.uem.totl.zs': 'unemployment',
    }
    long_df = df.melt(id_vars='series', value_vars=year_cols, var_name='year', value_name='value')
    normalized_series = long_df['series'].str.lower().map(indicator_names).fillna(long_df['series'])
    long_df = long_df.assign(
        year=long_df['year'].str.replace('yr', '', regex=False).astype(int),
        series=normalized_series,
    )
    wide_df = long_df.pivot_table(index='year', columns='series', values='value', aggfunc='mean').reset_index()
    wide_df.columns.name = None
    return wide_df


def normalize_voters(df):
    if df.empty:
        return df

    df = df.rename(columns={
        'registeredvoters': 'registered_voters',
        'eligiblevoters': 'eligible_voters',
        'noofpollingunits': 'polling_units',
        'noofwards': 'wards',
        'nooflgas': 'lgas',
    })
    if 'state' not in df.columns:
        return pd.DataFrame()

    numeric_cols = [col for col in df.select_dtypes(include=[np.number]).columns if col != 'year']
    if not numeric_cols:
        return df[['state']].drop_duplicates()
    return df.groupby('state', as_index=False)[numeric_cols].sum()


def normalize_social(df):
    if df.empty:
        return df

    numeric_cols = [col for col in df.select_dtypes(include=[np.number]).columns if col != 'year']
    if not numeric_cols:
        return pd.DataFrame()
    return pd.DataFrame([{f'social_{col}': df[col].mean() for col in numeric_cols}])


def ensure_vote_share(election_results):
    if election_results is None or election_results.empty or 'vote_share' in election_results.columns:
        return election_results

    df = election_results.copy()
    vote_cols = [col for col in ['votes', 'candidate_votes', 'valid_votes'] if col in df.columns]
    total_cols = [col for col in ['total_votes', 'total_valid_votes', 'valid_votes_total'] if col in df.columns]
    if vote_cols and total_cols:
        votes_col = vote_cols[0]
        total_col = total_cols[0]
        df['vote_share'] = np.where(df[total_col] > 0, (df[votes_col] / df[total_col]) * 100, np.nan)
        return df

    candidate_vote_cols = [
        col for col in df.select_dtypes(include=[np.number]).columns
        if col not in ['year', 'election_year', 'turnout', 'registered_voters']
    ]
    if 'state' in df.columns and len(candidate_vote_cols) >= 2:
        id_vars = [col for col in df.columns if col not in candidate_vote_cols]
        long_df = df.melt(id_vars=id_vars, value_vars=candidate_vote_cols, var_name='candidate', value_name='votes')
        totals = long_df.groupby('state')['votes'].transform('sum')
        long_df['vote_share'] = np.where(totals > 0, (long_df['votes'] / totals) * 100, np.nan)
        return long_df

    return df


def load_all_data():
    """Load all available data sources from processed first, then raw fallbacks."""
    data_dir = os.path.join('data', 'processed')
    raw_dir = os.path.join('data', 'raw')

    world_bank = normalize_world_bank(load_first_available([
        os.path.join(data_dir, 'world_bank_economic_data.csv'),
        os.path.join(raw_dir, 'world_bank_economic_data.csv'),
    ], 'World Bank economic data'))

    nbs = load_csv_if_exists(os.path.join(data_dir, 'nbs_economic_indicators.csv'), 'NBS economic data')
    cbn = load_csv_if_exists(os.path.join(data_dir, 'cbn_statistical_indicators.csv'), 'CBN statistical data')
    economic_frames = [df for df in [world_bank, nbs, cbn] if not df.empty]
    economic = pd.concat(economic_frames, axis=0, join='outer') if economic_frames else pd.DataFrame()

    polling_frames = [
        load_csv_if_exists(os.path.join(data_dir, 'public_polling_summary.csv'), 'Public polling summary data'),
        load_csv_if_exists(os.path.join(data_dir, 'afrobarometer_approval.csv'), 'Afrobarometer polling data'),
    ]
    polling_frames = [df for df in polling_frames if not df.empty]
    polling = pd.concat(polling_frames, axis=0, join='outer') if polling_frames else pd.DataFrame()
    security_frames = [
        load_csv_if_exists(os.path.join(data_dir, 'acled_security_index.csv'), 'ACLED security data'),
        load_csv_if_exists(os.path.join(data_dir, 'nigeria_watch_security_index.csv'), 'Nigeria Watch security data'),
    ]
    security_frames = [df for df in security_frames if not df.empty]
    security = pd.concat(security_frames, axis=1, join='outer') if security_frames else pd.DataFrame()
    if not security.empty:
        security = security.loc[:, ~security.columns.duplicated()]

    voters = normalize_voters(load_first_available([
        os.path.join(data_dir, 'inec_voter_by_state.csv'),
        os.path.join(raw_dir, 'inec_voter_register.csv'),
    ], 'INEC voter registration data'))

    google_trends = load_first_available([
        os.path.join(data_dir, 'google_trends_candidates.csv'),
        os.path.join(raw_dir, 'google_trends_candidates.csv'),
    ], 'Google Trends candidate data')
    sentiment = load_first_available([
        os.path.join(data_dir, 'twitter_sentiment_candidates.csv'),
        os.path.join(raw_dir, 'twitter_sentiment.csv'),
    ], 'News/Twitter sentiment data')
    social_frames = [df for df in [google_trends, sentiment] if not df.empty]
    social = normalize_social(pd.concat(social_frames, axis=1, join='outer')) if social_frames else pd.DataFrame()

    election_results = pd.DataFrame()
    for path in [
        os.path.join(data_dir, 'historical_election_results_state.csv'),
        os.path.join(data_dir, 'erad_election_results_state.csv'),
        os.path.join(data_dir, 'election_results_state.csv'),
        os.path.join(data_dir, 'erad_2023_results.csv'),
        os.path.join(raw_dir, 'erad_2023_presidential_results.csv'),
    ]:
        election_results = load_csv_if_exists(path, 'Historical election results')
        if not election_results.empty:
            break
    election_results = ensure_vote_share(election_results)

    if election_results.empty:
        print('Warning: Historical election results not available. Feature creation will continue without a target variable.')
        election_results = None
    elif 'vote_share' not in election_results.columns:
        print('Warning: Historical election results loaded, but no vote_share target could be derived.')

    return economic, polling, security, voters, social, election_results


def create_features(economic, polling, security, voters, social, election_results):
    """Create a feature set for election prediction from real available sources."""
    if election_results is not None and 'state' in election_results.columns:
        df = election_results.copy()
    else:
        state_sources = [polling, security, voters]
        states = []
        for src in state_sources:
            if src is not None and not src.empty and 'state' in src.columns:
                states = src['state'].dropna().unique().tolist()
                if states:
                    break
        if not states:
            states = ['Nigeria']
            print('Warning: No state-level source available. Building a national-level feature row only.')
        df = pd.DataFrame({'state': states})

    if not economic.empty and 'year' in economic.columns:
        economic_sorted = economic.sort_values('year')
        for col in economic_sorted.select_dtypes(include=[np.number]).columns:
            if col == 'year':
                continue
            values = economic_sorted[col].dropna()
            if not values.empty:
                df[f'economic_{col}'] = values.iloc[-1]
    else:
        print('Warning: Economic indicators are not available.')

    if polling is not None and not polling.empty:
        polling_work = polling.copy()
        if 'candidate' in polling_work.columns and 'election_year' in polling_work.columns and 'candidate' in df.columns and 'election_year' in df.columns:
            df = df.merge(polling_work, on=['election_year', 'candidate'], how='left', suffixes=('', '_poll'))
        elif 'state' in polling_work.columns:
            df = df.merge(polling_work, on='state', how='left', suffixes=('', '_poll'))
        else:
            for col in polling_work.select_dtypes(include=[np.number]).columns:
                if col != 'election_year':
                    df[f'polling_{col}'] = polling_work[col].mean()
    else:
        print('Warning: Polling data is missing; continuing without polling features.')

    if security is not None and not security.empty:
        security_work = security.copy()
        if 'year' in security_work.columns and 'election_year' in df.columns:
            security_work = security_work.rename(columns={'year': 'election_year'})
        if {'state', 'election_year'}.issubset(security_work.columns) and {'state', 'election_year'}.issubset(df.columns):
            df = df.merge(security_work, on=['state', 'election_year'], how='left', suffixes=('', '_security'))
        elif 'state' in security_work.columns:
            security_latest = security_work.copy()
            if 'election_year' in security_latest.columns:
                security_latest = security_latest[security_latest['election_year'] == security_latest['election_year'].max()]
            df = df.merge(security_latest, on='state', how='left', suffixes=('', '_security'))
        else:
            for col in security_work.select_dtypes(include=[np.number]).columns:
                if col not in ['year', 'election_year']:
                    df[f'security_{col}'] = security_work[col].mean()
    else:
        print('Warning: Security data is missing; continuing without security features.')

    if voters is not None and not voters.empty and 'state' in voters.columns:
        df = df.merge(voters, on='state', how='left')
    else:
        print('Warning: Voter registration data is missing; continuing without voter features.')

    if social is not None and not social.empty:
        for col in social.columns:
            df[col] = social[col].iloc[0]
    else:
        print('Warning: Social media data is missing; continuing without social features.')

    # Raw vote counts identify the target and leak vote_share. Keep them in the
    # source CSV, but exclude them from the model feature table.
    df = df.drop(['votes', 'total_votes', 'source'], axis=1, errors='ignore')

    categorical_cols = [col for col in ['state', 'candidate'] if col in df.columns]
    if categorical_cols:
        df = pd.concat([df, pd.get_dummies(df[categorical_cols], prefix=categorical_cols)], axis=1)

    df = df.dropna(axis=1, how='all')
    df = df.fillna(df.mean(numeric_only=True))
    numerical_cols = [col for col in df.select_dtypes(include=[np.number]).columns if col != 'vote_share' and not df[col].isna().all()]
    if numerical_cols:
        scaled_values = StandardScaler().fit_transform(df[numerical_cols])
        scaled_df = pd.DataFrame(scaled_values, columns=numerical_cols, index=df.index)
        df = pd.concat([df.drop(columns=numerical_cols), scaled_df], axis=1)
    else:
        print('Warning: No numerical features found for scaling.')

    os.makedirs(os.path.join('data', 'processed'), exist_ok=True)
    output_path = os.path.join('data', 'processed', 'election_features.csv')
    df.to_csv(output_path, index=False)
    print(f'Feature matrix saved to {output_path}')
    return df


def save_features(df):
    output_path = os.path.join('data', 'processed', 'engineered_features.csv')
    df.to_csv(output_path, index=False)
    print(f'Engineered features saved to {output_path}')


if __name__ == '__main__':
    try:
        features_df = create_features(*load_all_data())
        save_features(features_df)
        if 'vote_share' not in features_df.columns:
            print('Feature engineering completed, but no vote_share target is available for supervised training.')
        else:
            print('Feature engineering completed successfully')
    except FileNotFoundError as e:
        print(f'Data file not found: {e}')
        print('Please run data collection scripts first.')
    except Exception as e:
        print(f'Error in feature engineering: {e}')
        print('Please check data formats and try again.')






