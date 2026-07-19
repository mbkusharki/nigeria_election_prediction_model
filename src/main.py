"""
Main pipeline script for Nigeria Election Prediction Model.
Orchestrates data preprocessing, feature engineering, model training, and ensemble.
"""

import os
import subprocess
import sys

# Configure stdout and stderr to use UTF-8 to prevent UnicodeEncodeError on Windows
for stream in [sys.stdout, sys.stderr]:
    if stream and hasattr(stream, 'reconfigure'):
        stream.reconfigure(encoding='utf-8')

def run_data_collection():
    """Run all data preprocessing scripts."""
    print("=== Running Data Preprocessing ===")

    scripts = [
        'src/data_preprocessing/world_bank_data.py',
        'src/data_preprocessing/nbs_economic_data.py',
        'src/data_preprocessing/cbn_statistical_data.py',
        'src/data_preprocessing/google_trends_data.py',
        'src/data_preprocessing/twitter_data.py',
        'src/data_preprocessing/acled_data.py',
        'src/data_preprocessing/nigeria_watch_data.py',
        'src/data_preprocessing/afrobarometer_data.py',
        'src/data_preprocessing/public_polling_data.py',
        'src/data_preprocessing/inec_voter_data.py',
        'src/data_preprocessing/historical_election_data.py',
        'src/data_preprocessing/erad_election_data.py',
        'src/data_preprocessing/geospatial_data.py'
    ]

    failed_scripts = []
    for script in scripts:
        if os.path.exists(script):
            print(f"Running {script}...")
            try:
                subprocess.run([sys.executable, script], check=True)
                print(f"✓ {script} completed successfully")
            except subprocess.CalledProcessError as e:
                print(f"⚠️ Warning: {script} failed with error: {e}")
                failed_scripts.append(script)
        else:
            print(f"⚠️ Warning: Script {script} not found")
            failed_scripts.append(script)

    if failed_scripts:
        print("Some data collection scripts did not complete. The pipeline will continue with available data sources.")
        print("Failed scripts:")
        for failed in failed_scripts:
            print(f" - {failed}")

def run_feature_engineering():
    """Run feature engineering."""
    print("=== Running Feature Engineering ===")

    script = 'src/feature_engineering/create_features.py'
    if os.path.exists(script):
        try:
            subprocess.run([sys.executable, script], check=True)
            print("✓ Feature engineering completed successfully")
        except subprocess.CalledProcessError as e:
            print(f"✗ Error in feature engineering: {e}")
            print("Pipeline halted due to feature engineering failure.")
            sys.exit(1)
    else:
        print("✗ Feature engineering script not found")
        sys.exit(1)

def run_model_training():
    """Train all models."""
    print("=== Training Models ===")

    models = [
        'src/models/xgboost_model.py',
        'src/models/lstm_model.py',
        'src/models/bert_sentiment.py',
        'src/models/bayesian_ensemble.py'
    ]

    for model_script in models:
        if os.path.exists(model_script):
            print(f"Training {model_script}...")
            try:
                subprocess.run([sys.executable, model_script], check=True)
                print(f"✓ {model_script} trained successfully")
            except subprocess.CalledProcessError as e:
                print(f"✗ Error training {model_script}: {e}")
                print("Pipeline halted due to model training failure.")
                sys.exit(1)
        else:
            print(f"✗ Model script {model_script} not found")
            sys.exit(1)

def run_ensemble():
    """Run ensemble methods."""
    print("=== Running Ensemble ===")

    script = 'src/ensemble/ensemble_methods.py'
    if os.path.exists(script):
        try:
            subprocess.run([sys.executable, script], check=True)
            print("✓ Ensemble completed successfully")
        except subprocess.CalledProcessError as e:
            print(f"✗ Error in ensemble: {e}")
            print("Pipeline halted due to ensemble failure.")
            sys.exit(1)
    else:
        print("✗ Ensemble script not found")
        sys.exit(1)

def main():
    """Main pipeline execution."""
    print("Nigeria Election Prediction Model - 2027")
    print("=======================================")

    # Check if data directories exist
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('models', exist_ok=True)

    # Run pipeline
    run_data_collection()
    run_feature_engineering()
    run_model_training()
    run_ensemble()

    print("Pipeline completed!")
    print("Check data/processed/ for results and models/ for trained models.")

if __name__ == "__main__":
    main()

