# Nigeria Election Prediction Model (2027)

This project aims to predict the outcomes of Nigeria's 2027 presidential elections using a comprehensive ensemble of machine learning models. The architecture incorporates various real data sources including economic indicators, polling data, electoral history, security metrics, social media sentiment, and demographic features.

## Architecture Overview

### Feature Engineering

- **Economic features**: Inflation, GDP growth, unemployment, exchange rates (World Bank, NBS Nigeria, CBN)
- **Polling sentiment**: Afrobarometer approval ratings by region/state
- **Electoral history**: State-level results from 2023 election (YIAGA ERAD Platform)
- **Security index**: ACLED and Nigeria Watch violence/conflict data
- **Social media sentiment**: Twitter/X API and Google Trends data
- **Demographic features**: Voter registration, age/gender breakdowns (INEC)
- **Geospatial features**: State boundaries and zoning (GADM/INEC shapefiles; auto-download attempted if missing)

### Models to Ensemble

- **XGBoost/LightGBM**: For tabular structured data
- **LSTM**: For time-series economic/polling trends
- **BERT/RoBERTa**: Fine-tuned for social media sentiment NLP
- **Bayesian ensemble**: For uncertainty quantification

### Target Variable

- Vote share per candidate per state (regression)
- Winner classification per state (binary/multi-class)

## Data Sources & Requirements

### 📊 Historical Election Results (Ground Truth / Target Variable)

- **YIAGA ERAD Platform** (erad.ng): Clean, structured 2023 presidential results by LGA
- **INEC IReV**: Scanned result sheets, ward-level tallies
- **IFES Election Guide**: Historical turnout 1999–2023

### 🗳️ Public Opinion & Approval Ratings

- **Afrobarometer Nigeria** (afrobarometer.org/countries/nigeria): Governance trust, presidential approval, economic sentiment
- **NOIPolls** (noi-polls.com): Nigeria-specific political polling

### 💰 Economic Indicators

- **World Bank Open Data** (data.worldbank.org/country/NG): GDP per capita, inflation, unemployment
- **NBS Nigeria** (nigerianstat.gov.ng): CPI, unemployment, GDP, poverty rates
- **CBN Statistical Bulletin** (cbn.gov.ng/documents/Statbulletin.asp): Exchange rates, inflation, interest rates
- **IMF World Economic Outlook**: Fiscal balance, current account

### 🔐 Security & Conflict Data

- **ACLED** (acleddata.com): Election-period violence, protest events by LGA
- **Global Terrorism Database** (start.umd.edu/gtd): Terrorism incidents per state
- **Nigeria Watch** (nigeriawatch.org): Political violence incidents

### 👥 Demographic & Voter Registration Data

- **INEC Voter Register** (inecnigeria.org): Registered voters by state/LGA/gender/age
- **NBS Population Data** (nigerianstat.gov.ng): State-level population, age pyramid
- **UN Population Division** (population.un.org): Nigeria long-run demographic projections

### 📱 Social Media Sentiment Data

- **Twitter/X API v2** (Academic tier): Candidate mentions, hashtag trends, sentiment
- **Google Trends** (pytrends library): Search volume for candidate names by state
- **YouTube Data API**: Campaign video engagement

### 🗺️ Geospatial / Zoning Data

- **GADM Nigeria Shapefiles** (gadm.org): LGA/State boundaries
- **Humanitarian Data Exchange**: Nigeria GIS layers
- **INEC Ward Boundaries**: Polling unit geolocation

## Setup & Installation

### Prerequisites

```bash
pip install -r requirements.txt
```

### Environment Variables Required

```bash
# For Twitter API access
export TWITTER_BEARER_TOKEN="your_bearer_token_here"

# For ACLED API access
export ACLED_EMAIL="your_email@acleddata.com"
export ACLED_KEY="your_api_key_here"
```

### Data Acquisition Steps

1. **Prepare local folders:**

   ```bash
   mkdir -p data/raw data/processed
   ```

2. **Optional local manual datasets:**

   ```bash
   # Place optional raw files into data/raw/ if available:
   # - afrobarometer_nigeria.csv
   # - inec_voter_register.csv
   # - erad_2023_presidential_results.csv
   # - gadm41_NGA_1.shp + .dbf, .shx, .prj files
   # - nbs_cpi_inflation.csv, nbs_unemployment.csv, etc.
   # - cbn_exchange_rates.csv, cbn_inflation_interest.csv
   # - nigeria_watch_violence.csv
   ```

   The pipeline will attempt automatic retrieval for ERAD election results and the GADM Nigeria shapefile if local copies are missing.

3. **Run Data Preprocessing Pipeline:**

   ```bash
   python src/main.py
   ```

   The pipeline will:
   - Fetch World Bank economic data (requires internet)
   - Collect Google Trends data (requires internet)
   - Process Twitter data (requires API credentials)
   - Process ACLED security data (requires API credentials)
   - Attempt to retrieve ERAD election results and GADM shapefiles automatically
   - Continue with available data sources if optional local files are missing

## Project Structure

```
data/
├── raw/          # Raw data files (manual downloads + API fetches)
└── processed/    # Processed/cleaned data

src/
├── data_preprocessing/     # Data quality gatekeepers and processing automation
│   ├── world_bank_data.py      # World Bank API
│   ├── nbs_economic_data.py    # NBS Nigeria manual data
│   ├── cbn_statistical_data.py # CBN statistical bulletin
│   ├── google_trends_data.py   # Google Trends API
│   ├── twitter_data.py         # Twitter/X API v2
│   ├── acled_data.py          # ACLED security data
│   ├── nigeria_watch_data.py  # Nigeria Watch violence data
│   ├── afrobarometer_data.py  # Afrobarometer polling
│   ├── inec_voter_data.py     # INEC voter registration
│   ├── geospatial_data.py     # GADM shapefiles
│   └── erad_election_data.py  # YIAGA ERAD election results
├── feature_engineering/ # Feature creation and preprocessing
├── models/              # Individual model implementations
└── ensemble/            # Ensemble methods

models/                  # Saved trained models
notebooks/               # Jupyter notebooks for exploration
```

## Usage

```bash
# Run complete pipeline
python src/main.py

# Run individual components
python src/data_preprocessing/world_bank_data.py
python src/feature_engineering/create_features.py
python src/models/xgboost_model.py
```

## Model Evaluation

The ensemble combines predictions from multiple models using weighted averaging based on:

- Historical accuracy on Nigerian election data
- Feature importance scores
- Model uncertainty estimates

## Contributing

This project uses real election data sources only - no mock data generation. The pipeline now attempts automatic retrieval for ERAD and GADM data, and it will continue with available sources if optional local files are missing.

```

## Installation
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Run data collection scripts
4. Execute feature engineering
5. Train models and ensemble

## Usage
Run the main pipeline: `python src/main.py`
