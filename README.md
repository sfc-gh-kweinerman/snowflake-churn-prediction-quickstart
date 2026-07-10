# Credit Union Churn Prediction with Snowflake ML

Predict member churn using Snowflake's native ML capabilities — feature engineering, XGBoost model training, Model Registry, SHAP explainability, and a Streamlit-in-Snowflake dashboard. No external ML platforms required.

## What You'll Build

1. **30 behavioral features** across 6 categories (cash flow, balance health, digital engagement, product relationships, service experience, member profile)
2. **XGBoost churn classifier** trained and stored in Snowflake's Model Registry
3. **Per-member SHAP explanations** showing why each member is flagged
4. **Streamlit dashboard** with risk overview, feature exploration, member deep-dive, and model insights

## Prerequisites

- Snowflake account with `ACCOUNTADMIN` role (or a role with CREATE SCHEMA, CREATE PROCEDURE, CREATE STREAMLIT privileges)
- Snowsight access (for notebooks and Streamlit)
- A warehouse (default: `DEMO_WH`)

## Architecture

```
Raw Data (5 tables)
    → Feature Engineering (Notebook 01 → CHURN_FEATURES table)
        → Model Training (Notebook 02 → CHURN_PREDICTIONS + SHAP_EXPLANATIONS)
            → Streamlit Dashboard (interactive exploration)
```

## Quickstart (15 minutes)

### Step 1: Create Schema and Generate Data

Open a Snowsight SQL worksheet and run:

```sql
-- Create the demo schema
USE ROLE ACCOUNTADMIN;
CREATE DATABASE IF NOT EXISTS YOUR_DATABASE;
CREATE SCHEMA IF NOT EXISTS YOUR_DATABASE.CHURN_DEMO;
USE SCHEMA YOUR_DATABASE.CHURN_DEMO;
USE WAREHOUSE DEMO_WH;
```

Then run `setup.sql` to create all table definitions.

Next, create the data generation stored procedures by running each `GENERATE_*` procedure from the setup (see [Data Generation](#data-generation) below), then call them:

```sql
CALL GENERATE_MEMBERS();
CALL GENERATE_TRANSACTIONS();
CALL GENERATE_DIGITAL_ACTIVITY();
CALL GENERATE_PRODUCTS();
CALL GENERATE_SERVICE_INTERACTIONS();
```

This creates ~5,000 synthetic credit union members with 12 months of realistic transaction history.

### Step 2: Run Feature Engineering

1. In Snowsight, go to **Projects → Notebooks → Import .ipynb**
2. Import `notebooks/01_feature_engineering.ipynb`
3. Set database: `YOUR_DATABASE`, schema: `CHURN_DEMO`, warehouse: `DEMO_WH`
4. Add packages: `plotly`, `numpy`, `pandas`
5. Run all cells

This computes 30 features and writes them to the `CHURN_FEATURES` table.

### Step 3: Train the Model

1. Import `notebooks/02_model_training.ipynb`
2. Add packages: `plotly`, `numpy`, `pandas`, `xgboost`, `shap`, `scikit-learn`, `snowflake-ml-python`
3. Run all cells

This trains XGBoost, generates SHAP explanations, and writes:
- `CHURN_PREDICTIONS` — probability + risk tier for every member
- `SHAP_EXPLANATIONS` — per-member feature attributions
- Model Registry entry: `CHURN_PREDICTOR v1`

### Step 4: Deploy the Dashboard

1. Create an internal stage:
```sql
CREATE STAGE IF NOT EXISTS STREAMLIT_STAGE DIRECTORY = (ENABLE = TRUE);
```

2. Upload the Streamlit files (via Snowsight UI or PUT):
```sql
PUT file://streamlit_app/main.py @STREAMLIT_STAGE/churn_dashboard AUTO_COMPRESS=FALSE OVERWRITE=TRUE;
PUT file://streamlit_app/pages/1_Risk_Overview.py @STREAMLIT_STAGE/churn_dashboard/pages/ AUTO_COMPRESS=FALSE OVERWRITE=TRUE;
PUT file://streamlit_app/pages/2_Feature_Explorer.py @STREAMLIT_STAGE/churn_dashboard/pages/ AUTO_COMPRESS=FALSE OVERWRITE=TRUE;
PUT file://streamlit_app/pages/3_Member_Deep_Dive.py @STREAMLIT_STAGE/churn_dashboard/pages/ AUTO_COMPRESS=FALSE OVERWRITE=TRUE;
PUT file://streamlit_app/pages/4_Model_Insights.py @STREAMLIT_STAGE/churn_dashboard/pages/ AUTO_COMPRESS=FALSE OVERWRITE=TRUE;
PUT file://environment.yml @STREAMLIT_STAGE/churn_dashboard/ AUTO_COMPRESS=FALSE OVERWRITE=TRUE;
```

3. Create the Streamlit app:
```sql
CREATE OR REPLACE STREAMLIT CHURN_RISK_DASHBOARD
  ROOT_LOCATION = '@STREAMLIT_STAGE/churn_dashboard'
  MAIN_FILE = 'main.py'
  QUERY_WAREHOUSE = 'DEMO_WH';
```

4. Open the app in Snowsight → Streamlit Apps → `CHURN_RISK_DASHBOARD`

## Project Structure

```
├── README.md                    ← You are here
├── setup.sql                    ← Schema DDL + table definitions
├── demo_act1_data.sql           ← Quick data exploration queries
├── environment.yml              ← Streamlit-in-Snowflake packages
├── notebooks/
│   ├── 01_feature_engineering.ipynb   ← 30 features across 6 categories
│   └── 02_model_training.ipynb        ← XGBoost + SHAP + Model Registry
└── streamlit_app/
    ├── main.py                  ← App entry point
    └── pages/
        ├── 1_Risk_Overview.py   ← KPIs, heatmaps, risk distribution
        ├── 2_Feature_Explorer.py ← Feature distributions & correlations
        ├── 3_Member_Deep_Dive.py ← Per-member SHAP explainability
        └── 4_Model_Insights.py  ← ROC, confusion matrix, model metadata
```

## Feature Categories

| # | Category | Features | Key Signal |
|---|----------|----------|------------|
| 1 | Cash Flow | 6 | Deposit frequency drops, transfer-outs spike |
| 2 | Balance Health | 4 | Account balance draining over time |
| 3 | Digital Engagement | 5 | Login frequency drops, mobile disengagement |
| 4 | Product Relationship | 6 | Direct deposit stops, few products held |
| 5 | Service Experience | 4 | Complaints and fees accelerating |
| 6 | Member Profile | 4 | New members, young, far from branch |

## Data Generation

The synthetic data uses stored procedures that generate realistic credit union patterns:
- **Churned members** (15%) show declining deposits, balance drain, login dropoff, and increased transfers out
- **Signal strength varies**: 55% show strong signals, 30% moderate, 15% subtle — creating a realistic probability spread
- **Some retained members** show temporary churn-like dips (12%) — creating realistic false positive signals

To reset data from scratch:
```sql
CALL GENERATE_MEMBERS();
CALL GENERATE_TRANSACTIONS();
CALL GENERATE_DIGITAL_ACTIVITY();
CALL GENERATE_PRODUCTS();
CALL GENERATE_SERVICE_INTERACTIONS();
CALL RUN_FEATURE_ENGINEERING();
CALL RUN_MODEL_TRAINING();
```

## Customizing for Your Data

To use your own data instead of synthetic:

1. Map your tables to the expected schema (MEMBERS, TRANSACTIONS, DIGITAL_ACTIVITY, etc.)
2. Adjust date references in the feature engineering notebook (currently uses `2025-07-01` as reference date)
3. Modify feature SQL to match your column names
4. Re-run notebooks 01 and 02

The features are designed around standard credit union/banking data — deposits, withdrawals, logins, products, and service interactions.

## Resources

- [Snowflake ML Functions Quickstart](https://www.snowflake.com/en/developers/guides/getting-started-with-snowflake-cortex-ml-forecasting-and-classification/)
- [Snowflake Model Registry Documentation](https://docs.snowflake.com/en/developer-guide/snowflake-ml/model-registry/overview)
- [Streamlit in Snowflake](https://docs.snowflake.com/en/developer-guide/streamlit/about-streamlit)
- [SHAP Documentation](https://shap.readthedocs.io/)
