# Credit Union - Churn Prediction Demo Script

**Presenter:** [Presenter]  
**Duration:** ~25 minutes + Q&A  
**Account:** PIGEON_CALCUTTA.CHURN_DEMO  

---

## Pre-Demo Setup

- Data is already populated (stored procedures ran)
- Import both notebooks into Snowsight Workspaces
- Add packages to notebook 01: `plotly`, `numpy`, `pandas`
- Add packages to notebook 02: `plotly`, `numpy`, `pandas`, `xgboost`, `shap`, `scikit-learn`, `snowflake-ml-python`
- Open Streamlit app and confirm it loads
- Have `demo_act1_data.sql` loaded as a worksheet

---

## Opening (2 min)

> "You've seen the ML Functions quickstart — classification and forecasting in pure SQL. Today I want to show you the full Python ML workflow for a real credit union use case: **predicting member churn.**"

> "Everything runs natively in Snowflake — no external tools, no data movement, no DataRobot license. And we get per-member explanations of why the model made each prediction."

**Transition:** "Let me start with the data."

---

## Act 1: The Data (2 min)

**Where:** Snowsight worksheet — `demo_act1_data.sql`

Run each statement. Say:

> "5,000 members, half a million transactions over 12 months, login activity, product holdings, service history. This is shaped like your core banking data — and it's already in Snowflake. No ETL to an external platform."

**Transition:** "Let's turn this into predictive features."

---

## Act 2: Feature Engineering — Notebook 01 (6 min)

**Where:** Snowsight Notebook `01_feature_engineering`

| Cell | What it does | What to say |
|------|-------------|-------------|
| **1** (Setup) | Connects to CHURN_DEMO | "We're pointed at our demo schema. All compute runs on your Snowflake warehouse." |
| **3** (Load raw data) | Shows member counts, churn rate | "5,000 members, 15% churned. Realistic for a credit union." |
| **4** (Churn by segment) | Bar charts by age group + branch | "Already you can see churn varies by segment. Younger members and certain branches have higher rates. But we need more signal to act on." |
| **5** (markdown) | Category 1 header | "Now we start building features. Category 1 is cash flow — the strongest signal." |
| **6** (Cash flow SQL) | Computes 6 cash flow features | "This SQL calculates deposit frequency changes, withdrawal spikes, net cash flow, days since last deposit, and transfer-out ratio. These quantify what your tellers notice in individual conversations — but across all members at once." |
| **7** (Cash flow viz) | Histograms churned vs retained | "Look at the separation. Churned members cluster at negative deposit changes and high transfer-out ratios. The model will pick this up, but your analysts can understand these features intuitively." |
| **9** (Balance health) | Balance velocity, % of peak, volatility | "Balance velocity is the slope of the account over 90 days. Negative means it's draining. You can literally see the churners separating on this one feature." |
| **11** (Digital) | Login frequency, mobile score | "When login frequency drops, it's an early warning — often 30-60 days before the money moves. Mobile-engaged members churn less because switching costs are higher." |
| **13** (Products) | Product count, direct deposit, loans | "Members with 3+ products almost never churn. And when direct deposit stops — that's your single strongest signal." |
| **15** (Service) | Complaints, overdrafts, fees | "Complaints and fees accelerate churn. Multiple overdraft fees without resolution? They're gone within 60 days." |
| **17** (Profile) | Tenure, age, income, distance | "Basic demographics for baseline context. New young members far from a branch are highest baseline risk." |
| **19** (Merge) | Combines all 30 features | "30 features, 6 categories, all computed in Snowflake. This is our feature table." |
| **20** (Write) | Saves to CHURN_FEATURES | "Written back to a Snowflake table — ready for model training. No data left the platform." |
| **21** (Correlation) | Heatmap | "Quick sanity check — features correlate the way we'd expect. Balance velocity and days since deposit are related but not redundant." |

**Key line before transitioning:**

> "In DataRobot, you'd upload a flat file and hope AutoML figures out what matters. Here, you engineer domain-specific features your team understands — and you do it where the data already lives."

**Transition:** "Features are ready. Let's train a model."

---

## Act 3: Model Training — Notebook 02 (6 min)

**Where:** Snowsight Notebook `02_model_training`

| Cell | What it does | What to say |
|------|-------------|-------------|
| **1** (Setup) | Connects + imports | "Same setup. We import XGBoost, SHAP for explainability, and sklearn for evaluation." |
| **3** (Load features) | Loads CHURN_FEATURES table | "Loading the feature table we just built. 5,000 members, 30 features." |
| **5** (Prep data) | Encodes categoricals, splits 80/20 | "Standard ML prep. Encode categoricals, stratified split so both sets have 15% churn. We handle class imbalance with scale_pos_weight." |
| **7** (Train) | Trains XGBoost | "One cell to train XGBoost. This replaces DataRobot's AutoML — but you control the parameters and understand exactly what's happening." |
| **8** (Cross-val) | 5-fold CV AUC | "Cross-validation confirms the model generalizes — not overfitting to one split." |
| **10** (Metrics) | AUC, classification report | "AUC around 0.85-0.90. Strong but not suspiciously perfect — it's learning real patterns." |
| **11** (ROC curve) | Chart | "ROC curve — well above the diagonal. Good separation." |
| **12** (Confusion matrix) | Heatmap | "Confusion matrix — you can see the tradeoff between catching churners and false alarms." |
| **14** (SHAP) | Generates SHAP values | "This is the explainability piece. SHAP tells you WHY each prediction was made — which features pushed each member toward or away from churn. DataRobot charges extra for this. Here it's built in." |
| **15** (Feature importance) | Global SHAP bar chart | "Global importance — what matters most across all members. Balance velocity, days since last deposit, transfer-out ratio are the top drivers." |
| **17** (Score all) | Writes CHURN_PREDICTIONS | "Score every member, assign risk tiers — High, Medium, Low. This feeds the dashboard." |
| **18** (Save SHAP) | Writes SHAP_EXPLANATIONS | "Save per-member explanations so the dashboard can show WHY for each individual." |
| **20** (Registry) | Logs to Model Registry | "Model Registry. Versioned, auditable, governed. When NCUA auditors ask 'what model made this decision?' — you point here. Full reproducibility." |
| **22** (Example) | Shows one member's top factors | "Here's one high-risk member. Direct deposit stopped, balance cratering, no mobile login. The model identified exactly the signals we'd expect." |

**Key line before transitioning:**

> "That's what your data science team builds. Now let me show you what your branch managers see day-to-day."

---

## Act 4: Streamlit Dashboard (8 min)

**Where:** Streamlit app `CHURN_RISK_DASHBOARD`

### Page 1: Risk Overview (2 min)

| Element | What to say |
|---------|-------------|
| KPI cards | "744 high risk, 183 medium. That's your action list." |
| Donut chart | "Risk tier distribution at a glance." |
| Probability histogram | "Nice spread — some members at 40%, 60%, 80%. Not just binary. The model gives nuance." |
| Heatmap | "Churn risk by branch and age group. Younger members are concentrated here. That's actionable for your marketing team." |
| Feature importance | "Global drivers — same as the notebook, but accessible to non-technical users." |

**Say:** "This is your operations team's daily view. No need to open a notebook or DataRobot."

### Page 2: Feature Explorer (1 min)

| Element | What to say |
|---------|-------------|
| Violin plots | "Your data science team validates the model here. See how balance velocity cleanly separates the groups." |
| Scatter plot | "You can explore any feature pair. The color separation shows the model is learning real signal." |

### Page 3: Member Deep Dive (4 min) — THE MONEY SHOT

| Step | What to say |
|------|-------------|
| Select a **50-70% member** | "Let me pick someone in the middle — not obvious churn, but elevated risk." |
| Profile card | "Here's who they are. 3 years tenure, checking and savings, Mesa branch." |
| Gauge at 65% | "65% churn probability. Not certain, but worth a call." |
| **SHAP waterfall** | "Here's the WHY. Red bars push toward churn, blue bars push toward staying. Their deposit frequency dropped and balance is declining — but they still have an active loan and multiple products holding them. It's a tug of war." |
| Now pick an **85%+ member** | "Compare this one. Much stronger signals — direct deposit stopped, balance cratering, no digital engagement. This person is almost gone." |
| Balance chart | "You can see exactly when the account started draining." |
| Login chart | "And the disengagement timeline." |

**Key line:**

> "This is what your branch managers would use. WHO is at risk, WHY, and they can take action — call them, offer a rate match, waive a fee. The model tells your team where to focus."

### Page 4: Model Insights (1 min)

| Element | What to say |
|---------|-------------|
| ROC curve | "Strong model performance." |
| Threshold slider | "You can tune sensitivity. More aggressive catches more churners but more false positives." |
| Model metadata | "Full transparency — algorithm, version, training date. Everything an auditor would ask for." |

---

## Closing (2 min)

> "What you just saw is the complete ML lifecycle — feature engineering, training, registry, explainability, production dashboard — all in Snowflake."

> "Three things:"

1. **"Data never leaves."** No export, no egress, no security risk.
2. **"Governance built in."** Model Registry + RBAC = NCUA ready.
3. **"Tools your team knows."** Notebooks and SQL, not a proprietary UI.

> "And cost: this runs on your existing compute. No per-seat DataRobot licenses."

> "Questions?"

---

## Likely Questions

| Question | Answer |
|----------|--------|
| "How does retraining work?" | "Snowflake Tasks schedule it weekly/monthly. New version logs to Registry, compare before promoting." |
| "Can we use our own data?" | "Swap in your tables, adjust date refs. Features map to standard credit union data." |
| "Real-time scoring?" | "Batch daily/weekly is typical. Real-time via UDF if needed." |
| "vs DataRobot AutoML?" | "DataRobot is zero-code. This gives control for teams with data science talent — and avoids vendor lock-in." |
| "vs the SQL ML Functions quickstart?" | "SQL option for analysts, Python option for data scientists. Both native to Snowflake." |
| "How long to build?" | "Feature engineering takes the most thought — few days with real data. Training and dashboard are fast after that." |

---

## If Running Short

Skip in this order:
1. Feature Explorer (Page 2)
2. Model Insights (Page 4)
3. Categories 3-6 in notebook 01 (just mention them)
4. Cross-validation + confusion matrix in notebook 02

**Never skip:** Member Deep Dive with SHAP waterfall. That's the closer.
