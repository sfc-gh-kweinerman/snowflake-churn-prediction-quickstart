import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

def get_session():
    from snowflake.snowpark.context import get_active_session; return get_active_session()
@st.cache_data(ttl=300)
def load_predictions():
    session = get_session()
    return session.sql("""
        SELECT p.CHURN_PROBABILITY, p.RISK_TIER, m.CHURNED
        FROM PIGEON_CALCUTTA.CHURN_DEMO.CHURN_PREDICTIONS p
        JOIN PIGEON_CALCUTTA.CHURN_DEMO.MEMBERS m ON p.MEMBER_ID = m.MEMBER_ID
    """).to_pandas()
@st.cache_data(ttl=300)
def load_global_shap():
    session = get_session()
    return session.sql("""
        SELECT FEATURE_NAME, AVG(ABS(SHAP_VALUE)) as MEAN_SHAP,
               AVG(CASE WHEN SHAP_VALUE > 0 THEN SHAP_VALUE ELSE 0 END) as AVG_POS_SHAP,
               AVG(CASE WHEN SHAP_VALUE < 0 THEN SHAP_VALUE ELSE 0 END) as AVG_NEG_SHAP,
               COUNT(*) as SAMPLE_COUNT
        FROM PIGEON_CALCUTTA.CHURN_DEMO.SHAP_EXPLANATIONS
        GROUP BY FEATURE_NAME
        ORDER BY MEAN_SHAP DESC
    """).to_pandas()
@st.cache_data(ttl=300)
def load_shap_distribution():
    session = get_session()
    return session.sql("""
        SELECT FEATURE_NAME, SHAP_VALUE, FEATURE_VALUE
        FROM PIGEON_CALCUTTA.CHURN_DEMO.SHAP_EXPLANATIONS
        WHERE FEATURE_NAME IN (
            SELECT FEATURE_NAME FROM (
                SELECT FEATURE_NAME, AVG(ABS(SHAP_VALUE)) as MEAN_SHAP
                FROM PIGEON_CALCUTTA.CHURN_DEMO.SHAP_EXPLANATIONS
                GROUP BY FEATURE_NAME ORDER BY MEAN_SHAP DESC LIMIT 10
            )
        )
        SAMPLE (5000 ROWS)
    """).to_pandas()
st.title("Model Insights")
st.markdown("Model performance metrics, feature importance, and explainability details")

df = load_predictions()

# Convert booleans
df['CHURNED'] = df['CHURNED'].astype(int)

# --- Model Performance ---
st.markdown("### Model Performance Metrics")

# Calculate metrics
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, confusion_matrix

y_true = df['CHURNED'].values
y_prob = df['CHURN_PROBABILITY'].values
y_pred = (y_prob >= 0.5).astype(int)

auc = roc_auc_score(y_true, y_prob)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("AUC-ROC", f"{auc:.4f}")
with col2:
    precision = (y_true[y_pred == 1].sum()) / max(y_pred.sum(), 1)
    st.metric("Precision", f"{precision:.3f}")
with col3:
    recall = (y_true[y_pred == 1].sum()) / max(y_true.sum(), 1)
    st.metric("Recall", f"{recall:.3f}")
with col4:
    f1 = 2 * precision * recall / max(precision + recall, 0.001)
    st.metric("F1 Score", f"{f1:.3f}")

st.markdown("---")

# --- ROC and PR Curves ---
col1, col2 = st.columns(2)

with col1:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'Model (AUC={auc:.3f})',
                             line=dict(color='#29B5E8', width=2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random',
                             line=dict(color='gray', dash='dash')))
    fig.update_layout(title='ROC Curve', xaxis_title='False Positive Rate',
                      yaxis_title='True Positive Rate', height=400)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    prec_vals, rec_vals, _ = precision_recall_curve(y_true, y_prob)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rec_vals, y=prec_vals, mode='lines',
                             line=dict(color='#FF6B6B', width=2)))
    fig.update_layout(title='Precision-Recall Curve', xaxis_title='Recall',
                      yaxis_title='Precision', height=400)
    st.plotly_chart(fig, use_container_width=True)

# --- Confusion Matrix ---
col1, col2 = st.columns(2)

with col1:
    st.markdown("### Confusion Matrix")
    threshold = st.slider("Classification Threshold", 0.1, 0.9, 0.5, 0.05)
    y_pred_thresh = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred_thresh)
    fig = px.imshow(cm, text_auto=True, labels=dict(x="Predicted", y="Actual"),
                    x=['Retained', 'Churned'], y=['Retained', 'Churned'],
                    color_continuous_scale='Blues')
    fig.update_layout(height=350)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### Model Metadata")
    st.markdown("""
    | Property | Value |
    |----------|-------|
    | Algorithm | XGBoost |
    | Features | 30 |
    | Training Samples | 4,000 |
    | Test Samples | 1,000 |
    | Imbalance Strategy | scale_pos_weight |
    | Registry | CHURN_PREDICTOR v1 |
    | Training Date | 2025-07-01 |
    """)

st.markdown("---")

# --- Feature Importance ---
st.markdown("### Global Feature Importance (Mean |SHAP|)")
shap_global = load_global_shap()

fig = px.bar(shap_global.sort_values('MEAN_SHAP', ascending=True).tail(15),
             x='MEAN_SHAP', y='FEATURE_NAME', orientation='h',
             title='Top 15 Features by Mean Absolute SHAP Value',
             color_discrete_sequence=['#29B5E8'])
fig.update_layout(height=500, yaxis_title='')
st.plotly_chart(fig, use_container_width=True)

# --- SHAP Distribution (Beeswarm approximation) ---
st.markdown("### SHAP Value Distribution (Top 10 Features)")
shap_dist = load_shap_distribution()

if not shap_dist.empty:
    shap_dist['FEATURE_VALUE_NUM'] = pd.to_numeric(shap_dist['FEATURE_VALUE'], errors='coerce')
    fig = px.strip(shap_dist, x='SHAP_VALUE', y='FEATURE_NAME',
                   color='FEATURE_VALUE_NUM', color_continuous_scale='RdBu_r',
                   title='SHAP Distribution — Each dot is one member')
    fig.update_layout(height=600, xaxis_title='SHAP Value (+ = toward churn)',
                      yaxis_title='', coloraxis_colorbar_title='Feature<br>Value')
    st.plotly_chart(fig, use_container_width=True)
