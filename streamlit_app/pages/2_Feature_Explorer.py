import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def get_session():
    from snowflake.snowpark.context import get_active_session; return get_active_session()
@st.cache_data(ttl=300)
def load_features():
    session = get_session()
    return session.table("PIGEON_CALCUTTA.CHURN_DEMO.CHURN_FEATURES").to_pandas()
st.title("Feature Explorer")
st.markdown("Explore how behavioral features differ between churned and retained members")

df = load_features()

# Convert booleans for plotting
bool_cols = ['HAS_DIRECT_DEPOSIT', 'DIRECT_DEPOSIT_STOPPED', 'HAS_ACTIVE_LOAN',
             'LOAN_PAYOFF_APPROACHING', 'HAS_AUTO_PAYMENTS', 'CHURNED']
for col in bool_cols:
    if col in df.columns:
        df[col] = df[col].astype(int)

numeric_features = [c for c in df.columns if c not in ['MEMBER_ID', 'CHURNED', 'AGE_GROUP', 'INCOME_BRACKET', 'DISTANCE_TO_BRANCH'] and df[c].dtype in ['float64', 'int64', 'float32', 'int32']]

# --- Feature selector ---
st.sidebar.markdown("### Feature Selection")
preferred_defaults = ['BALANCE_VELOCITY_90D', 'DAYS_SINCE_LAST_LOGIN', 'DEPOSIT_FREQ_CHANGE_PCT', 'TRANSFER_OUT_RATIO']
safe_defaults = [f for f in preferred_defaults if f in numeric_features]
if not safe_defaults:
    safe_defaults = numeric_features[:4]
selected_features = st.sidebar.multiselect(
    "Choose features to compare",
    options=numeric_features,
    default=safe_defaults
)

# --- Violin plots ---
st.markdown("### Feature Distributions: Churned vs Retained")
if selected_features:
    n_cols = min(2, len(selected_features))
    n_rows = (len(selected_features) + 1) // 2
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=selected_features)

    for i, feat in enumerate(selected_features):
        row, col = (i // 2) + 1, (i % 2) + 1
        for churned_val, color, name in [(0, '#29B5E8', 'Retained'), (1, '#FF6B6B', 'Churned')]:
            data = df[df['CHURNED'] == churned_val][feat].dropna()
            # Clip extreme outliers for better visualization
            q1, q99 = data.quantile(0.01), data.quantile(0.99)
            data = data.clip(q1, q99)
            fig.add_trace(go.Violin(y=data, name=name, marker_color=color,
                                    showlegend=(i == 0), side='positive' if churned_val == 0 else 'negative'),
                         row=row, col=col)

    fig.update_layout(height=300 * n_rows, violinmode='overlay')
    st.plotly_chart(fig, use_container_width=True)

# --- Correlation Matrix ---
st.markdown("### Feature Correlation Matrix")
preferred_corr = ['DEPOSIT_FREQ_CHANGE_PCT', 'BALANCE_VELOCITY_90D', 'DAYS_SINCE_LAST_LOGIN',
             'NET_CASH_FLOW_3M', 'DAYS_SINCE_LAST_DEPOSIT', 'TRANSFER_OUT_RATIO',
             'PRODUCT_COUNT', 'COMPLAINT_COUNT_6M', 'TENURE_MONTHS']
safe_corr = [f for f in preferred_corr if f in numeric_features]
if not safe_corr:
    safe_corr = numeric_features[:6]
corr_features = st.multiselect(
    "Select features for correlation",
    options=numeric_features,
    default=safe_corr
)

if corr_features:
    corr_matrix = df[corr_features].corr()
    fig = px.imshow(corr_matrix, text_auto='.2f', aspect='auto',
                    color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

# --- Scatter matrix ---
st.markdown("### Feature Scatter Plot")
col1, col2 = st.columns(2)
with col1:
    x_feat = st.selectbox("X-axis", options=numeric_features, index=numeric_features.index('BALANCE_VELOCITY_90D') if 'BALANCE_VELOCITY_90D' in numeric_features else 0)
with col2:
    y_feat = st.selectbox("Y-axis", options=numeric_features, index=numeric_features.index('DAYS_SINCE_LAST_LOGIN') if 'DAYS_SINCE_LAST_LOGIN' in numeric_features else 1)

sample_df = df.sample(min(500, len(df)))
fig = px.scatter(sample_df, x=x_feat, y=y_feat, color='CHURNED',
                 color_discrete_map={0: '#29B5E8', 1: '#FF6B6B'},
                 opacity=0.5, title=f'{x_feat} vs {y_feat}',
                 render_mode='svg')
st.plotly_chart(fig, use_container_width=True)
