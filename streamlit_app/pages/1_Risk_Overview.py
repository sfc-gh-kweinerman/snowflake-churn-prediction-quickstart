import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def get_session():
    from snowflake.snowpark.context import get_active_session; return get_active_session()
@st.cache_data(ttl=300)
def load_predictions():
    session = get_session()
    return session.sql("""
        SELECT p.*, m.AGE_GROUP, m.BRANCH, m.INCOME_BRACKET, m.FIRST_NAME, m.LAST_NAME
        FROM PIGEON_CALCUTTA.CHURN_DEMO.CHURN_PREDICTIONS p
        JOIN PIGEON_CALCUTTA.CHURN_DEMO.MEMBERS m ON p.MEMBER_ID = m.MEMBER_ID
    """).to_pandas()
@st.cache_data(ttl=300)
def load_global_shap():
    session = get_session()
    return session.sql("""
        SELECT FEATURE_NAME, AVG(ABS(SHAP_VALUE)) as MEAN_SHAP
        FROM PIGEON_CALCUTTA.CHURN_DEMO.SHAP_EXPLANATIONS
        GROUP BY FEATURE_NAME
        ORDER BY MEAN_SHAP DESC
        LIMIT 15
    """).to_pandas()
st.title("Risk Overview")
st.markdown("Real-time churn risk across all credit union members")

df = load_predictions()

# --- KPI Row ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Members", f"{len(df):,}")
with col2:
    high_risk = len(df[df['RISK_TIER'] == 'High'])
    st.metric("High Risk", f"{high_risk:,}", delta=f"{high_risk/len(df)*100:.1f}%", delta_color="inverse")
with col3:
    med_risk = len(df[df['RISK_TIER'] == 'Medium'])
    st.metric("Medium Risk", f"{med_risk:,}")
with col4:
    avg_prob = df['CHURN_PROBABILITY'].mean()
    st.metric("Avg Churn Probability", f"{avg_prob:.1%}")

st.markdown("---")

# --- Charts Row 1 ---
col1, col2 = st.columns(2)

with col1:
    # Risk tier distribution
    tier_counts = df['RISK_TIER'].value_counts().reset_index()
    tier_counts.columns = ['Risk Tier', 'Count']
    color_map = {'High': '#FF6B6B', 'Medium': '#FFA726', 'Low': '#66BB6A'}
    fig = px.pie(tier_counts, values='Count', names='Risk Tier',
                 color='Risk Tier', color_discrete_map=color_map,
                 title='Risk Tier Distribution', hole=0.4)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    # Probability histogram
    fig = px.histogram(df, x='CHURN_PROBABILITY', nbins=50,
                       title='Churn Probability Distribution',
                       color_discrete_sequence=['#29B5E8'])
    fig.add_vline(x=0.6, line_dash="dash", line_color="red", annotation_text="High Risk Threshold")
    fig.add_vline(x=0.3, line_dash="dash", line_color="orange", annotation_text="Medium Threshold")
    st.plotly_chart(fig, use_container_width=True)

# --- Charts Row 2 ---
col1, col2 = st.columns(2)

with col1:
    # Heatmap: branch x age group
    heatmap_data = df.groupby(['BRANCH', 'AGE_GROUP'])['CHURN_PROBABILITY'].mean().reset_index()
    heatmap_pivot = heatmap_data.pivot(index='BRANCH', columns='AGE_GROUP', values='CHURN_PROBABILITY')
    fig = px.imshow(heatmap_pivot, text_auto='.0%', aspect='auto',
                    title='Avg Churn Risk: Branch x Age Group',
                    color_continuous_scale='RdYlGn_r')
    st.plotly_chart(fig, use_container_width=True)

with col2:
    # Top features by global SHAP
    shap_df = load_global_shap()
    fig = px.bar(shap_df, x='MEAN_SHAP', y='FEATURE_NAME', orientation='h',
                 title='Top Churn Drivers (Global Feature Importance)',
                 color_discrete_sequence=['#29B5E8'])
    fig.update_layout(yaxis={'categoryorder': 'total ascending'}, yaxis_title='')
    st.plotly_chart(fig, use_container_width=True)

# --- Top At-Risk Members Table ---
st.markdown("### Top 20 Highest-Risk Members")
top_risk = df.nlargest(20, 'CHURN_PROBABILITY')[
    ['MEMBER_ID', 'FIRST_NAME', 'LAST_NAME', 'BRANCH', 'AGE_GROUP', 'CHURN_PROBABILITY', 'RISK_TIER']
].reset_index(drop=True)
top_risk['CHURN_PROBABILITY'] = top_risk['CHURN_PROBABILITY'].apply(lambda x: f"{x:.1%}")
st.dataframe(top_risk, use_container_width=True, hide_index=True)
