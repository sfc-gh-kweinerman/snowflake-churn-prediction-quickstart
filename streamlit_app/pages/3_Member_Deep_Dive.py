import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

def get_session():
    from snowflake.snowpark.context import get_active_session; return get_active_session()
@st.cache_data(ttl=300)
def load_member_list():
    session = get_session()
    return session.sql("""
        SELECT p.MEMBER_ID, m.FIRST_NAME, m.LAST_NAME, p.CHURN_PROBABILITY, p.RISK_TIER
        FROM PIGEON_CALCUTTA.CHURN_DEMO.CHURN_PREDICTIONS p
        JOIN PIGEON_CALCUTTA.CHURN_DEMO.MEMBERS m ON p.MEMBER_ID = m.MEMBER_ID
        ORDER BY p.CHURN_PROBABILITY DESC
    """).to_pandas()
@st.cache_data(ttl=300)
def load_member_detail(member_id):
    session = get_session()
    member = session.sql(f"""
        SELECT m.*, p.CHURN_PROBABILITY, p.RISK_TIER
        FROM PIGEON_CALCUTTA.CHURN_DEMO.MEMBERS m
        JOIN PIGEON_CALCUTTA.CHURN_DEMO.CHURN_PREDICTIONS p ON m.MEMBER_ID = p.MEMBER_ID
        WHERE m.MEMBER_ID = '{member_id}'
    """).to_pandas().iloc[0]
    return member
@st.cache_data(ttl=300)
def load_member_shap(member_id):
    session = get_session()
    return session.sql(f"""
        SELECT FEATURE_NAME, SHAP_VALUE, FEATURE_VALUE
        FROM PIGEON_CALCUTTA.CHURN_DEMO.SHAP_EXPLANATIONS
        WHERE MEMBER_ID = '{member_id}'
        ORDER BY ABS(SHAP_VALUE) DESC
        LIMIT 15
    """).to_pandas()
@st.cache_data(ttl=300)
def load_member_transactions(member_id):
    session = get_session()
    return session.sql(f"""
        SELECT TXN_DATE, TXN_TYPE, AMOUNT, RUNNING_BALANCE
        FROM PIGEON_CALCUTTA.CHURN_DEMO.TRANSACTIONS
        WHERE MEMBER_ID = '{member_id}'
        ORDER BY TXN_DATE
    """).to_pandas()
@st.cache_data(ttl=300)
def load_member_logins(member_id):
    session = get_session()
    return session.sql(f"""
        SELECT DATE_TRUNC('week', LOGIN_DATE) as WEEK, COUNT(*) as LOGIN_COUNT
        FROM PIGEON_CALCUTTA.CHURN_DEMO.DIGITAL_ACTIVITY
        WHERE MEMBER_ID = '{member_id}'
        GROUP BY 1 ORDER BY 1
    """).to_pandas()
st.title("Member Deep Dive")
st.markdown("Select a member to see their churn risk explanation")

# --- Member selector ---
member_list = load_member_list()
member_list['DISPLAY'] = member_list.apply(
    lambda r: f"{r['MEMBER_ID']} - {r['FIRST_NAME']} {r['LAST_NAME']} ({r['RISK_TIER']} Risk: {r['CHURN_PROBABILITY']:.0%})", axis=1)

selected_display = st.selectbox("Select Member", member_list['DISPLAY'].tolist())
selected_member_id = selected_display.split(' - ')[0]

# --- Member Profile ---
member = load_member_detail(selected_member_id)

col1, col2, col3 = st.columns([1, 1, 1])
with col1:
    st.markdown("### Member Profile")
    st.write(f"**Name:** {member['FIRST_NAME']} {member['LAST_NAME']}")
    st.write(f"**Branch:** {member['BRANCH']}")
    st.write(f"**Age:** {member['AGE']} ({member['AGE_GROUP']})")
    st.write(f"**Tenure:** {member.get('JOIN_DATE', 'N/A')}")
    st.write(f"**Account Type:** {member['ACCOUNT_TYPE']}")
    st.write(f"**Income:** {member['INCOME_BRACKET']}")

with col2:
    st.markdown("### Risk Assessment")
    prob = member['CHURN_PROBABILITY']
    color = '#FF6B6B' if prob > 0.6 else '#FFA726' if prob > 0.3 else '#66BB6A'
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        title={'text': "Churn Probability"},
        number={'suffix': '%'},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': color},
            'steps': [
                {'range': [0, 30], 'color': '#E8F5E9'},
                {'range': [30, 60], 'color': '#FFF3E0'},
                {'range': [60, 100], 'color': '#FFEBEE'}
            ],
            'threshold': {'line': {'color': "red", 'width': 2}, 'thickness': 0.75, 'value': prob * 100}
        }
    ))
    fig.update_layout(height=250, margin=dict(t=50, b=0))
    st.plotly_chart(fig, use_container_width=True)

with col3:
    st.markdown("### Key Attributes")
    st.write(f"**Direct Deposit:** {'Yes' if member['HAS_DIRECT_DEPOSIT'] else 'No'}")
    st.write(f"**Has Loan:** {'Yes' if member['HAS_LOAN'] else 'No'}")
    st.write(f"**Credit Score:** {member['CREDIT_SCORE_BAND']}")
    st.write(f"**Distance:** {member['DISTANCE_TO_BRANCH']}")
    st.write(f"**Risk Tier:** {member['RISK_TIER']}")

st.markdown("---")

# --- SHAP Waterfall ---
st.markdown("### Why Is This Member Flagged? (SHAP Explanation)")
shap_data = load_member_shap(selected_member_id)

if not shap_data.empty:
    shap_data = shap_data.sort_values('SHAP_VALUE')
    colors = ['#FF6B6B' if v > 0 else '#29B5E8' for v in shap_data['SHAP_VALUE']]

    fig = go.Figure(go.Bar(
        x=shap_data['SHAP_VALUE'],
        y=shap_data['FEATURE_NAME'],
        orientation='h',
        marker_color=colors,
        text=shap_data['FEATURE_VALUE'].apply(lambda x: f"val={x}"),
        textposition='outside'
    ))
    fig.update_layout(
        title=f"SHAP Waterfall — What's driving this prediction?",
        xaxis_title="Impact on Churn Prediction (+ = toward churn, - = toward retain)",
        yaxis_title="",
        height=500
    )
    fig.add_vline(x=0, line_dash="solid", line_color="gray")
    st.plotly_chart(fig, use_container_width=True)

    st.info("**Red bars** push the member TOWARD churn. **Blue bars** push AWAY from churn. The feature values show the actual data for this member.")
else:
    st.warning("No SHAP data available for this member.")

st.markdown("---")

# --- Transaction History ---
col1, col2 = st.columns(2)

with col1:
    st.markdown("### Transaction History")
    txns = load_member_transactions(selected_member_id)
    if not txns.empty:
        txns['TXN_DATE'] = pd.to_datetime(txns['TXN_DATE'])
        # Balance over time
        fig = px.line(txns, x='TXN_DATE', y='RUNNING_BALANCE',
                      title='Account Balance Over Time',
                      color_discrete_sequence=['#29B5E8'])
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

        # Monthly deposits vs withdrawals
        txns['MONTH'] = txns['TXN_DATE'].dt.to_period('M').astype(str)
        monthly = txns.groupby(['MONTH', 'TXN_TYPE'])['AMOUNT'].sum().reset_index()
        fig = px.bar(monthly, x='MONTH', y='AMOUNT', color='TXN_TYPE',
                     title='Monthly Transaction Volume by Type', barmode='group')
        fig.update_layout(height=300, xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### Digital Engagement")
    logins = load_member_logins(selected_member_id)
    if not logins.empty:
        fig = px.bar(logins, x='WEEK', y='LOGIN_COUNT',
                     title='Weekly Login Frequency',
                     color_discrete_sequence=['#29B5E8'])
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.write("No login activity found.")
