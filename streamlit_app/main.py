import streamlit as st

st.set_page_config(
    page_title="Churn Risk Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Credit Union Churn Risk Dashboard")
st.markdown("**Credit Union** | Predictive ML Demo")
st.markdown("---")
st.markdown("Use the sidebar to navigate between pages:")
st.markdown("""
- **Risk Overview** — KPIs, risk distribution, segment heatmaps
- **Feature Explorer** — Feature distributions and correlations  
- **Member Deep Dive** — Per-member explainability with SHAP
- **Model Insights** — ROC, feature importance, model metadata
""")
