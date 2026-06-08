"""Economic Inequality Trajectory Analysis Dashboard"""
import streamlit as st
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / 'src'))
from main import InequalityTrajectoryAnalyzer

st.set_page_config(page_title="Economic Inequality Analysis", layout="wide")
st.title("💰 Economic Inequality Trajectory Analysis")
st.markdown("**Mixture of Experts for Regime-Dependent Inequality Dynamics**")

if st.button("🚀 Run Analysis"):
    analyzer = InequalityTrajectoryAnalyzer()
    df = analyzer.generate_synthetic_data(n_countries=80 if not Path('FAST_TEST').exists() else 20)
    metrics = analyzer.train(df)
    analyzer.export_artifacts('thesis_outputs')
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("MAE (Gini)", f"{metrics['mae']:.4f}")
    col2.metric("R² Score", f"{metrics['r2_score']:.4f}")
    col3.metric("Increasing Inequality", f"{metrics['countries_increasing_inequality']}")
    col4.metric("Global Mean Gini", f"{metrics['mean_gini_global']:.3f}")

st.divider()
artifacts_dir = Path('thesis_outputs')
if (artifacts_dir / 'evaluation_metrics.json').exists():
    with open(artifacts_dir / 'evaluation_metrics.json') as f:
        st.json(json.load(f))
