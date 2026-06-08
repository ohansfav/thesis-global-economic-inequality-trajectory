# Economic Inequality Trajectory Analysis

**Machine learning analysis of inequality dynamics across 80 countries (1960-2020)**

## Quick Start

```bash
python src/main.py
streamlit run streamlit_app.py
```

## Features

- **Mixture of Experts**: Regime-dependent inequality prediction
- **Temporal Analysis**: Tracks inequality persistence and trend changes
- **Multi-Country Dataset**: 80 countries, 60 years of data
- **Policy Analysis**: Identifies country-specific inequality drivers
- **Visualization**: Dashboard for exploring inequality trajectories

## Project Structure

```
├── src/
│   └── main.py                 # Inequality analysis system
├── streamlit_app.py            # Interactive dashboard
├── thesis_outputs/
│   ├── evaluation_metrics.json  # Model performance
│   └── insights.json           # Key findings
├── README.md
├── THESIS_IDEA.md
└── requirements.txt
```

## Methodology

1. **Dataset**: 80 countries, 1960-2020, with economic + social indicators
2. **Feature Engineering**: Development stage indicators, policy variables, demographic factors
3. **Model**: Mixture of Experts with gating network for regime selection
4. **Evaluation**: Cross-country validation, trend analysis

## Key Metrics

- **MAE**: Gini coefficient prediction error
- **R² Score**: Model explainability
- **Inequality Trajectories**: Countries with decreasing vs increasing inequality
- **Policy Impacts**: Estimated elasticities for inequality drivers

## Novel Contributions

✓ Regime-dependent inequality modeling  
✓ Temporal persistence in inequality measurement  
✓ Policy elasticity estimation across development levels  
✓ Country-specific inequality reduction strategies

## References

- Kuznets (1955): Economic Growth and Income Inequality  
- Sen (1999): Development as Freedom  
- World Bank: Inequality Measurement Framework