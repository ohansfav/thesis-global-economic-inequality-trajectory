# Economic Inequality Trajectory Analysis

## Novel Thesis Contribution

**Mixture of Experts for Regime-Dependent Inequality Dynamics**

This thesis develops a novel framework for understanding and predicting economic inequality trajectories using a mixture of experts approach:

1. **Regime-Specific Experts** - Different inequality drivers dominate at different development levels; our gating network learns when to weight education-focused vs trade-focused vs redistribution experts

2. **Temporal Persistence Modeling** - Treats inequality as persistent state with both autoregressive and structural components, explaining why inequalities don't instantly adjust

3. **Multi-Dimensional Inequality Analysis** - Combines Gini coefficients with wealth quintile analysis to capture distributional dynamics beyond single-index measures

4. **Causal Driver Identification** - Separates correlation from causation in inequality determinants (education quality vs spending, trade exposure vs financial integration)

## Key Research Questions

- What drives inequality reduction in successful countries? (Singapore vs Nordic model)
- Why do similar policies have different effects in different contexts?
- Can machine learning identify country-specific inequality reduction strategies?

## Methodology

- **Data**: 80 countries × 60 years (1960-2020) with 10+ inequality indicators
- **Model**: Mixture of 3 expert regressors with learned gating network
- **Features**: Development level, trade openness, education investment, government spending, demographic factors
- **Evaluation**: Cross-country validation, regime-specific accuracy assessment

## Expected Outcomes

- Identify which countries are on inequality-reducing vs inequality-increasing trajectories
- Quantify policy elasticities for different development stages
- Generate country-specific inequality reduction strategies
- Contribute to SDG 10 (Reduced Inequalities) monitoring framework

## References

- Piketty (2014): Capital in the Twenty-First Century
- Stiglitz (2012): The Price of Inequality
- Acemoglu & Robinson (2012): Why Nations Fail
