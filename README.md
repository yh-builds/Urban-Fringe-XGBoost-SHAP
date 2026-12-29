# Nonlinear & Spatial Drivers of Urban Fringe Expansion: An XGBoost-SHAP Approach

## Overview
This repository upgrades traditional linear binary logistic regression to an interpretable GeoAI framework (**GeoPandas + XGBoost + SHAP**) to analyze the nonlinear driving mechanisms and spatial heterogeneity of construction land expansion (2010–2020) in **Chunhua Subdistrict, Nanjing**—a typical metropolitan urban-rural fringe.

## Dataset & Methodology
- **Samples:** 1,989 valid non-construction land sample points (2010 baseline), of which 126 converted to construction land by 2020 (imbalanced ratio ≈ 6.3%).
- **Features:** 14 multi-source spatial & socioeconomic drivers (DEM, Slope, Population Density, POI Density, GDP, distances to roads, transit, government, water, and ecological patches).
- **Modeling:** `XGBClassifier` with `scale_pos_weight` to handle class imbalance, evaluated via 80/20 stratified train-test split.
- **Interpretability:** `TreeExplainer` (SHAP) for global importance, nonlinear threshold detection, and local spatial heterogeneity mapping via `GeoPandas`.

## Model Performance
- **Test AUC-ROC:** `0.8515`
- **Test Accuracy:** `93.97%`

## Key Findings
1. **Socioeconomic Dominance & Decentralized Spillover:** Population density (`Pop_Den`), POI density (`POI_Den`), and `GDP` are the top three drivers. Notably, `Dist_Gov` exhibits a positive spillover effect at greater distances, indicating decentralized/leapfrog expansion driven by the adjacent Jiangning University Town rather than traditional town-center sprawl.
2. **Nonlinear Topographic Thresholds:** Unlike linear regression, SHAP dependence analysis reveals a three-stage threshold for elevation (`DEM`): positive suitability below **25 m**, sharp attenuation between **25–60 m**, and a rigid ecological barrier above **60 m**.
3. **Spatial Heterogeneity:** Local SHAP mapping shows strong positive population-driven expansion concentrated along the western/northwestern urbanizing corridor, contrasted by negative suppression across the eastern agricultural hinterland.

## Visualizations
![Global Feature Importance](Fig1_SHAP_Summary.png)
![Nonlinear Threshold of DEM](Fig2_SHAP_Dependence_DEM.png)
![Spatial Heterogeneity of SHAP Values](Fig3_Spatial_SHAP_PopDen.png)
