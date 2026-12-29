import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
import xgboost as xgb
import shap

# 设置中文字体，防止图表乱码
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 读取 Shapefile 并自动清洗
# ==========================================
shp_path = r"D:\复试\Export_Output.shp"  # <-- 改成你实际保存的路径
gdf = gpd.read_file(shp_path)

# 按你属性表的精确字段名映射为规范英文
rename_dict = {
    'gdp_chunhu': 'GDP',
    'pop_chunhu': 'Pop_Den',
    '坡度_chu': 'Slope',
    '高程_chu': 'DEM',
    'density_po': 'POI_Den',
    'dist_gover': 'Dist_Gov',
    'dist_trans': 'Dist_Transit',
    'dist_natur': 'Dist_Nature',
    'dist_railr': 'Dist_Rail',
    'dist_road1': 'Dist_Road1',
    'dist_road2': 'Dist_Road2',
    'dist_road3': 'Dist_Road3',
    'dist_road4': 'Dist_Road4',
    'dist_Water': 'Dist_Water'
}
gdf = gdf.rename(columns=rename_dict)

# 剔除 -9999 空值
gdf = gdf.replace(-9999, np.nan).dropna().reset_index(drop=True)

# 剔除 2010 年基期本身已经是建设用地（编码 4）的点，生成因变量 Y
BUILD_CODE = 4
gdf = gdf[gdf['LULC2010'] != BUILD_CODE].copy().reset_index(drop=True)
gdf['Y'] = (gdf['LULC2020'] == BUILD_CODE).astype(int)

print(f"清洗后有效样本量: {len(gdf)}，其中转为建设用地 (Y=1): {gdf['Y'].sum()}")

# ==========================================
# 2. 训练 XGBoost 模型并评估精度
# ==========================================
features = list(rename_dict.values())
X = gdf[features]
y = gdf['Y']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 自动平衡正负样本权重
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric='logloss'
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
print(f"测试集准确率 (Accuracy): {accuracy_score(y_test, y_pred):.4f}")
print(f"测试集 AUC-ROC: {roc_auc_score(y_test, y_prob):.4f}")

# ==========================================
# 3. 计算 SHAP 值并输出 3 张高清图（300 dpi）
# ==========================================
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# 【图1：全局特征重要性蜂群图】
plt.figure(figsize=(8, 6), dpi=300)
shap.summary_plot(shap_values, X, show=False)
plt.title("淳化街道建设空间扩张的 SHAP 特征重要性", fontsize=12)
plt.tight_layout()
plt.savefig("Fig1_SHAP_Summary.png", dpi=300)
plt.close()

# 【图2：非线性阈值依赖图】（以高程 DEM 为例，可自行替换其他因子）
plt.figure(figsize=(7, 5), dpi=300)
shap.dependence_plot("DEM", shap_values, X, interaction_index="Pop_Den", show=False)
plt.axhline(0, color='gray', linestyle='--', linewidth=1)
plt.title("高程 (DEM) 对空间转换的非线性阈值效应", fontsize=12)
plt.tight_layout()
plt.savefig("Fig2_SHAP_Dependence_DEM.png", dpi=300)
plt.close()

# 【图3：SHAP 空间分异图】（以人口密度 Pop_Den 为例，展示局部空间异质性）
gdf['SHAP_Pop_Den'] = shap_values[:, features.index('Pop_Den')]

fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=300)
gdf.plot(
    column='SHAP_Pop_Den',
    cmap='RdBu_r',   # 红色正向促进，蓝色负向抑制
    legend=True,
    markersize=10,
    alpha=0.85,
    ax=ax
)
ax.set_title("人口密度对空间转换贡献度 (SHAP值) 的空间分异", fontsize=12)
ax.set_axis_off()
plt.tight_layout()
plt.savefig("Fig3_Spatial_SHAP_PopDen.png", dpi=300)
plt.close()

print("全部运行完成！3 张高清图已保存在当前代码所在文件夹中。")