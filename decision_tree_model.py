import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("决策树价格预测模型")
print("=" * 80)

# ============================================================================
# 1. 读取数据
# ============================================================================
print("\n1. 读取训练数据...")
train_file = 'data/used_car_train_20200313.csv'
train_df = pd.read_csv(train_file, sep=' ')

print(f"数据形状: {train_df.shape}")
print(f"数据列数: {len(train_df.columns)}")

# 保存SaleID用于输出
sale_ids = train_df['SaleID'].copy()

# ============================================================================
# 2. 数据预处理
# ============================================================================
print("\n2. 数据预处理...")

# 2.1 去掉SaleID特征（但保留用于输出）
X = train_df.drop(['SaleID', 'price'], axis=1)
y = train_df['price'].copy()

print(f"特征数量: {X.shape[1]}")
print(f"样本数量: {X.shape[0]}")

# 2.2 处理特殊值 "-" 在 notRepairedDamage 字段
if 'notRepairedDamage' in X.columns:
    # 将 "-" 替换为 NaN
    X['notRepairedDamage'] = X['notRepairedDamage'].replace('-', np.nan)
    # 转换为数值型
    X['notRepairedDamage'] = pd.to_numeric(X['notRepairedDamage'], errors='coerce')

# 2.3 处理缺失值
print("\n处理缺失值...")
missing_before = X.isnull().sum().sum()
print(f"缺失值总数: {missing_before}")

# 对数值型特征使用中位数填充
numeric_cols = X.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    if X[col].isnull().sum() > 0:
        median_val = X[col].median()
        X[col].fillna(median_val, inplace=True)
        print(f"  {col}: 使用中位数 {median_val:.2f} 填充")

# 对分类特征使用众数填充
categorical_cols = ['bodyType', 'fuelType', 'gearbox']
for col in categorical_cols:
    if col in X.columns and X[col].isnull().sum() > 0:
        mode_val = X[col].mode()[0] if len(X[col].mode()) > 0 else 0
        X[col].fillna(mode_val, inplace=True)
        print(f"  {col}: 使用众数 {mode_val} 填充")

missing_after = X.isnull().sum().sum()
print(f"处理后缺失值总数: {missing_after}")

# 2.4 确保所有特征都是数值型
print("\n确保所有特征都是数值型...")
for col in X.columns:
    if X[col].dtype == 'object':
        # 如果是对象类型，尝试转换为数值
        X[col] = pd.to_numeric(X[col], errors='coerce')
        # 如果还有缺失值，用0填充
        X[col].fillna(0, inplace=True)

# 最终检查
print(f"最终特征数据类型:\n{X.dtypes.value_counts()}")

# ============================================================================
# 3. 训练决策树模型
# ============================================================================
print("\n3. 训练决策树模型...")

# 创建决策树回归器
# 使用一些合理的参数来避免过拟合
dt_model = DecisionTreeRegressor(
    max_depth=20,           # 最大深度
    min_samples_split=100,  # 内部节点再划分所需最小样本数
    min_samples_leaf=50,    # 叶子节点最少样本数
    random_state=42,
    max_features='sqrt'     # 每次分裂考虑的特征数
)

print("开始训练...")
dt_model.fit(X, y)
print("训练完成!")

# ============================================================================
# 4. 模型评估（在训练集上）
# ============================================================================
print("\n4. 模型评估（训练集）...")
y_pred = dt_model.predict(X)

# 计算评估指标
mae = mean_absolute_error(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))
r2 = r2_score(y, y_pred)

print(f"平均绝对误差 (MAE): {mae:.2f}")
print(f"均方根误差 (RMSE): {rmse:.2f}")
print(f"决定系数 (R²): {r2:.4f}")

# 计算一些统计信息
print(f"\n预测价格统计:")
print(f"  最小值: {y_pred.min():.2f}")
print(f"  最大值: {y_pred.max():.2f}")
print(f"  均值: {y_pred.mean():.2f}")
print(f"  中位数: {np.median(y_pred):.2f}")

print(f"\n真实价格统计:")
print(f"  最小值: {y.min():.2f}")
print(f"  最大值: {y.max():.2f}")
print(f"  均值: {y.mean():.2f}")
print(f"  中位数: {np.median(y):.2f}")

# ============================================================================
# 5. 特征重要性
# ============================================================================
print("\n5. 特征重要性 (Top 10):")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': dt_model.feature_importances_
}).sort_values('importance', ascending=False)

print(feature_importance.head(10).to_string(index=False))

# ============================================================================
# 6. 生成预测结果并保存
# ============================================================================
print("\n6. 生成预测结果...")

# 确保预测值非负（价格不能为负）
y_pred = np.maximum(y_pred, 0)

# 创建结果DataFrame
result_df = pd.DataFrame({
    'SaleID': sale_ids,
    'price': y_pred
})

# 保存到CSV文件
output_file = 'train_predictions.csv'
result_df.to_csv(output_file, index=False, sep=',')
print(f"预测结果已保存到: {output_file}")
print(f"结果形状: {result_df.shape}")
print(f"\n前5行结果:")
print(result_df.head())

print("\n" + "=" * 80)
print("完成!")
print("=" * 80)

