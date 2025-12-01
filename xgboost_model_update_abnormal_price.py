import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("XGBoost 价格预测模型（带验证集）")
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

# 2.3 处理缺失值（改进版）
print("\n处理缺失值（改进版）...")
missing_before = X.isnull().sum().sum()
print(f"缺失值总数: {missing_before}")

# 分析缺失值模式
missing_stats = X.isnull().sum()
missing_cols = missing_stats[missing_stats > 0].index.tolist()
if missing_cols:
    print(f"\n缺失值分析:")
    for col in missing_cols:
        missing_pct = (X[col].isnull().sum() / len(X)) * 100
        print(f"  {col}: {X[col].isnull().sum()} ({missing_pct:.2f}%)")

# 策略1: 创建缺失值指示特征（XGBoost可以利用这些信息）
print("\n创建缺失值指示特征...")
for col in missing_cols:
    indicator_name = f'{col}_is_missing'
    X[indicator_name] = X[col].isnull().astype(int)
    print(f"  创建: {indicator_name}")

# 策略2: 对数值型特征使用更智能的填充
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
# 移除刚创建的指示特征
numeric_cols = [col for col in numeric_cols if not col.endswith('_is_missing')]

print("\n填充数值型特征...")
for col in numeric_cols:
    if X[col].isnull().sum() > 0:
        # 对于缺失率高的特征，使用中位数（更稳健）
        # 对于缺失率低的特征，使用均值（更精确）
        missing_pct = (X[col].isnull().sum() / len(X)) * 100
        
        if missing_pct > 10:  # 缺失率>10%，使用中位数
            fill_val = X[col].median()
            fill_method = "中位数"
        else:  # 缺失率<=10%，使用均值
            fill_val = X[col].mean()
            fill_method = "均值"
        
        X[col].fillna(fill_val, inplace=True)
        print(f"  {col}: 使用{fill_method} {fill_val:.2f} 填充 (缺失率: {missing_pct:.2f}%)")

# 策略3: 对分类特征使用特殊值填充（而不是众数，保留缺失信息）
categorical_cols = ['bodyType', 'fuelType', 'gearbox', 'notRepairedDamage']
print("\n填充分类特征...")
for col in categorical_cols:
    if col in X.columns and X[col].isnull().sum() > 0:
        # 对于分类特征，使用-1作为缺失值标记（而不是众数）
        # 这样模型可以学习到"缺失"这个信息
        X[col].fillna(-1, inplace=True)
        missing_count = X[col].isnull().sum()  # 应该为0
        print(f"  {col}: 使用特殊值 -1 填充 (保留缺失信息)")

# 策略4: 对于有相关性的特征，使用相关特征的值填充
# 例如：如果power缺失，可以用brand和model的平均power填充
if 'power' in X.columns and X['power'].isnull().sum() > 0:
    power_missing = X['power'].isnull()
    if power_missing.sum() > 0 and 'brand' in X.columns and 'model' in X.columns:
        # 使用brand和model组合的平均power填充
        brand_model_power = X.groupby(['brand', 'model'])['power'].transform('mean')
        X.loc[power_missing, 'power'] = brand_model_power[power_missing]
        # 如果还有缺失，使用brand的平均power
        still_missing = X['power'].isnull()
        if still_missing.sum() > 0:
            brand_power = X.groupby('brand')['power'].transform('mean')
            X.loc[still_missing, 'power'] = brand_power[still_missing]
        # 如果还有缺失，使用全局中位数
        if X['power'].isnull().sum() > 0:
            X['power'].fillna(X['power'].median(), inplace=True)
        print(f"  power: 使用brand-model组合填充，剩余使用中位数")

missing_after = X.isnull().sum().sum()
print(f"\n处理后缺失值总数: {missing_after}")
if missing_after > 0:
    print("警告: 仍有缺失值，将使用XGBoost内置缺失值处理")

# 2.4 处理异常值
print("\n处理异常值...")
# 处理power的负值
if 'power' in X.columns:
    negative_power = (X['power'] < 0).sum()
    if negative_power > 0:
        print(f"  power负值数量: {negative_power}, 使用0替换")
        X['power'] = X['power'].clip(lower=0)

# 处理kilometer的异常值（使用分位数截断）
if 'kilometer' in X.columns:
    q1 = X['kilometer'].quantile(0.01)
    q99 = X['kilometer'].quantile(0.99)
    outliers = ((X['kilometer'] < q1) | (X['kilometer'] > q99)).sum()
    if outliers > 0:
        print(f"  kilometer异常值数量: {outliers}, 使用分位数截断")
        X['kilometer'] = X['kilometer'].clip(lower=q1, upper=q99)

# 2.5 特征工程
print("\n特征工程...")
# 创建车龄特征（从注册日期到2016年3月，假设数据是2016年的）
if 'regDate' in X.columns:
    # 将regDate转换为日期格式
    X['regDate_parsed'] = pd.to_datetime(X['regDate'].astype(str), format='%Y%m%d', errors='coerce')
    # 假设当前日期是2016年3月（根据creatDate推断）
    reference_date = pd.Timestamp('2016-03-01')
    X['car_age_days'] = (reference_date - X['regDate_parsed']).dt.days
    X['car_age_years'] = X['car_age_days'] / 365.25
    # 删除临时列
    X.drop('regDate_parsed', axis=1, inplace=True)
    print(f"  创建车龄特征: car_age_years")

# 创建广告创建时间特征
if 'creatDate' in X.columns:
    X['creatDate_parsed'] = pd.to_datetime(X['creatDate'].astype(str), format='%Y%m%d', errors='coerce')
    X['creat_year'] = X['creatDate_parsed'].dt.year
    X['creat_month'] = X['creatDate_parsed'].dt.month
    X.drop('creatDate_parsed', axis=1, inplace=True)
    print(f"  创建时间特征: creat_year, creat_month")

# 创建功率密度特征（功率/里程）
if 'power' in X.columns and 'kilometer' in X.columns:
    X['power_per_km'] = X['power'] / (X['kilometer'] + 1)  # 避免除零
    print(f"  创建功率密度特征: power_per_km")

# 创建高相关性特征的组合（基于EDA报告）
if 'v_12' in X.columns and 'v_8' in X.columns and 'v_0' in X.columns:
    X['v_high_corr'] = X['v_12'] * 0.4 + X['v_8'] * 0.35 + X['v_0'] * 0.25
    print(f"  创建高相关性特征组合: v_high_corr")

# 创建里程-车龄交互特征
if 'kilometer' in X.columns and 'car_age_years' in X.columns:
    X['km_per_year'] = X['kilometer'] / (X['car_age_years'] + 0.1)  # 避免除零
    print(f"  创建里程-车龄交互特征: km_per_year")

# 创建功率-车龄交互特征
if 'power' in X.columns and 'car_age_years' in X.columns:
    X['power_age_ratio'] = X['power'] / (X['car_age_years'] + 0.1)
    print(f"  创建功率-车龄交互特征: power_age_ratio")

# 创建品牌-车型交互特征（简单相乘）
if 'brand' in X.columns and 'model' in X.columns:
    X['brand_model'] = X['brand'] * X['model']
    print(f"  创建品牌-车型交互特征: brand_model")

# 2.6 确保所有特征都是数值型
print("\n确保所有特征都是数值型...")
for col in X.columns:
    if X[col].dtype == 'object':
        # 如果是对象类型，尝试转换为数值
        X[col] = pd.to_numeric(X[col], errors='coerce')
        # 如果还有缺失值，用0填充
        X[col].fillna(0, inplace=True)

# 最终检查
print(f"最终特征数量: {X.shape[1]}")
print(f"最终特征数据类型:\n{X.dtypes.value_counts()}")

# ============================================================================
# 3. 目标变量变换（根据EDA建议使用log1p处理右偏分布）
# ============================================================================
print("\n3. 目标变量变换...")
print(f"原始价格统计:")
print(f"  均值: {y.mean():.2f}, 中位数: {y.median():.2f}, 偏度: {y.skew():.4f}")

# 使用log1p变换处理右偏分布
y_log = np.log1p(y)
print(f"对数变换后统计:")
print(f"  均值: {y_log.mean():.2f}, 中位数: {y_log.median():.2f}, 偏度: {y_log.skew():.4f}")

# ============================================================================
# 4. 划分训练集和验证集
# ============================================================================
print("\n4. 划分训练集和验证集...")
# 使用固定数量：13万训练集，2万验证集
train_size = 127500
val_size = 22500

# 使用随机划分，但确保训练集和验证集的数量
X_train, X_val, y_train_log, y_val_log = train_test_split(
    X, y_log, 
    train_size=train_size,
    test_size=val_size,
    random_state=42,
    shuffle=True
)

# 保存原始价格用于评估
y_train_orig = np.expm1(y_train_log)
y_val_orig = np.expm1(y_val_log)

print(f"训练集大小: {X_train.shape[0]}")
print(f"验证集大小: {X_val.shape[0]}")
print(f"训练集/验证集比例: {X_train.shape[0]/X_val.shape[0]:.2f}:1")
print(f"总数据量: {X_train.shape[0] + X_val.shape[0]}")

# ============================================================================
# 5. 训练XGBoost模型（带验证集监控）
# ============================================================================
print("\n5. 训练XGBoost模型...")
print("=" * 80)

# XGBoost参数设置
xgb_params = {
    'objective': 'reg:squarederror',  # 回归任务
    'max_depth': 10,                   # 树的最大深度
    'learning_rate': 0.2,             # 学习率
    'n_estimators': 1000,             # 树的数量
    'subsample': 0.8,                 # 每棵树使用的样本比例
    'colsample_bytree': 0.8,          # 每棵树使用的特征比例
    'min_child_weight': 3,             # 叶子节点最小权重
    'gamma': 0,                        # 最小损失减少
    'reg_alpha': 0.1,                 # L1正则化
    'reg_lambda': 1,                  # L2正则化
    'random_state': 42,
    'n_jobs': -1,                     # 使用所有CPU核心
    'verbosity': 1                    # 显示训练过程
}

# 使用XGBoost的DMatrix格式（更适合显示评估指标）
print("开始训练（显示验证集MAE）...")
print("-" * 80)

# 创建DMatrix（使用对数变换后的目标变量）
dtrain = xgb.DMatrix(X_train, label=y_train_log)
dval = xgb.DMatrix(X_val, label=y_val_log)

# 设置优化后的参数（针对降低MAE到520以内）
params = {
    'objective': 'reg:absoluteerror',  # 直接优化MAE
    'max_depth': 6,                    # 适中的深度
    'learning_rate': 0.06,             # 最优学习率（通过调优得到，MAE最小）
    'subsample': 0.9,                  # 增加采样比例
    'colsample_bytree': 0.9,           # 增加特征采样比例
    'colsample_bylevel': 0.9,          # 每层特征采样
    'min_child_weight': 8,              # 增加最小子节点权重，防止过拟合
    'gamma': 0.2,                      # 增加最小损失减少
    'reg_alpha': 0.3,                  # L1正则化
    'reg_lambda': 3,                   # L2正则化
    'random_state': 42,
    'eval_metric': 'mae',              # 使用MAE作为评估指标
    'tree_method': 'hist',             # 使用hist方法，更快
    'max_bin': 512                     # 增加bin数量，提高精度
}

# 训练模型，显示验证集MAE
evals_result = {}
xgb_model = xgb.train(
    params,
    dtrain,
    num_boost_round=2500,              # 增加最大迭代次数
    evals=[(dtrain, 'train'), (dval, 'validation')],
    early_stopping_rounds=150,          # 增加early stopping轮数
    evals_result=evals_result,
    verbose_eval=100                    # 每100轮显示一次
)

print("-" * 80)
print("训练完成!")

# 获取最佳迭代次数
best_iteration = xgb_model.best_iteration if hasattr(xgb_model, 'best_iteration') else 2500
print(f"\n最佳迭代次数: {best_iteration}")

# 显示训练过程中的MAE
if evals_result:
    print("\n训练过程MAE记录（最后10次）:")
    val_maes = evals_result.get('validation', {}).get('mae', [])
    train_maes = evals_result.get('train', {}).get('mae', [])
    if val_maes:
        print("  验证集MAE:")
        for i in range(max(0, len(val_maes)-10), len(val_maes)):
            print(f"    Iteration {i*50}: {val_maes[i]:.2f}")

# ============================================================================
# 6. 模型评估
# ============================================================================
print("\n6. 模型评估...")
print("=" * 80)

# 6.1 训练集评估（需要将预测值转换回原始尺度）
print("\n训练集评估:")
y_train_pred_log = xgb_model.predict(dtrain)
y_train_pred = np.expm1(y_train_pred_log)  # 转换回原始尺度
train_mae = mean_absolute_error(y_train_orig, y_train_pred)
train_rmse = np.sqrt(mean_squared_error(y_train_orig, y_train_pred))
train_r2 = r2_score(y_train_orig, y_train_pred)

print(f"  平均绝对误差 (MAE): {train_mae:.2f}")
print(f"  均方根误差 (RMSE): {train_rmse:.2f}")
print(f"  决定系数 (R²): {train_r2:.4f}")

# 6.2 验证集评估（需要将预测值转换回原始尺度）
print("\n验证集评估:")
y_val_pred_log = xgb_model.predict(dval)
y_val_pred = np.expm1(y_val_pred_log)  # 转换回原始尺度
val_mae = mean_absolute_error(y_val_orig, y_val_pred)
val_rmse = np.sqrt(mean_squared_error(y_val_orig, y_val_pred))
val_r2 = r2_score(y_val_orig, y_val_pred)

print(f"  平均绝对误差 (MAE): {val_mae:.2f}")
print(f"  均方根误差 (RMSE): {val_rmse:.2f}")
print(f"  决定系数 (R²): {val_r2:.4f}")

# 5.3 预测统计
print("\n预测价格统计（验证集）:")
print(f"  最小值: {y_val_pred.min():.2f}")
print(f"  最大值: {y_val_pred.max():.2f}")
print(f"  均值: {y_val_pred.mean():.2f}")
print(f"  中位数: {np.median(y_val_pred):.2f}")

print("\n真实价格统计（验证集）:")
print(f"  最小值: {y_val_orig.min():.2f}")
print(f"  最大值: {y_val_orig.max():.2f}")
print(f"  均值: {y_val_orig.mean():.2f}")
print(f"  中位数: {np.median(y_val_orig):.2f}")

# ============================================================================
# 6.5 识别并更新训练集中价格异常的数据
# ============================================================================
print("\n6.5 识别并更新训练集中价格异常的数据...")
print("=" * 80)

# 对训练集进行预测
print("\n对训练集进行预测...")
y_train_pred_log = xgb_model.predict(dtrain)
y_train_pred = np.expm1(y_train_pred_log)

# 计算每个样本的绝对误差
train_errors = np.abs(y_train_orig - y_train_pred)
train_errors_relative = train_errors / (y_train_orig + 1)  # 相对误差，避免除零

# 定义异常值阈值
# 方法1: 绝对误差超过3倍MAE
mae_threshold = train_mae * 3
# 方法2: 相对误差超过50%
relative_threshold = 0.5
# 方法3: 绝对误差超过某个固定值（如5000）
absolute_threshold = 5000

# 识别异常值（满足任一条件）
is_anomaly = (
    (train_errors > mae_threshold) | 
    (train_errors_relative > relative_threshold) | 
    (train_errors > absolute_threshold)
)

anomaly_count = is_anomaly.sum()
anomaly_pct = (anomaly_count / len(y_train_orig)) * 100

print(f"\n异常值识别结果:")
print(f"  总样本数: {len(y_train_orig)}")
print(f"  异常样本数: {anomaly_count} ({anomaly_pct:.2f}%)")
print(f"  异常值阈值:")
print(f"    - 绝对误差 > {mae_threshold:.2f} (3倍MAE)")
print(f"    - 相对误差 > {relative_threshold*100:.0f}%")
print(f"    - 绝对误差 > {absolute_threshold}")

if anomaly_count > 0:
    # 显示异常值统计
    anomaly_errors = train_errors[is_anomaly]
    print(f"\n异常值误差统计:")
    print(f"  最小误差: {anomaly_errors.min():.2f}")
    print(f"  最大误差: {anomaly_errors.max():.2f}")
    print(f"  平均误差: {anomaly_errors.mean():.2f}")
    print(f"  中位数误差: {np.median(anomaly_errors):.2f}")
    
    # 显示前10个异常值示例
    print(f"\n前10个异常值示例:")
    anomaly_indices = y_train_orig.index[is_anomaly]
    # 确保y_train_pred是numpy数组
    y_train_pred_array = np.array(y_train_pred) if not isinstance(y_train_pred, np.ndarray) else y_train_pred
    train_errors_array = np.array(train_errors) if not isinstance(train_errors, np.ndarray) else train_errors
    train_errors_relative_array = np.array(train_errors_relative) if not isinstance(train_errors_relative, np.ndarray) else train_errors_relative
    
    anomaly_df = pd.DataFrame({
        'SaleID': sale_ids.loc[anomaly_indices].values,
        '真实价格': y_train_orig.loc[anomaly_indices].values,
        '预测价格': y_train_pred_array[is_anomaly],
        '绝对误差': train_errors_array[is_anomaly],
        '相对误差(%)': train_errors_relative_array[is_anomaly] * 100
    }).sort_values('绝对误差', ascending=False)
    
    print(anomaly_df.head(10).to_string(index=False))
    
    # 更新训练集中的异常价格
    print(f"\n更新训练集中的异常价格...")
    
    # 创建训练集的副本用于更新
    train_df_updated = train_df.copy()
    
    # 获取训练集中异常样本的索引（需要映射回原始DataFrame）
    train_indices = X_train.index
    anomaly_train_indices = train_indices[is_anomaly]
    
    # 更新价格
    original_prices = train_df_updated.loc[anomaly_train_indices, 'price'].values
    predicted_prices = y_train_pred_array[is_anomaly]
    
    # 确保价格是合理的（非负，整数）
    predicted_prices = np.maximum(predicted_prices, 0)
    predicted_prices = np.round(predicted_prices).astype(int)
    
    train_df_updated.loc[anomaly_train_indices, 'price'] = predicted_prices
    
    # 保存更新后的训练集
    updated_train_file = 'data/used_car_train_20200313_updated.csv'
    train_df_updated.to_csv(updated_train_file, sep=' ', index=False)
    
    print(f"  已更新 {anomaly_count} 个异常价格")
    print(f"  更新后的训练集已保存到: {updated_train_file}")
    
    # 显示更新统计
    print(f"\n价格更新统计:")
    print(f"  原始价格范围: {original_prices.min():.0f} - {original_prices.max():.0f}")
    print(f"  更新后价格范围: {predicted_prices.min():.0f} - {predicted_prices.max():.0f}")
    print(f"  平均价格变化: {(predicted_prices - original_prices).mean():.2f}")
    print(f"  价格变化标准差: {(predicted_prices - original_prices).std():.2f}")
    
    # 创建更新报告
    update_report = pd.DataFrame({
        'SaleID': sale_ids.loc[anomaly_train_indices].values,
        '原始价格': original_prices,
        '更新后价格': predicted_prices,
        '价格变化': predicted_prices - original_prices,
        '绝对误差': train_errors_array[is_anomaly],
        '相对误差(%)': train_errors_relative_array[is_anomaly] * 100
    })
    
    report_file = 'data/price_update_report.csv'
    update_report.to_csv(report_file, index=False, sep=',')
    print(f"  价格更新报告已保存到: {report_file}")
    
    # 询问是否使用更新后的训练集重新训练
    print(f"\n提示: 可以使用更新后的训练集 '{updated_train_file}' 重新训练模型")
    print(f"      这可能会提高模型性能，因为异常值已被修正")
else:
    print("\n未发现价格异常的数据，训练集无需更新")

# ============================================================================
# 7. 特征重要性
# ============================================================================
print("\n7. 特征重要性 (Top 15):")
print("=" * 80)
# 获取特征重要性
importance_dict = xgb_model.get_score(importance_type='weight')
# XGBoost使用f0, f1, f2...作为特征名
all_features = X.columns.tolist()
feature_importance = pd.DataFrame({
    'feature': all_features,
    'importance': [importance_dict.get(f'f{i}', 0) for i in range(len(all_features))]
}).sort_values('importance', ascending=False)

print(feature_importance.head(15).to_string(index=False))

# ============================================================================
# 8. 读取测试数据并进行预测
# ============================================================================
print("\n8. 读取测试数据并进行预测...")
print("=" * 80)

# 读取测试数据
test_file = 'data/used_car_testB_20200421.csv'
print(f"\n读取测试数据: {test_file}")
test_df = pd.read_csv(test_file, sep=' ')

print(f"测试数据形状: {test_df.shape}")
print(f"测试数据列数: {len(test_df.columns)}")

# 保存测试集的SaleID用于输出
test_sale_ids = test_df['SaleID'].copy()

# 测试数据预处理（与训练数据相同的处理流程）
print("\n测试数据预处理...")
X_test = test_df.drop(['SaleID'], axis=1)  # 去掉SaleID

print(f"测试集特征数量: {X_test.shape[1]}")
print(f"测试集样本数量: {X_test.shape[0]}")

# 处理特殊值 "-" 在 notRepairedDamage 字段
if 'notRepairedDamage' in X_test.columns:
    X_test['notRepairedDamage'] = X_test['notRepairedDamage'].replace('-', np.nan)
    X_test['notRepairedDamage'] = pd.to_numeric(X_test['notRepairedDamage'], errors='coerce')

# 处理异常值（与训练集相同的处理）
if 'power' in X_test.columns:
    X_test['power'] = X_test['power'].clip(lower=0)
if 'kilometer' in X_test.columns:
    # 使用训练集的分位数
    q1 = X['kilometer'].quantile(0.01)
    q99 = X['kilometer'].quantile(0.99)
    X_test['kilometer'] = X_test['kilometer'].clip(lower=q1, upper=q99)

# 特征工程（与训练集相同的特征工程）
if 'regDate' in X_test.columns:
    X_test['regDate_parsed'] = pd.to_datetime(X_test['regDate'].astype(str), format='%Y%m%d', errors='coerce')
    reference_date = pd.Timestamp('2016-03-01')
    X_test['car_age_days'] = (reference_date - X_test['regDate_parsed']).dt.days
    X_test['car_age_years'] = X_test['car_age_days'] / 365.25
    X_test.drop('regDate_parsed', axis=1, inplace=True)

if 'creatDate' in X_test.columns:
    X_test['creatDate_parsed'] = pd.to_datetime(X_test['creatDate'].astype(str), format='%Y%m%d', errors='coerce')
    X_test['creat_year'] = X_test['creatDate_parsed'].dt.year
    X_test['creat_month'] = X_test['creatDate_parsed'].dt.month
    X_test.drop('creatDate_parsed', axis=1, inplace=True)

if 'power' in X_test.columns and 'kilometer' in X_test.columns:
    X_test['power_per_km'] = X_test['power'] / (X_test['kilometer'] + 1)

# 创建高相关性特征的组合
if 'v_12' in X_test.columns and 'v_8' in X_test.columns and 'v_0' in X_test.columns:
    X_test['v_high_corr'] = X_test['v_12'] * 0.4 + X_test['v_8'] * 0.35 + X_test['v_0'] * 0.25

# 创建里程-车龄交互特征
if 'kilometer' in X_test.columns and 'car_age_years' in X_test.columns:
    X_test['km_per_year'] = X_test['kilometer'] / (X_test['car_age_years'] + 0.1)

# 创建功率-车龄交互特征
if 'power' in X_test.columns and 'car_age_years' in X_test.columns:
    X_test['power_age_ratio'] = X_test['power'] / (X_test['car_age_years'] + 0.1)

# 创建品牌-车型交互特征
if 'brand' in X_test.columns and 'model' in X_test.columns:
    X_test['brand_model'] = X_test['brand'] * X_test['model']

# 处理缺失值（使用训练集的统计量，与训练集保持一致）
print("\n处理测试集缺失值...")

# 创建缺失值指示特征（与训练集一致）
for col in missing_cols:
    if col in X_test.columns:
        indicator_name = f'{col}_is_missing'
        X_test[indicator_name] = X_test[col].isnull().astype(int)

# 对数值型特征使用训练集的统计量填充
test_numeric_cols = [col for col in numeric_cols if col in X_test.columns]
for col in test_numeric_cols:
    if X_test[col].isnull().sum() > 0:
        missing_pct = (X[col].isnull().sum() / len(X)) * 100 if col in X.columns else 0
        
        if missing_pct > 10:  # 使用中位数
            fill_val = X[col].median()
            fill_method = "中位数"
        else:  # 使用均值
            fill_val = X[col].mean()
            fill_method = "均值"
        
        X_test[col].fillna(fill_val, inplace=True)
        print(f"  {col}: 使用训练集{fill_method} {fill_val:.2f} 填充")

# 对分类特征使用特殊值-1填充（与训练集一致）
for col in categorical_cols:
    if col in X_test.columns and X_test[col].isnull().sum() > 0:
        X_test[col].fillna(-1, inplace=True)
        print(f"  {col}: 使用特殊值 -1 填充")

# 对于power特征，使用与训练集相同的策略
if 'power' in X_test.columns and X_test['power'].isnull().sum() > 0:
    power_missing = X_test['power'].isnull()
    if power_missing.sum() > 0 and 'brand' in X_test.columns and 'model' in X_test.columns:
        # 使用训练集中brand和model组合的平均power
        brand_model_power_map = X.groupby(['brand', 'model'])['power'].mean().to_dict()
        for idx in X_test[power_missing].index:
            brand = X_test.loc[idx, 'brand']
            model = X_test.loc[idx, 'model']
            if (brand, model) in brand_model_power_map:
                X_test.loc[idx, 'power'] = brand_model_power_map[(brand, model)]
            elif brand in X.groupby('brand')['power'].mean().to_dict():
                X_test.loc[idx, 'power'] = X.groupby('brand')['power'].mean()[brand]
            else:
                X_test.loc[idx, 'power'] = X['power'].median()
        # 如果还有缺失，使用全局中位数
        if X_test['power'].isnull().sum() > 0:
            X_test['power'].fillna(X['power'].median(), inplace=True)
        print(f"  power: 使用训练集brand-model组合填充")

# 确保所有特征都是数值型
for col in X_test.columns:
    if X_test[col].dtype == 'object':
        X_test[col] = pd.to_numeric(X_test[col], errors='coerce')
        X_test[col].fillna(0, inplace=True)

# 确保测试集包含所有训练集的特征（包括缺失值指示特征）
# 如果测试集缺少某些特征，添加它们并填充0
for col in X.columns:
    if col not in X_test.columns:
        X_test[col] = 0
        print(f"  添加缺失特征: {col} (填充0)")

# 确保测试集特征顺序与训练集一致
X_test = X_test[X.columns]

print(f"测试集缺失值总数: {X_test.isnull().sum().sum()}")

# ============================================================================
# 9. 使用全部训练数据重新训练最终模型
# ============================================================================
print("\n9. 使用全部训练数据重新训练最终模型...")
print("=" * 80)

# 使用全部训练数据重新训练（用于测试集预测）
print("\n使用全部数据重新训练最终模型...")
dtrain_full = xgb.DMatrix(X, label=y_log)
xgb_final = xgb.train(
    params,
    dtrain_full,
    num_boost_round=best_iteration,
    verbose_eval=100
)

# ============================================================================
# 10. 对测试集进行预测
# ============================================================================
print("\n10. 对测试集进行预测...")
print("=" * 80)

# 创建测试集DMatrix
dtest = xgb.DMatrix(X_test)

# 进行预测（预测结果是对数尺度）
print("生成预测...")
y_test_pred_log = xgb_final.predict(dtest)

# 转换回原始尺度
y_test_pred = np.expm1(y_test_pred_log)

# 确保预测值非负
y_test_pred = np.maximum(y_test_pred, 0)

print(f"\n预测价格统计:")
print(f"  最小值: {y_test_pred.min():.2f}")
print(f"  最大值: {y_test_pred.max():.2f}")
print(f"  均值: {y_test_pred.mean():.2f}")
print(f"  中位数: {np.median(y_test_pred):.2f}")

# ============================================================================
# 11. 生成预测结果并保存
# ============================================================================
print("\n11. 保存预测结果...")
print("=" * 80)

# 创建结果DataFrame
result_df = pd.DataFrame({
    'SaleID': test_sale_ids,
    'price': y_test_pred
})

# 将价格四舍五入为整数
result_df['price'] = result_df['price'].round().astype(int)

# 保存到CSV文件
output_file = 'xgboost_predictions.csv'
result_df.to_csv(output_file, index=False, sep=',')
print(f"预测结果已保存到: {output_file}")
print(f"结果形状: {result_df.shape}")
print(f"\n前10行结果:")
print(result_df.head(10))
print(f"\n最后5行结果:")
print(result_df.tail(5))

print("\n" + "=" * 80)
print("完成!")
print("=" * 80)
print(f"\n模型总结:")
print(f"  - 训练集MAE: {train_mae:.2f}")
print(f"  - 验证集MAE: {val_mae:.2f}")
print(f"  - 最佳迭代次数: {best_iteration}")
print(f"  - 测试集预测数量: {len(result_df)}")
print("=" * 80)
