import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import optuna
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)  # 减少Optuna输出

# ============================================================================
# 全局变量：MAE跟踪和结果保存
# ============================================================================
mae_tracking = {}  # 存储每个阶段的MAE
test_predictions = {}  # 存储每个阶段的测试集预测

# ============================================================================
# 辅助函数：保存预测结果和跟踪MAE
# ============================================================================
def save_predictions(stage_name, test_sale_ids, predictions, val_mae=None, train_mae=None):
    """保存预测结果到CSV并记录MAE"""
    # 确保预测值非负且为整数
    predictions = np.maximum(predictions, 0)
    predictions = predictions.round().astype(int)
    
    # 创建结果DataFrame
    result_df = pd.DataFrame({
        'SaleID': test_sale_ids,
        'price': predictions
    })
    
    # 生成文件名
    filename = f'predictions_{stage_name}.csv'
    result_df.to_csv(filename, index=False, sep=',')
    
    # 保存预测结果
    test_predictions[stage_name] = predictions.copy()
    
    # 记录MAE
    if val_mae is not None:
        mae_tracking[stage_name] = {
            'val_mae': val_mae,
            'train_mae': train_mae,
            'filename': filename
        }
        print(f"  ✓ 验证集MAE: {val_mae:.2f}")
        if train_mae is not None:
            print(f"  ✓ 训练集MAE: {train_mae:.2f}")
    
    print(f"  ✓ 预测结果已保存到: {filename}")
    return filename

def print_mae_summary():
    """打印所有阶段的MAE总结"""
    print("\n" + "=" * 80)
    print("MAE跟踪总结")
    print("=" * 80)
    print(f"{'阶段':<30} {'验证集MAE':<15} {'训练集MAE':<15} {'文件':<30}")
    print("-" * 80)
    for stage, metrics in mae_tracking.items():
        val_mae = metrics.get('val_mae', 'N/A')
        train_mae = metrics.get('train_mae', 'N/A')
        filename = metrics.get('filename', 'N/A')
        if isinstance(val_mae, float):
            val_str = f"{val_mae:.2f}"
        else:
            val_str = str(val_mae)
        if isinstance(train_mae, float):
            train_str = f"{train_mae:.2f}"
        else:
            train_str = str(train_mae)
        print(f"{stage:<30} {val_str:<15} {train_str:<15} {filename:<30}")
    print("=" * 80)

# ============================================================================
# 模型参数配置
# ============================================================================
# 训练参数
MAX_BOOST_ROUNDS = 10000        # 最大训练轮数（适用于所有模型）
EARLY_STOPPING_ROUNDS = 250     # 早停轮数
TRAIN_SIZE = 135000             # 训练集大小
VAL_SIZE = 15000                # 验证集大小
RANDOM_STATE = 42               # 随机种子

# 模型权重配置
VERBOSE_EVAL = 100              # 每N轮显示训练进度

print("=" * 80)
print("XGBoost 价格预测模型（带验证集）")
print("=" * 80)
print(f"\n配置参数:")
print(f"  - 最大训练轮数: {MAX_BOOST_ROUNDS}")
print(f"  - 早停轮数: {EARLY_STOPPING_ROUNDS}")
print(f"  - 训练集大小: {TRAIN_SIZE}")
print(f"  - 验证集大小: {VAL_SIZE}")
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

# 2.1 移除无用特征
print("\n移除无用特征...")
uninformative_features = ['name', 'offerType', 'seller']
features_to_drop = ['SaleID', 'price'] + uninformative_features

for feat in uninformative_features:
    if feat in train_df.columns:
        print(f"  - 移除 '{feat}': ", end="")
        if feat == 'name':
            print("非数值特征，不用于预测")
        elif feat == 'offerType':
            unique_vals = train_df[feat].nunique()
            print(f"常量特征 (唯一值数: {unique_vals})")
        elif feat == 'seller':
            value_counts = train_df[feat].value_counts()
            print(f"近常量特征 (分布: {value_counts.to_dict()})")

X = train_df.drop([col for col in features_to_drop if col in train_df.columns], axis=1)
y = train_df['price'].copy()

print(f"\n特征数量: {X.shape[1]}")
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
# 处理power的负值（使用平均值替换，而不是0）
if 'power' in X.columns:
    negative_power = (X['power'] < 0).sum()
    if negative_power > 0:
        # 计算非负值的平均值
        mean_power = X[X['power'] >= 0]['power'].mean()
        print(f"  power负值数量: {negative_power}, 使用平均值 {mean_power:.2f} 替换")
        X.loc[X['power'] < 0, 'power'] = mean_power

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

# 2.5.1 时间相关特征（增强版）
print("\n2.5.1 时间相关特征...")
if 'regDate' in X.columns and 'creatDate' in X.columns:
    # 将日期转换为日期格式
    X['regDate_parsed'] = pd.to_datetime(X['regDate'].astype(str), format='%Y%m%d', errors='coerce')
    X['creatDate_parsed'] = pd.to_datetime(X['creatDate'].astype(str), format='%Y%m%d', errors='coerce')
    
    # 假设当前日期是2016年3月（根据creatDate推断）
    reference_date = pd.Timestamp('2016-03-01')
    
    # 车龄特征
    X['car_age_days'] = (reference_date - X['regDate_parsed']).dt.days
    X['car_age_years'] = X['car_age_days'] / 365.25
    X['days_since_reg'] = (X['creatDate_parsed'] - X['regDate_parsed']).dt.days  # 注册到上架的天数
    
    # 创建时间特征
    X['creat_year'] = X['creatDate_parsed'].dt.year
    X['creat_month'] = X['creatDate_parsed'].dt.month
    X['creat_day'] = X['creatDate_parsed'].dt.day
    X['creat_weekday'] = X['creatDate_parsed'].dt.dayofweek  # 0=Monday, 6=Sunday
    X['creat_season'] = ((X['creat_month'] - 1) // 3) + 1  # 1=Spring, 2=Summer, 3=Fall, 4=Winter
    X['is_weekend'] = (X['creat_weekday'] >= 5).astype(int)  # 1 if Saturday/Sunday
    
    # 注册时间特征
    X['reg_year'] = X['regDate_parsed'].dt.year
    X['reg_month'] = X['regDate_parsed'].dt.month
    X['reg_weekday'] = X['regDate_parsed'].dt.dayofweek
    X['reg_season'] = ((X['reg_month'] - 1) // 3) + 1
    
    # 删除临时列
    X.drop(['regDate_parsed', 'creatDate_parsed'], axis=1, inplace=True)
    print(f"  ✓ 创建车龄特征: car_age_days, car_age_years, days_since_reg")
    print(f"  ✓ 创建时间特征: creat_year, creat_month, creat_day, creat_weekday, creat_season, is_weekend")
    print(f"  ✓ 创建注册特征: reg_year, reg_month, reg_weekday, reg_season")

# 2.5.2 统计特征（品牌/车型相关）
print("\n2.5.2 统计特征（品牌/车型相关）...")
if 'brand' in X.columns:
    # 品牌价格统计（使用训练数据）
    brand_price_stats = train_df.groupby('brand')['price'].agg(['mean', 'std', 'count']).reset_index()
    brand_price_stats.columns = ['brand', 'brand_price_mean', 'brand_price_std', 'brand_count']
    X = X.merge(brand_price_stats, on='brand', how='left')
    
    # 填充可能的缺失值
    X['brand_price_mean'].fillna(train_df['price'].mean(), inplace=True)
    X['brand_price_std'].fillna(train_df['price'].std(), inplace=True)
    X['brand_count'].fillna(0, inplace=True)
    
    print(f"  ✓ 创建品牌统计特征: brand_price_mean, brand_price_std, brand_count")

if 'model' in X.columns:
    # 车型价格统计
    model_price_stats = train_df.groupby('model')['price'].agg(['mean', 'count']).reset_index()
    model_price_stats.columns = ['model', 'model_price_mean', 'model_count']
    X = X.merge(model_price_stats, on='model', how='left')
    
    # 填充可能的缺失值
    X['model_price_mean'].fillna(train_df['price'].mean(), inplace=True)
    X['model_count'].fillna(0, inplace=True)
    
    print(f"  ✓ 创建车型统计特征: model_price_mean, model_count")

# 2.5.2.1 目标编码（Target Encoding）用于高基数分类特征
print("\n2.5.2.1 目标编码（Target Encoding）...")
# 使用K折交叉验证进行目标编码，避免数据泄漏
if ('brand' in X.columns or 'model' in X.columns) and len(y) > 0:
    # 创建临时DataFrame用于目标编码
    X_temp = X.copy()
    X_temp['price'] = y.values
    
    # 创建目标编码特征
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    global_mean = y.mean()
    smoothing = 10  # 平滑因子
    
    # Brand目标编码
    if 'brand' in X.columns:
        X['brand_target_encoded'] = 0.0
        for train_idx, val_idx in kf.split(X):
            # 在训练折上计算均值
            brand_mean = X_temp.iloc[train_idx].groupby('brand')['price'].mean()
            # 应用到验证折
            X.loc[X.index[val_idx], 'brand_target_encoded'] = X.iloc[val_idx]['brand'].map(brand_mean)
            # 填充未见过的品牌
            X.loc[X.index[val_idx], 'brand_target_encoded'].fillna(global_mean, inplace=True)
        # 添加平滑（使用全局均值）
        X['brand_target_encoded'] = (X['brand_target_encoded'] * smoothing + global_mean) / (smoothing + 1)
        print(f"  ✓ 创建brand目标编码特征")
    
    # Model目标编码
    if 'model' in X.columns:
        X['model_target_encoded'] = 0.0
        for train_idx, val_idx in kf.split(X):
            # 在训练折上计算均值
            model_mean = X_temp.iloc[train_idx].groupby('model')['price'].mean()
            # 应用到验证折
            X.loc[X.index[val_idx], 'model_target_encoded'] = X.iloc[val_idx]['model'].map(model_mean)
            # 填充未见过的车型
            X.loc[X.index[val_idx], 'model_target_encoded'].fillna(global_mean, inplace=True)
        # 添加平滑
        X['model_target_encoded'] = (X['model_target_encoded'] * smoothing + global_mean) / (smoothing + 1)
        print(f"  ✓ 创建model目标编码特征")

# 2.5.3 基础交互特征
print("\n2.5.3 基础交互特征...")
# 创建功率密度特征（功率/里程）
if 'power' in X.columns and 'kilometer' in X.columns:
    X['power_per_km'] = X['power'] / (X['kilometer'] + 1)  # 避免除零
    print(f"  ✓ 创建功率密度特征: power_per_km")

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

# 额外特征工程（用于进一步降低MAE）
# 创建功率-里程交互特征
if 'power' in X.columns and 'kilometer' in X.columns:
    X['power_km_interaction'] = X['power'] * X['kilometer'] / 1000
    print(f"  创建功率-里程交互特征: power_km_interaction")

# 创建车龄平方特征（非线性关系）
if 'car_age_years' in X.columns:
    X['car_age_years_sq'] = X['car_age_years'] ** 2
    print(f"  创建车龄平方特征: car_age_years_sq")

# 创建功率平方特征
if 'power' in X.columns:
    X['power_sq'] = X['power'] ** 2 / 1000
    print(f"  创建功率平方特征: power_sq")

# 创建品牌-功率交互特征
if 'brand' in X.columns and 'power' in X.columns:
    X['brand_power'] = X['brand'] * X['power'] / 100
    print(f"  创建品牌-功率交互特征: brand_power")

# 创建车型-功率交互特征
if 'model' in X.columns and 'power' in X.columns:
    X['model_power'] = X['model'] * X['power'] / 100
    print(f"  ✓ 创建车型-功率交互特征: model_power")

# 2.5.4 多项式特征（二次项）
print("\n2.5.4 多项式特征（二次项）...")
# Power的二次项
if 'power' in X.columns:
    X['power_squared'] = X['power'] ** 2
    print(f"  ✓ 创建功率二次项: power_squared")

# Kilometer的二次项
if 'kilometer' in X.columns:
    X['kilometer_squared'] = X['kilometer'] ** 2
    print(f"  ✓ 创建里程二次项: kilometer_squared")

# Car age的二次项（如果还没创建）
if 'car_age_years' in X.columns and 'car_age_years_sq' not in X.columns:
    X['car_age_years_sq'] = X['car_age_years'] ** 2
    print(f"  ✓ 创建车龄二次项: car_age_years_sq")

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

# 使用随机划分，但确保训练集和验证集的数量
X_train, X_val, y_train_log, y_val_log = train_test_split(
    X, y_log, 
    train_size=TRAIN_SIZE,
    test_size=VAL_SIZE,
    random_state=RANDOM_STATE,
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
# 5. Optuna超参数优化
# ============================================================================
print("\n5. Optuna超参数优化...")
print("=" * 80)

# 5.1 XGBoost超参数优化
print("\n5.1 XGBoost超参数优化...")
print("-" * 80)

# 创建DMatrix（用于Optuna优化）
dtrain = xgb.DMatrix(X_train, label=y_train_log)
dval = xgb.DMatrix(X_val, label=y_val_log)

def objective_xgb(trial):
    """XGBoost超参数优化目标函数"""
    params = {
        'objective': 'reg:absoluteerror',
        'max_depth': trial.suggest_int('max_depth', 6, 12),
        'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.05),
        'subsample': trial.suggest_float('subsample', 0.8, 0.9),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.8, 0.9),
        'min_child_weight': trial.suggest_int('min_child_weight', 3, 10),
        'gamma': 0.1,
        'reg_alpha': 0.1,
        'reg_lambda': 2,
        'random_state': RANDOM_STATE,
        'eval_metric': 'mae',
        'tree_method': 'hist',
        'max_bin': 512
    }
    
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=2000,
        evals=[(dval, 'val')],
        early_stopping_rounds=100,
        verbose_eval=False
    )
    
    y_pred_log = model.predict(dval)
    y_pred = np.expm1(y_pred_log)
    mae = mean_absolute_error(y_val_orig, y_pred)
    return mae

print("开始优化（20次试验）...")
study_xgb = optuna.create_study(direction='minimize', study_name='xgb_tuning')
study_xgb.optimize(objective_xgb, n_trials=20, show_progress_bar=True)

best_xgb_params = study_xgb.best_params
best_xgb_mae = study_xgb.best_value
print(f"\n最佳XGBoost参数: {best_xgb_params}")
print(f"最佳XGBoost MAE: {best_xgb_mae:.2f}")

# 5.2 LightGBM超参数优化
print("\n5.2 LightGBM超参数优化...")
print("-" * 80)

def objective_lgb(trial):
    """LightGBM超参数优化目标函数"""
    params = {
        'objective': 'mae',
        'metric': 'mae',
        'n_estimators': 2000,
        'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.05),
        'num_leaves': trial.suggest_int('num_leaves', 25, 50),
        'max_depth': -1,
        'subsample': 0.9,
        'colsample_bytree': 0.9,
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 30),
        'random_state': RANDOM_STATE,
        'n_jobs': -1,
        'verbose': -1
    }
    
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train, y_train_log,
        eval_set=[(X_val, y_val_log)],
        eval_metric='mae',
        callbacks=[lgb.early_stopping(100, verbose=False)]
    )
    
    y_pred_log = model.predict(X_val)
    y_pred = np.expm1(y_pred_log)
    mae = mean_absolute_error(y_val_orig, y_pred)
    return mae

print("开始优化（15次试验）...")
study_lgb = optuna.create_study(direction='minimize', study_name='lgb_tuning')
study_lgb.optimize(objective_lgb, n_trials=15, show_progress_bar=True)

best_lgb_params = study_lgb.best_params
best_lgb_mae = study_lgb.best_value
print(f"\n最佳LightGBM参数: {best_lgb_params}")
print(f"最佳LightGBM MAE: {best_lgb_mae:.2f}")

# 5.3 CatBoost超参数优化
print("\n5.3 CatBoost超参数优化...")
print("-" * 80)

def objective_cb(trial):
    """CatBoost超参数优化目标函数"""
    params = {
        'loss_function': 'MAE',
        'eval_metric': 'MAE',
        'iterations': 2000,
        'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.05),
        'depth': trial.suggest_int('depth', 8, 12),
        'l2_leaf_reg': trial.suggest_int('l2_leaf_reg', 1, 7),
        'random_seed': RANDOM_STATE,
        'verbose': False,
        'early_stopping_rounds': 100,
        'task_type': 'CPU'
    }
    
    model = cb.CatBoostRegressor(**params)
    model.fit(
        X_train, y_train_log,
        eval_set=[(X_val, y_val_log)],
        verbose=False
    )
    
    y_pred_log = model.predict(X_val)
    y_pred = np.expm1(y_pred_log)
    mae = mean_absolute_error(y_val_orig, y_pred)
    return mae

print("开始优化（15次试验）...")
study_cb = optuna.create_study(direction='minimize', study_name='cb_tuning')
study_cb.optimize(objective_cb, n_trials=15, show_progress_bar=True)

best_cb_params = study_cb.best_params
best_cb_mae = study_cb.best_value
print(f"\n最佳CatBoost参数: {best_cb_params}")
print(f"最佳CatBoost MAE: {best_cb_mae:.2f}")

print("\n" + "=" * 80)
print("超参数优化完成!")
print("=" * 80)
print(f"  - XGBoost最佳MAE: {best_xgb_mae:.2f}")
print(f"  - LightGBM最佳MAE: {best_lgb_mae:.2f}")
print(f"  - CatBoost最佳MAE: {best_cb_mae:.2f}")
print("=" * 80)

# ============================================================================
# 6. 训练XGBoost模型（使用最佳参数）
# ============================================================================
print("\n6. 训练XGBoost模型（使用最佳参数）...")
print("=" * 80)

# 使用XGBoost的DMatrix格式（更适合显示评估指标）
print("开始训练（使用Optuna优化的最佳参数）...")
print("-" * 80)

# 使用Optuna找到的最佳参数
params = {
    'objective': 'reg:absoluteerror',
    'max_depth': best_xgb_params['max_depth'],
    'learning_rate': best_xgb_params['learning_rate'],
    'subsample': best_xgb_params['subsample'],
    'colsample_bytree': best_xgb_params['colsample_bytree'],
    'min_child_weight': best_xgb_params['min_child_weight'],
    'colsample_bylevel': 0.9,
    'gamma': 0.1,
    'reg_alpha': 0.1,
    'reg_lambda': 2,
    'random_state': RANDOM_STATE,
    'eval_metric': 'mae',
    'tree_method': 'hist',
    'max_bin': 512
}

print(f"使用参数: {params}")

# 训练模型，显示验证集MAE
# 由于学习率降低，需要更多迭代次数
evals_result = {}
xgb_model = xgb.train(
    params,
    dtrain,
    num_boost_round=MAX_BOOST_ROUNDS,              # 增加最大迭代次数（配合低学习率）
    evals=[(dtrain, 'train'), (dval, 'validation')],
    early_stopping_rounds=EARLY_STOPPING_ROUNDS,   # 增加early stopping轮数，更耐心等待
    evals_result=evals_result,
    verbose_eval=VERBOSE_EVAL                      # 每N轮显示一次
)

print("-" * 80)
print("训练完成!")

# 获取最佳迭代次数
best_iteration = xgb_model.best_iteration if hasattr(xgb_model, 'best_iteration') else 5000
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
# 7. 模型评估
# ============================================================================
print("\n7. 模型评估...")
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

# 记录初始XGBoost的MAE
mae_tracking['00_xgboost_initial'] = {
    'val_mae': val_mae,
    'train_mae': train_mae,
    'filename': 'N/A (validation only)'
}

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
# 8. 特征重要性分析与特征选择
# ============================================================================
print("\n8. 特征重要性分析与特征选择...")
print("=" * 80)

# 8.1 获取特征重要性
print("\n8.1 特征重要性分析...")
importance_dict = xgb_model.get_score(importance_type='weight')
all_features = X.columns.tolist()
feature_importance = pd.DataFrame({
    'feature': all_features,
    'importance': [importance_dict.get(f'f{i}', 0) for i in range(len(all_features))]
}).sort_values('importance', ascending=False)

print("\nTop 20 重要特征:")
print(feature_importance.head(20).to_string(index=False))

print(f"\nBottom 10 特征:")
print(feature_importance.tail(10).to_string(index=False))

# 8.2 特征选择策略
print("\n8.2 特征选择...")
# 计算重要性阈值（移除底部15%的特征）
importance_threshold_percentile = 15  # 移除底部15%
n_features_to_remove = int(len(all_features) * (importance_threshold_percentile / 100))
n_features_to_keep = len(all_features) - n_features_to_remove

# 选择Top特征
selected_features = feature_importance.head(n_features_to_keep)['feature'].tolist()
removed_features = feature_importance.tail(n_features_to_remove)['feature'].tolist()

print(f"  原始特征数: {len(all_features)}")
print(f"  保留特征数: {len(selected_features)} ({len(selected_features)/len(all_features)*100:.1f}%)")
print(f"  移除特征数: {len(removed_features)} ({len(removed_features)/len(all_features)*100:.1f}%)")
print(f"\n移除的特征: {removed_features[:10]}{'...' if len(removed_features) > 10 else ''}")

# 8.3 使用选择的特征重新训练
print("\n8.3 使用选择的特征重新训练XGBoost...")
X_train_selected = X_train[selected_features]
X_val_selected = X_val[selected_features]

dtrain_selected = xgb.DMatrix(X_train_selected, label=y_train_log)
dval_selected = xgb.DMatrix(X_val_selected, label=y_val_log)

# 使用相同参数重新训练
evals_result_selected = {}
xgb_model_selected = xgb.train(
    params,
    dtrain_selected,
    num_boost_round=MAX_BOOST_ROUNDS,
    evals=[(dtrain_selected, 'train'), (dval_selected, 'validation')],
    early_stopping_rounds=EARLY_STOPPING_ROUNDS,
    evals_result=evals_result_selected,
    verbose_eval=False  # 静默训练
)

# 评估特征选择后的模型
y_val_pred_selected_log = xgb_model_selected.predict(dval_selected)
y_val_pred_selected = np.expm1(y_val_pred_selected_log)
val_mae_selected = mean_absolute_error(y_val_orig, y_val_pred_selected)
val_rmse_selected = np.sqrt(mean_squared_error(y_val_orig, y_val_pred_selected))

print(f"\n特征选择前后对比:")
print(f"  原始模型 - 特征数: {len(all_features)}, MAE: {val_mae:.2f}, RMSE: {val_rmse:.2f}")
print(f"  选择后模型 - 特征数: {len(selected_features)}, MAE: {val_mae_selected:.2f}, RMSE: {val_rmse_selected:.2f}")

mae_improvement = ((val_mae - val_mae_selected) / val_mae) * 100
print(f"  MAE改进: {mae_improvement:.2f}%")

# 记录特征选择后的MAE
mae_tracking['00_xgboost_after_feature_selection'] = {
    'val_mae': val_mae_selected,
    'train_mae': 'N/A',
    'filename': 'N/A (validation only)'
}

# 8.4 选择更好的模型
if val_mae_selected < val_mae:
    print(f"\n✅ 特征选择后模型更优，使用选择的特征集")
    # 更新为选择后的特征和模型
    X_train = X_train_selected
    X_val = X_val_selected
    dtrain = dtrain_selected
    dval = dval_selected
    xgb_model = xgb_model_selected
    val_mae = val_mae_selected
    val_rmse = val_rmse_selected
    best_iteration = xgb_model_selected.best_iteration
    use_selected_features = True
    # 重新计算预测
    y_val_pred = y_val_pred_selected
else:
    print(f"\n⚠️ 原始模型更优，保留所有特征")
    use_selected_features = False
    selected_features = all_features

print(f"\n最终使用特征数: {len(selected_features)}")

# ============================================================================
# 9. 模型集成（XGBoost + LightGBM + CatBoost）
# ============================================================================
print("\n9. 模型集成 (XGBoost + LightGBM + CatBoost)...")
print("=" * 80)
print(f"使用特征数: {len(selected_features)}")

# 9.1 训练LightGBM模型（使用最佳参数）
print("\n9.1 训练LightGBM模型（使用最佳参数）...")
lgb_params = {
    'objective': 'mae',
    'metric': 'mae',
    'n_estimators': MAX_BOOST_ROUNDS,
    'learning_rate': best_lgb_params['learning_rate'],
    'num_leaves': best_lgb_params['num_leaves'],
    'max_depth': -1,
    'subsample': 0.9,
    'colsample_bytree': 0.9,
    'min_child_samples': best_lgb_params['min_child_samples'],
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'verbose': -1
}

print(f"使用参数: learning_rate={best_lgb_params['learning_rate']}, num_leaves={best_lgb_params['num_leaves']}, min_child_samples={best_lgb_params['min_child_samples']}")

lgb_model = lgb.LGBMRegressor(**lgb_params)
lgb_model.fit(
    X_train, y_train_log,
    eval_set=[(X_val, y_val_log)],
    eval_metric='mae',
    callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=True)]
)

# 9.2 训练CatBoost模型（使用最佳参数）
print("\n9.2 训练CatBoost模型（使用最佳参数）...")
cb_params = {
    'loss_function': 'MAE',
    'eval_metric': 'MAE',
    'iterations': MAX_BOOST_ROUNDS,
    'learning_rate': best_cb_params['learning_rate'],
    'depth': best_cb_params['depth'],
    'l2_leaf_reg': best_cb_params['l2_leaf_reg'],
    'random_seed': RANDOM_STATE,
    'verbose': VERBOSE_EVAL,
    'early_stopping_rounds': EARLY_STOPPING_ROUNDS,
    'task_type': 'CPU'
}

print(f"使用参数: learning_rate={best_cb_params['learning_rate']}, depth={best_cb_params['depth']}, l2_leaf_reg={best_cb_params['l2_leaf_reg']}")

cb_model = cb.CatBoostRegressor(**cb_params)
cb_model.fit(
    X_train, y_train_log,
    eval_set=[(X_val, y_val_log)],
)

# 9.3 集成模型评估
print("\n9.3 集成模型评估...")
# 获取LightGBM预测
y_val_pred_lgb_log = lgb_model.predict(X_val)
y_val_pred_lgb = np.expm1(y_val_pred_lgb_log)
val_mae_lgb = mean_absolute_error(y_val_orig, y_val_pred_lgb)

# 获取CatBoost预测
y_val_pred_cb_log = cb_model.predict(X_val)
y_val_pred_cb = np.expm1(y_val_pred_cb_log)
val_mae_cb = mean_absolute_error(y_val_orig, y_val_pred_cb)

print("\n模型性能对比:")
print(f"  - XGBoost MAE: {val_mae:.2f}")
print(f"  - LightGBM MAE: {val_mae_lgb:.2f}")
print(f"  - CatBoost MAE: {val_mae_cb:.2f}")

# 动态计算集成权重（基于验证集MAE）
print("\n计算动态集成权重（基于验证集MAE）...")
epsilon = 1e-6  # 防止除零

# 计算每个模型的逆MAE权重
inverse_mae_xgb = 1.0 / (val_mae + epsilon)
inverse_mae_lgb = 1.0 / (val_mae_lgb + epsilon)
inverse_mae_cb = 1.0 / (val_mae_cb + epsilon)

# 归一化权重，使其总和为1
total_inverse_mae = inverse_mae_xgb + inverse_mae_lgb + inverse_mae_cb
ensemble_weight_xgb = inverse_mae_xgb / total_inverse_mae
ensemble_weight_lgb = inverse_mae_lgb / total_inverse_mae
ensemble_weight_cb = inverse_mae_cb / total_inverse_mae

print(f"\n动态权重分配:")
print(f"  - XGBoost: {ensemble_weight_xgb:.4f} (MAE: {val_mae:.2f})")
print(f"  - LightGBM: {ensemble_weight_lgb:.4f} (MAE: {val_mae_lgb:.2f})")
print(f"  - CatBoost: {ensemble_weight_cb:.4f} (MAE: {val_mae_cb:.2f})")
print(f"  - 权重总和: {ensemble_weight_xgb + ensemble_weight_lgb + ensemble_weight_cb:.4f}")

# 集成预测（使用动态权重）
y_val_pred_ensemble = (y_val_pred * ensemble_weight_xgb) + \
                      (y_val_pred_lgb * ensemble_weight_lgb) + \
                      (y_val_pred_cb * ensemble_weight_cb)
val_mae_ensemble = mean_absolute_error(y_val_orig, y_val_pred_ensemble)

print(f"\n  - 集成模型 MAE: {val_mae_ensemble:.2f}")

# 计算改进幅度
best_single_mae = min(val_mae, val_mae_lgb, val_mae_cb)
improvement_vs_best = ((best_single_mae - val_mae_ensemble) / best_single_mae) * 100
improvement_xgb = ((val_mae - val_mae_ensemble) / val_mae) * 100

print(f"\n  集成模型相对XGBoost提升: {improvement_xgb:.2f}%")
print(f"  集成模型相对最佳单模型提升: {improvement_vs_best:.2f}%")

# 9.4 Stacking集成（元模型）
print("\n9.4 Stacking集成（元模型）...")
print("-" * 80)

# 使用验证集上的预测作为元特征
meta_features_val = np.column_stack([
    y_val_pred,
    y_val_pred_lgb,
    y_val_pred_cb
])

# 训练元模型（Ridge回归）
meta_model = Ridge(alpha=1.0, random_state=RANDOM_STATE)
meta_model.fit(meta_features_val, y_val_orig)

# 在验证集上评估Stacking
y_val_pred_stacking = meta_model.predict(meta_features_val)
y_val_pred_stacking = np.maximum(y_val_pred_stacking, 0)  # 确保非负
val_mae_stacking = mean_absolute_error(y_val_orig, y_val_pred_stacking)

print(f"\nStacking模型性能:")
print(f"  - Stacking验证集MAE: {val_mae_stacking:.2f}")
print(f"  - 相对加权集成改进: {((val_mae_ensemble - val_mae_stacking) / val_mae_ensemble * 100):.2f}%")

# 选择更好的集成方法
if val_mae_stacking < val_mae_ensemble:
    print(f"\n✅ Stacking模型更优，将使用Stacking进行最终预测")
    use_stacking = True
    final_ensemble_mae = val_mae_stacking
else:
    print(f"\n✅ 加权集成更优，将使用加权集成进行最终预测")
    use_stacking = False
    final_ensemble_mae = val_mae_ensemble

# ============================================================================
# 10. 读取测试数据并进行预测
# ============================================================================
print("\n10. 读取测试数据并进行预测...")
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

# 移除与训练集相同的无用特征
test_features_to_drop = ['SaleID'] + uninformative_features
X_test = test_df.drop([col for col in test_features_to_drop if col in test_df.columns], axis=1)

print(f"测试集特征数量: {X_test.shape[1]}")
print(f"测试集样本数量: {X_test.shape[0]}")

# 处理特殊值 "-" 在 notRepairedDamage 字段
if 'notRepairedDamage' in X_test.columns:
    X_test['notRepairedDamage'] = X_test['notRepairedDamage'].replace('-', np.nan)
    X_test['notRepairedDamage'] = pd.to_numeric(X_test['notRepairedDamage'], errors='coerce')

# 处理异常值（与训练集相同的处理）
if 'power' in X_test.columns:
    # 使用训练集的平均值替换负值（避免数据泄漏）
    negative_power_test = (X_test['power'] < 0).sum()
    if negative_power_test > 0:
        # 使用训练集中非负值的平均值
        mean_power_train = X[X['power'] >= 0]['power'].mean()
        print(f"  测试集power负值数量: {negative_power_test}, 使用训练集平均值 {mean_power_train:.2f} 替换")
        X_test.loc[X_test['power'] < 0, 'power'] = mean_power_train
if 'kilometer' in X_test.columns:
    # 使用训练集的分位数
    q1 = X['kilometer'].quantile(0.01)
    q99 = X['kilometer'].quantile(0.99)
    X_test['kilometer'] = X_test['kilometer'].clip(lower=q1, upper=q99)

# 特征工程（与训练集相同的特征工程）
print("\n应用特征工程到测试集...")

# 时间相关特征（增强版）
print("  时间特征...")
if 'regDate' in X_test.columns and 'creatDate' in X_test.columns:
    X_test['regDate_parsed'] = pd.to_datetime(X_test['regDate'].astype(str), format='%Y%m%d', errors='coerce')
    X_test['creatDate_parsed'] = pd.to_datetime(X_test['creatDate'].astype(str), format='%Y%m%d', errors='coerce')
    
    reference_date = pd.Timestamp('2016-03-01')
    
    # 车龄特征
    X_test['car_age_days'] = (reference_date - X_test['regDate_parsed']).dt.days
    X_test['car_age_years'] = X_test['car_age_days'] / 365.25
    X_test['days_since_reg'] = (X_test['creatDate_parsed'] - X_test['regDate_parsed']).dt.days
    
    # 创建时间特征
    X_test['creat_year'] = X_test['creatDate_parsed'].dt.year
    X_test['creat_month'] = X_test['creatDate_parsed'].dt.month
    X_test['creat_day'] = X_test['creatDate_parsed'].dt.day
    X_test['creat_weekday'] = X_test['creatDate_parsed'].dt.dayofweek
    X_test['creat_season'] = ((X_test['creat_month'] - 1) // 3) + 1
    X_test['is_weekend'] = (X_test['creat_weekday'] >= 5).astype(int)
    
    # 注册时间特征
    X_test['reg_year'] = X_test['regDate_parsed'].dt.year
    X_test['reg_month'] = X_test['regDate_parsed'].dt.month
    X_test['reg_weekday'] = X_test['regDate_parsed'].dt.dayofweek
    X_test['reg_season'] = ((X_test['reg_month'] - 1) // 3) + 1
    
    X_test.drop(['regDate_parsed', 'creatDate_parsed'], axis=1, inplace=True)
    print("    ✓ 车龄、创建时间、注册时间特征")

# 统计特征（使用训练集的统计信息）
print("  统计特征（使用训练集统计）...")
if 'brand' in X_test.columns:
    # 使用训练集的品牌统计
    brand_price_stats = train_df.groupby('brand')['price'].agg(['mean', 'std', 'count']).reset_index()
    brand_price_stats.columns = ['brand', 'brand_price_mean', 'brand_price_std', 'brand_count']
    X_test = X_test.merge(brand_price_stats, on='brand', how='left')
    X_test['brand_price_mean'].fillna(train_df['price'].mean(), inplace=True)
    X_test['brand_price_std'].fillna(train_df['price'].std(), inplace=True)
    X_test['brand_count'].fillna(0, inplace=True)
    print("    ✓ 品牌统计特征")

if 'model' in X_test.columns:
    # 使用训练集的车型统计
    model_price_stats = train_df.groupby('model')['price'].agg(['mean', 'count']).reset_index()
    model_price_stats.columns = ['model', 'model_price_mean', 'model_count']
    X_test = X_test.merge(model_price_stats, on='model', how='left')
    X_test['model_price_mean'].fillna(train_df['price'].mean(), inplace=True)
    X_test['model_count'].fillna(0, inplace=True)
    print("    ✓ 车型统计特征")

# 目标编码（使用训练集的编码值）
print("  目标编码（使用训练集编码）...")
if 'brand' in X_test.columns and 'brand_target_encoded' in X.columns:
    try:
        # 使用训练集的brand目标编码映射
        brand_target_map = X.groupby('brand')['brand_target_encoded'].first().to_dict()
        X_test['brand_target_encoded'] = X_test['brand'].map(brand_target_map)
        # 填充未见过的品牌（使用训练集的全局均值）
        X_test['brand_target_encoded'].fillna(X['brand_target_encoded'].mean(), inplace=True)
        print("    ✓ brand目标编码")
    except Exception as e:
        print(f"    ⚠ brand目标编码失败: {e}")

if 'model' in X_test.columns and 'model_target_encoded' in X.columns:
    try:
        # 使用训练集的model目标编码映射
        model_target_map = X.groupby('model')['model_target_encoded'].first().to_dict()
        X_test['model_target_encoded'] = X_test['model'].map(model_target_map)
        # 填充未见过的车型
        X_test['model_target_encoded'].fillna(X['model_target_encoded'].mean(), inplace=True)
        print("    ✓ model目标编码")
    except Exception as e:
        print(f"    ⚠ model目标编码失败: {e}")

# 基础交互特征
print("  基础交互特征...")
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

# 创建功率-里程交互特征
if 'power' in X_test.columns and 'kilometer' in X_test.columns:
    X_test['power_km_interaction'] = X_test['power'] * X_test['kilometer'] / 1000

# 创建品牌-功率交互特征
if 'brand' in X_test.columns and 'power' in X_test.columns:
    X_test['brand_power'] = X_test['brand'] * X_test['power'] / 100

# 创建车型-功率交互特征
if 'model' in X_test.columns and 'power' in X_test.columns:
    X_test['model_power'] = X_test['model'] * X_test['power'] / 100

print("    ✓ 各类交互特征")

# 多项式特征（二次项）
print("  多项式特征...")
if 'power' in X_test.columns:
    X_test['power_squared'] = X_test['power'] ** 2
    X_test['power_sq'] = X_test['power'] ** 2 / 1000  # 保持与训练集一致

if 'kilometer' in X_test.columns:
    X_test['kilometer_squared'] = X_test['kilometer'] ** 2

if 'car_age_years' in X_test.columns:
    X_test['car_age_years_sq'] = X_test['car_age_years'] ** 2

print("    ✓ 二次项特征")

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

# 确保测试集包含所有选择的特征
# 如果测试集缺少某些特征，添加它们并填充0
print(f"\n对齐测试集特征（使用选择的{len(selected_features)}个特征）...")
for col in selected_features:
    if col not in X_test.columns:
        X_test[col] = 0
        print(f"  添加缺失特征: {col} (填充0)")

# 确保测试集只包含选择的特征，且顺序一致
X_test = X_test[selected_features]

print(f"测试集最终特征数: {X_test.shape[1]}")
print(f"测试集缺失值总数: {X_test.isnull().sum().sum()}")

# ============================================================================
# 11. 使用全部训练数据重新训练最终模型
# ============================================================================
print("\n11. 使用全部训练数据重新训练最终模型...")
print("=" * 80)
print(f"使用特征数: {len(selected_features)}")

# 准备完整训练数据（使用选择的特征）
X_full_selected = X[selected_features] if use_selected_features else X

# 11.1 重新训练XGBoost
print("\n11.1 重新训练XGBoost...")
dtrain_full = xgb.DMatrix(X_full_selected, label=y_log)
xgb_final = xgb.train(
    params,
    dtrain_full,
    num_boost_round=best_iteration,
    verbose_eval=VERBOSE_EVAL
)

# 11.2 重新训练LightGBM
print("\n11.2 重新训练LightGBM...")
lgb_final = lgb.LGBMRegressor(**lgb_params)
# 使用最佳迭代次数
lgb_final.n_estimators = lgb_model.best_iteration_ if lgb_model.best_iteration_ else MAX_BOOST_ROUNDS
lgb_final.fit(X_full_selected, y_log)

# 11.3 重新训练CatBoost
print("\n11.3 重新训练CatBoost...")
cb_final = cb.CatBoostRegressor(**cb_params)
# 使用最佳迭代次数
cb_final.set_params(iterations=cb_model.get_best_iteration())
cb_final.fit(X_full_selected, y_log)

# ============================================================================
# 12. 对测试集进行预测
# ============================================================================
print("\n12. 对测试集进行预测...")
print("=" * 80)

# 12.1 获取XGBoost预测
print("生成XGBoost预测...")
dtest = xgb.DMatrix(X_test)
y_test_pred_xgb_log = xgb_final.predict(dtest)
y_test_pred_xgb = np.expm1(y_test_pred_xgb_log)

# 12.2 获取LightGBM预测
print("生成LightGBM预测...")
y_test_pred_lgb_log = lgb_final.predict(X_test)
y_test_pred_lgb = np.expm1(y_test_pred_lgb_log)

# 12.3 获取CatBoost预测
print("生成CatBoost预测...")
y_test_pred_cb_log = cb_final.predict(X_test)
y_test_pred_cb = np.expm1(y_test_pred_cb_log)

# 12.4 保存各模型单独预测结果
print("\n12.4 保存各模型预测结果...")
print("-" * 80)

# Stage 1: XGBoost单独预测
save_predictions('01_xgboost_only', test_sale_ids, y_test_pred_xgb, 
                 val_mae=val_mae, train_mae=train_mae)

# Stage 2: LightGBM单独预测
save_predictions('02_lightgbm_only', test_sale_ids, y_test_pred_lgb, 
                 val_mae=val_mae_lgb)

# Stage 3: CatBoost单独预测
save_predictions('03_catboost_only', test_sale_ids, y_test_pred_cb, 
                 val_mae=val_mae_cb)

# 12.5 加权集成预测
print("\n12.5 生成加权集成预测...")
y_test_pred_weighted = (y_test_pred_xgb * ensemble_weight_xgb) + \
                       (y_test_pred_lgb * ensemble_weight_lgb) + \
                       (y_test_pred_cb * ensemble_weight_cb)
y_test_pred_weighted = np.maximum(y_test_pred_weighted, 0)

# Stage 4: 加权集成预测
save_predictions('04_weighted_ensemble', test_sale_ids, y_test_pred_weighted, 
                 val_mae=val_mae_ensemble)

# 12.6 Stacking集成预测
print("\n12.6 生成Stacking集成预测...")
# 使用测试集上的预测作为元特征
meta_features_test = np.column_stack([
    y_test_pred_xgb,
    y_test_pred_lgb,
    y_test_pred_cb
])
y_test_pred_stacking = meta_model.predict(meta_features_test)
y_test_pred_stacking = np.maximum(y_test_pred_stacking, 0)

# Stage 5: Stacking集成预测
save_predictions('05_stacking_ensemble', test_sale_ids, y_test_pred_stacking, 
                 val_mae=val_mae_stacking)

# 12.7 选择最佳预测（Stacking或加权集成）
print("\n12.7 选择最佳预测方法...")
if use_stacking:
    y_test_pred = y_test_pred_stacking
    final_method = "Stacking"
    final_mae = val_mae_stacking
else:
    y_test_pred = y_test_pred_weighted
    final_method = "加权集成"
    final_mae = val_mae_ensemble

print(f"  使用最佳方法: {final_method} (验证集MAE: {final_mae:.2f})")

# Stage 6: 最终预测（最佳方法）
save_predictions('06_final_best', test_sale_ids, y_test_pred, 
                 val_mae=final_mae)

print(f"\n预测价格统计（最终）:")
print(f"  最小值: {y_test_pred.min():.2f}")
print(f"  最大值: {y_test_pred.max():.2f}")
print(f"  均值: {y_test_pred.mean():.2f}")
print(f"  中位数: {np.median(y_test_pred):.2f}")

# ============================================================================
# 13. 生成预测结果并保存（主文件）
# ============================================================================
print("\n13. 保存最终预测结果（主文件）...")
print("=" * 80)

# 创建结果DataFrame（与原始格式保持一致）
result_df = pd.DataFrame({
    'SaleID': test_sale_ids,
    'price': y_test_pred
})

# 将价格四舍五入为整数
result_df['price'] = result_df['price'].round().astype(int)

# 保存到CSV文件（主文件，保持向后兼容）
output_file = 'xgboost_predictions.csv'
result_df.to_csv(output_file, index=False, sep=',')
print(f"最终预测结果已保存到: {output_file}")
print(f"结果形状: {result_df.shape}")
print(f"\n前10行结果:")
print(result_df.head(10))
print(f"\n最后5行结果:")
print(result_df.tail(5))

# 打印MAE跟踪总结
print_mae_summary()

print("\n" + "=" * 80)
print("完成!")
print("=" * 80)
print(f"\n模型总结:")
print(f"  - XGBoost验证集MAE: {val_mae:.2f} (权重: {ensemble_weight_xgb:.4f})")
print(f"  - LightGBM验证集MAE: {val_mae_lgb:.2f} (权重: {ensemble_weight_lgb:.4f})")
print(f"  - CatBoost验证集MAE: {val_mae_cb:.2f} (权重: {ensemble_weight_cb:.4f})")
print(f"  - 加权集成验证集MAE: {val_mae_ensemble:.2f}")
print(f"  - Stacking验证集MAE: {val_mae_stacking:.2f}")
print(f"  - 最终方法: {final_method} (验证集MAE: {final_mae:.2f})")
print(f"  - 相对最佳单模型改进: {improvement_vs_best:.2f}%")
print(f"\n  - 最佳XGBoost迭代次数: {best_iteration}")
print(f"  - 最佳LightGBM迭代次数: {lgb_model.best_iteration_}")
print(f"  - 最佳CatBoost迭代次数: {cb_model.get_best_iteration()}")
print(f"  - 测试集预测数量: {len(result_df)}")
print(f"\n生成的文件:")
print(f"  - 主文件: xgboost_predictions.csv")
for stage, metrics in mae_tracking.items():
    print(f"  - {stage}: {metrics.get('filename', 'N/A')}")
print("=" * 80)
