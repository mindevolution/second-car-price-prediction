"""
测试不同的 TRAIN_SIZE 和 VAL_SIZE 组合，找到使验证集 MAE 最小的最佳值
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 配置参数
# ============================================================================
MAX_BOOST_ROUNDS = 2000        # 最大训练轮数（快速测试）
EARLY_STOPPING_ROUNDS = 100   # 早停轮数（快速测试）
RANDOM_STATE = 42             # 随机种子
VERBOSE_EVAL = False          # 不显示训练进度

# 最佳超参数（从主脚本复制）
BEST_XGB_PARAMS = {
    'max_depth': 11,
    'learning_rate': 0.028898143393785755,
    'subsample': 0.8681501441216225,
    'colsample_bytree': 0.8789930382843204,
    'min_child_weight': 8
}

BEST_LGB_PARAMS = {
    'learning_rate': 0.049837450617658124,
    'num_leaves': 50,
    'min_child_samples': 23
}

BEST_CB_PARAMS = {
    'learning_rate': 0.04131800240469599,
    'depth': 9,
    'l2_leaf_reg': 5
}

# ============================================================================
# 1. 读取数据
# ============================================================================
print("=" * 80)
print("测试不同的训练集/验证集划分比例")
print("=" * 80)

print("\n1. 读取训练数据...")
train_file = 'data/used_car_train_20200313.csv'
train_df = pd.read_csv(train_file, sep=' ')

print(f"数据形状: {train_df.shape}")
total_samples = len(train_df)
print(f"总样本数: {total_samples}")

# ============================================================================
# 2. 数据预处理（简化版，只做必要的预处理）
# ============================================================================
print("\n2. 数据预处理...")

# 移除无用特征
uninformative_features = ['name', 'offerType', 'seller']
features_to_drop = ['SaleID', 'price'] + uninformative_features
X = train_df.drop([col for col in features_to_drop if col in train_df.columns], axis=1)
y = train_df['price'].copy()

# 处理特殊值
if 'notRepairedDamage' in X.columns:
    X['notRepairedDamage'] = X['notRepairedDamage'].replace('-', np.nan)
    X['notRepairedDamage'] = pd.to_numeric(X['notRepairedDamage'], errors='coerce')

# 简单填充缺失值
X = X.fillna(X.median())

# 确保所有特征都是数值型
for col in X.columns:
    if X[col].dtype == 'object':
        X[col] = pd.to_numeric(X[col], errors='coerce')
        X[col].fillna(0, inplace=True)

# 目标变量变换
y_log = np.log1p(y)

print(f"特征数量: {X.shape[1]}")
print(f"样本数量: {X.shape[0]}")

# ============================================================================
# 3. 定义测试的训练集/验证集大小组合
# ============================================================================
# 测试不同的划分比例
# 总数据量: 150000
# 常见的划分比例: 80/20, 85/15, 90/10, 75/25

test_configs = [
    # (train_size, val_size, description)
    (120000, 30000, "80/20"),
    (127500, 22500, "85/15 (当前)"),
    (135000, 15000, "90/10"),
    (112500, 37500, "75/25"),
    (105000, 45000, "70/30"),
    (130000, 20000, "86.7/13.3"),
    (125000, 25000, "83.3/16.7"),
]

# 确保所有配置的总和不超过总样本数
test_configs = [(t, v, d) for t, v, d in test_configs if t + v <= total_samples]

print(f"\n3. 测试配置:")
print(f"  将测试 {len(test_configs)} 种不同的划分比例")
for t, v, d in test_configs:
    print(f"    - {d}: 训练集={t}, 验证集={v}, 总和={t+v}")

# ============================================================================
# 4. 测试每个配置
# ============================================================================
print("\n" + "=" * 80)
print("开始测试...")
print("=" * 80)

results = []

for idx, (train_size, val_size, description) in enumerate(test_configs, 1):
    print(f"\n{'='*80}")
    print(f"测试 {idx}/{len(test_configs)}: {description}")
    print(f"训练集: {train_size}, 验证集: {val_size}")
    print(f"{'='*80}")
    
    try:
        # 划分训练集和验证集
        X_train, X_val, y_train_log, y_val_log = train_test_split(
            X, y_log,
            train_size=train_size,
            test_size=val_size,
            random_state=RANDOM_STATE,
            shuffle=True
        )
        
        y_train_orig = np.expm1(y_train_log)
        y_val_orig = np.expm1(y_val_log)
        
        # 训练XGBoost（快速版本）
        print("\n训练XGBoost...")
        dtrain = xgb.DMatrix(X_train, label=y_train_log)
        dval = xgb.DMatrix(X_val, label=y_val_log)
        
        params = {
            'objective': 'reg:absoluteerror',
            'max_depth': BEST_XGB_PARAMS['max_depth'],
            'learning_rate': BEST_XGB_PARAMS['learning_rate'],
            'subsample': BEST_XGB_PARAMS['subsample'],
            'colsample_bytree': BEST_XGB_PARAMS['colsample_bytree'],
            'min_child_weight': BEST_XGB_PARAMS['min_child_weight'],
            'colsample_bylevel': 0.9,
            'gamma': 0.1,
            'reg_alpha': 0.1,
            'reg_lambda': 2,
            'random_state': RANDOM_STATE,
            'eval_metric': 'mae',
            'tree_method': 'hist',
            'max_bin': 512
        }
        
        xgb_model = xgb.train(
            params,
            dtrain,
            num_boost_round=MAX_BOOST_ROUNDS,
            evals=[(dval, 'val')],
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            verbose_eval=VERBOSE_EVAL
        )
        
        y_val_pred_log = xgb_model.predict(dval)
        y_val_pred = np.expm1(y_val_pred_log)
        val_mae_xgb = mean_absolute_error(y_val_orig, y_val_pred)
        
        # 训练LightGBM（快速版本）
        print("训练LightGBM...")
        lgb_params = {
            'objective': 'mae',
            'metric': 'mae',
            'n_estimators': MAX_BOOST_ROUNDS,
            'learning_rate': BEST_LGB_PARAMS['learning_rate'],
            'num_leaves': BEST_LGB_PARAMS['num_leaves'],
            'max_depth': -1,
            'subsample': 0.9,
            'colsample_bytree': 0.9,
            'min_child_samples': BEST_LGB_PARAMS['min_child_samples'],
            'random_state': RANDOM_STATE,
            'n_jobs': -1,
            'verbose': -1
        }
        
        lgb_model = lgb.LGBMRegressor(**lgb_params)
        lgb_model.fit(
            X_train, y_train_log,
            eval_set=[(X_val, y_val_log)],
            eval_metric='mae',
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)]
        )
        
        y_val_pred_lgb_log = lgb_model.predict(X_val)
        y_val_pred_lgb = np.expm1(y_val_pred_lgb_log)
        val_mae_lgb = mean_absolute_error(y_val_orig, y_val_pred_lgb)
        
        # 训练CatBoost（快速版本）
        print("训练CatBoost...")
        cb_params = {
            'loss_function': 'MAE',
            'eval_metric': 'MAE',
            'iterations': MAX_BOOST_ROUNDS,
            'learning_rate': BEST_CB_PARAMS['learning_rate'],
            'depth': BEST_CB_PARAMS['depth'],
            'l2_leaf_reg': BEST_CB_PARAMS['l2_leaf_reg'],
            'random_seed': RANDOM_STATE,
            'verbose': False,
            'early_stopping_rounds': EARLY_STOPPING_ROUNDS,
            'task_type': 'CPU'
        }
        
        cb_model = cb.CatBoostRegressor(**cb_params)
        cb_model.fit(
            X_train, y_train_log,
            eval_set=[(X_val, y_val_log)],
            verbose=False
        )
        
        y_val_pred_cb_log = cb_model.predict(X_val)
        y_val_pred_cb = np.expm1(y_val_pred_cb_log)
        val_mae_cb = mean_absolute_error(y_val_orig, y_val_pred_cb)
        
        # 计算集成预测
        epsilon = 1e-6
        inverse_mae_xgb = 1.0 / (val_mae_xgb + epsilon)
        inverse_mae_lgb = 1.0 / (val_mae_lgb + epsilon)
        inverse_mae_cb = 1.0 / (val_mae_cb + epsilon)
        total_inverse_mae = inverse_mae_xgb + inverse_mae_lgb + inverse_mae_cb
        
        ensemble_weight_xgb = inverse_mae_xgb / total_inverse_mae
        ensemble_weight_lgb = inverse_mae_lgb / total_inverse_mae
        ensemble_weight_cb = inverse_mae_cb / total_inverse_mae
        
        y_val_pred_ensemble = (y_val_pred * ensemble_weight_xgb) + \
                              (y_val_pred_lgb * ensemble_weight_lgb) + \
                              (y_val_pred_cb * ensemble_weight_cb)
        val_mae_ensemble = mean_absolute_error(y_val_orig, y_val_pred_ensemble)
        
        # 记录结果
        result = {
            'description': description,
            'train_size': train_size,
            'val_size': val_size,
            'train_ratio': train_size / (train_size + val_size),
            'val_ratio': val_size / (train_size + val_size),
            'val_mae_xgb': val_mae_xgb,
            'val_mae_lgb': val_mae_lgb,
            'val_mae_cb': val_mae_cb,
            'val_mae_ensemble': val_mae_ensemble
        }
        results.append(result)
        
        print(f"\n结果:")
        print(f"  XGBoost MAE: {val_mae_xgb:.2f}")
        print(f"  LightGBM MAE: {val_mae_lgb:.2f}")
        print(f"  CatBoost MAE: {val_mae_cb:.2f}")
        print(f"  集成 MAE: {val_mae_ensemble:.2f}")
        
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        continue

# ============================================================================
# 5. 分析结果并找到最佳配置
# ============================================================================
print("\n" + "=" * 80)
print("测试结果总结")
print("=" * 80)

if not results:
    print("❌ 没有成功完成任何测试")
    exit(1)

# 转换为DataFrame便于分析
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('val_mae_ensemble')

print("\n所有测试结果（按集成MAE排序）:")
print("-" * 80)
print(f"{'描述':<15} {'训练集':<10} {'验证集':<10} {'训练比例':<10} {'XGBoost':<10} {'LightGBM':<10} {'CatBoost':<10} {'集成MAE':<10}")
print("-" * 80)
for _, row in results_df.iterrows():
    print(f"{row['description']:<15} {int(row['train_size']):<10} {int(row['val_size']):<10} "
          f"{row['train_ratio']*100:>6.1f}%   {row['val_mae_xgb']:>8.2f}   {row['val_mae_lgb']:>8.2f}   "
          f"{row['val_mae_cb']:>8.2f}   {row['val_mae_ensemble']:>8.2f}")

# 找到最佳配置
best_result = results_df.iloc[0]
print("\n" + "=" * 80)
print("最佳配置（集成MAE最小）:")
print("=" * 80)
print(f"  描述: {best_result['description']}")
print(f"  训练集大小: {int(best_result['train_size'])}")
print(f"  验证集大小: {int(best_result['val_size'])}")
print(f"  训练比例: {best_result['train_ratio']*100:.1f}%")
print(f"  验证比例: {best_result['val_ratio']*100:.1f}%")
print(f"\n  验证集MAE:")
print(f"    XGBoost: {best_result['val_mae_xgb']:.2f}")
print(f"    LightGBM: {best_result['val_mae_lgb']:.2f}")
print(f"    CatBoost: {best_result['val_mae_cb']:.2f}")
print(f"    集成模型: {best_result['val_mae_ensemble']:.2f} ⭐")

# 与当前配置对比
current_config = results_df[results_df['description'] == '85/15 (当前)']
if not current_config.empty:
    current_mae = current_config.iloc[0]['val_mae_ensemble']
    improvement = ((current_mae - best_result['val_mae_ensemble']) / current_mae) * 100
    print(f"\n  与当前配置 (85/15) 对比:")
    print(f"    当前MAE: {current_mae:.2f}")
    print(f"    最佳MAE: {best_result['val_mae_ensemble']:.2f}")
    print(f"    改进: {improvement:.2f}%")

# 保存结果到CSV
output_file = 'train_val_split_test_results.csv'
results_df.to_csv(output_file, index=False)
print(f"\n  结果已保存到: {output_file}")

# 生成代码建议
print("\n" + "=" * 80)
print("建议的代码更新:")
print("=" * 80)
print(f"在 xgboost_model.py 中更新以下参数:")
print(f"  TRAIN_SIZE = {int(best_result['train_size'])}")
print(f"  VAL_SIZE = {int(best_result['val_size'])}")
print("=" * 80)

