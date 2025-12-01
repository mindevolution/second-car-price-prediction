import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import optuna
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("XGBoost 模型快速优化版本 - 目标：降低MAE至少10%")
print("=" * 80)
print("\n优化策略:")
print("  1. Optuna超参数自动调优（快速版：减少试验次数）")
print("  2. 基于重要性的特征选择")
print("  3. 多模型集成 (XGBoost + LightGBM + CatBoost)")
print("=" * 80)

# ============================================================================
# 1. 数据加载和预处理（复用之前的预处理函数）
# ============================================================================
print("\n1. 数据加载和预处理...")
print("=" * 80)

train_file = 'data/used_car_train_20200313.csv'
test_file = 'data/used_car_testB_20200421.csv'

train_df = pd.read_csv(train_file, sep=' ')
print(f"训练数据形状: {train_df.shape}")

def preprocess_data(df, X_train_ref=None, fit_mode=True):
    X = df.drop(['SaleID', 'price'], axis=1, errors='ignore')
    
    if 'notRepairedDamage' in X.columns:
        X['notRepairedDamage'] = X['notRepairedDamage'].replace('-', np.nan)
        X['notRepairedDamage'] = pd.to_numeric(X['notRepairedDamage'], errors='coerce')
    
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if X[col].isnull().sum() > 0:
            fill_val = X[col].mean() if fit_mode else X_train_ref[col].mean()
            X[col].fillna(fill_val, inplace=True)
    
    categorical_cols = ['bodyType', 'fuelType', 'gearbox', 'notRepairedDamage']
    for col in categorical_cols:
        if col in X.columns and X[col].isnull().sum() > 0:
            if fit_mode:
                mode_val = X[col].mode()[0] if len(X[col].mode()) > 0 else 0
            else:
                mode_val = X_train_ref[col].mode()[0] if len(X_train_ref[col].mode()) > 0 else 0
            X[col].fillna(mode_val, inplace=True)
    
    if 'power' in X.columns:
        if fit_mode:
            q01, q99 = X['power'].quantile([0.01, 0.99])
            extreme = (X['power'] < q01) | (X['power'] > q99)
            if extreme.sum() > 0:
                mean_power = X[(X['power'] >= q01) & (X['power'] <= q99)]['power'].mean()
                X.loc[extreme, 'power'] = mean_power
        else:
            q01, q99 = X_train_ref['power'].quantile([0.01, 0.99])
            X['power'] = X['power'].clip(lower=q01, upper=q99)
    
    if 'kilometer' in X.columns:
        if fit_mode:
            q01, q99 = X['kilometer'].quantile([0.01, 0.99])
            X['kilometer'] = X['kilometer'].clip(lower=q01, upper=q99)
        else:
            q01, q99 = X_train_ref['kilometer'].quantile([0.01, 0.99])
            X['kilometer'] = X['kilometer'].clip(lower=q01, upper=q99)
    
    # 特征工程
    if 'regDate' in X.columns:
        X['regDate_parsed'] = pd.to_datetime(X['regDate'].astype(str), format='%Y%m%d', errors='coerce')
        reference_date = pd.Timestamp('2016-03-01')
        X['car_age_days'] = (reference_date - X['regDate_parsed']).dt.days
        X['car_age_years'] = X['car_age_days'] / 365.25
        X.drop('regDate_parsed', axis=1, inplace=True, errors='ignore')
    
    if 'creatDate' in X.columns:
        X['creatDate_parsed'] = pd.to_datetime(X['creatDate'].astype(str), format='%Y%m%d', errors='coerce')
        X['creat_year'] = X['creatDate_parsed'].dt.year
        X['creat_month'] = X['creatDate_parsed'].dt.month
        X.drop('creatDate_parsed', axis=1, inplace=True, errors='ignore')
    
    if 'power' in X.columns and 'kilometer' in X.columns:
        X['power_per_km'] = X['power'] / (X['kilometer'] + 1)
    
    if 'power' in X.columns and 'car_age_years' in X.columns:
        X['power_age_ratio'] = X['power'] / (X['car_age_years'] + 0.1)
    
    if 'kilometer' in X.columns and 'car_age_years' in X.columns:
        X['km_per_year'] = X['kilometer'] / (X['car_age_years'] + 0.1)
    
    if 'brand' in X.columns and 'model' in X.columns:
        X['brand_model'] = X['brand'] * X['model']
    
    if all(col in X.columns for col in ['v_12', 'v_8', 'v_0']):
        X['v_high_corr'] = X['v_12'] * 0.4 + X['v_8'] * 0.35 + X['v_0'] * 0.25
    
    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = pd.to_numeric(X[col], errors='coerce')
            X[col].fillna(0, inplace=True)
    
    X = X.fillna(0)
    X = X.replace([np.inf, -np.inf], 0)
    
    return X

X = preprocess_data(train_df, fit_mode=True)
y = train_df['price'].copy()
y_log = np.log1p(y)

print(f"特征数量: {X.shape[1]}")
print(f"样本数量: {X.shape[0]}")

# ============================================================================
# 2. 划分训练集和验证集
# ============================================================================
print("\n2. 划分训练集和验证集...")
print("=" * 80)

train_size = 130000
val_size = 20000

X_train, X_val, y_train_log, y_val_log = train_test_split(
    X, y_log, train_size=train_size, test_size=val_size, random_state=42, shuffle=True
)

y_train_orig = np.expm1(y_train_log)
y_val_orig = np.expm1(y_val_log)

print(f"训练集: {X_train.shape[0]} 条")
print(f"验证集: {X_val.shape[0]} 条")

# ============================================================================
# 3. 基线模型评估（当前最佳参数）
# ============================================================================
print("\n3. 评估基线模型（当前最佳参数）...")
print("=" * 80)

dtrain = xgb.DMatrix(X_train, label=y_train_log)
dval = xgb.DMatrix(X_val, label=y_val_log)

baseline_params = {
    'objective': 'reg:absoluteerror',
    'max_depth': 6,
    'learning_rate': 0.06,
    'subsample': 0.9,
    'colsample_bytree': 0.9,
    'colsample_bylevel': 0.9,
    'min_child_weight': 8,
    'gamma': 0.2,
    'reg_alpha': 0.3,
    'reg_lambda': 3,
    'random_state': 42,
    'eval_metric': 'mae',
    'tree_method': 'hist'
}

baseline_model = xgb.train(
    baseline_params,
    dtrain,
    num_boost_round=2000,
    evals=[(dval, 'val')],
    early_stopping_rounds=100,
    verbose_eval=False
)

baseline_pred = np.expm1(baseline_model.predict(dval))
baseline_mae = mean_absolute_error(y_val_orig, baseline_pred)
print(f"基线模型验证集MAE: {baseline_mae:.2f}")

# ============================================================================
# 4. Optuna超参数调优（快速版：减少试验次数）
# ============================================================================
print("\n4. Optuna超参数调优（快速版）...")
print("=" * 80)

# 4.1 XGBoost调优
print("\n4.1 XGBoost调优（20次试验）...")
def objective_xgb(trial):
    params = {
        'objective': 'reg:absoluteerror',
        'max_depth': trial.suggest_int('max_depth', 4, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'subsample': trial.suggest_float('subsample', 0.7, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 3, 15),
        'gamma': trial.suggest_float('gamma', 0, 0.5),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 1),
        'reg_lambda': trial.suggest_float('reg_lambda', 1, 5),
        'random_state': 42,
        'eval_metric': 'mae',
        'tree_method': 'hist'
    }
    
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=1500,
        evals=[(dval, 'val')],
        early_stopping_rounds=100,
        verbose_eval=False
    )
    
    y_pred_log = model.predict(dval)
    y_pred = np.expm1(y_pred_log)
    mae = mean_absolute_error(y_val_orig, y_pred)
    return mae

study_xgb = optuna.create_study(direction='minimize', study_name='xgb_fast')
study_xgb.optimize(objective_xgb, n_trials=20, show_progress_bar=True)

best_params_xgb = study_xgb.best_params
best_mae_xgb = study_xgb.best_value
print(f"最佳XGBoost参数: {best_params_xgb}")
print(f"最佳XGBoost验证集MAE: {best_mae_xgb:.2f}")

# 4.2 LightGBM调优
print("\n4.2 LightGBM调优（15次试验）...")
train_data = lgb.Dataset(X_train, label=y_train_log)
val_data = lgb.Dataset(X_val, label=y_val_log, reference=train_data)

def objective_lgb(trial):
    params = {
        'objective': 'regression',
        'metric': 'mae',
        'boosting_type': 'gbdt',
        'num_leaves': trial.suggest_int('num_leaves', 20, 300),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.7, 1.0),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.7, 1.0),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 1),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 5),
        'random_state': 42,
        'verbosity': -1,
        'feature_pre_filter': False  # 修复LightGBM错误
    }
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1500,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)]
    )
    
    y_pred_log = model.predict(X_val, num_iteration=model.best_iteration)
    y_pred = np.expm1(y_pred_log)
    mae = mean_absolute_error(y_val_orig, y_pred)
    return mae

study_lgb = optuna.create_study(direction='minimize', study_name='lgb_fast')
study_lgb.optimize(objective_lgb, n_trials=15, show_progress_bar=True)

best_params_lgb = study_lgb.best_params
best_mae_lgb = study_lgb.best_value
print(f"最佳LightGBM参数: {best_params_lgb}")
print(f"最佳LightGBM验证集MAE: {best_mae_lgb:.2f}")

# 4.3 CatBoost调优
print("\n4.3 CatBoost调优（15次试验）...")
def objective_cb(trial):
    params = {
        'iterations': 1500,
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'depth': trial.suggest_int('depth', 4, 10),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
        'subsample': trial.suggest_float('subsample', 0.7, 1.0),
        'min_child_samples': trial.suggest_int('min_child_samples', 1, 20),
        'random_state': 42,
        'verbose': False,
        'loss_function': 'MAE',
        'eval_metric': 'MAE'
    }
    
    model = cb.CatBoostRegressor(**params)
    model.fit(
        X_train, y_train_log,
        eval_set=(X_val, y_val_log),
        early_stopping_rounds=100,
        verbose=False
    )
    
    y_pred_log = model.predict(X_val)
    y_pred = np.expm1(y_pred_log)
    mae = mean_absolute_error(y_val_orig, y_pred)
    return mae

study_cb = optuna.create_study(direction='minimize', study_name='cb_fast')
study_cb.optimize(objective_cb, n_trials=15, show_progress_bar=True)

best_params_cb = study_cb.best_params
best_mae_cb = study_cb.best_value
print(f"最佳CatBoost参数: {best_params_cb}")
print(f"最佳CatBoost验证集MAE: {best_mae_cb:.2f}")

# ============================================================================
# 5. 特征选择
# ============================================================================
print("\n5. 特征选择（基于重要性）...")
print("=" * 80)

xgb_params_final = {
    'objective': 'reg:absoluteerror',
    'eval_metric': 'mae',
    'tree_method': 'hist',
    'random_state': 42,
    **best_params_xgb
}

xgb_importance = xgb.train(
    xgb_params_final,
    dtrain,
    num_boost_round=1000,
    evals=[(dval, 'val')],
    early_stopping_rounds=100,
    verbose_eval=False
)

importance_dict = xgb_importance.get_score(importance_type='weight')
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': [importance_dict.get(f'f{i}', 0) for i in range(len(X.columns))]
}).sort_values('importance', ascending=False)

# 选择前75%最重要的特征（至少保留大部分特征）
n_features_to_keep = max(int(len(X.columns) * 0.75), len(X.columns) - 5)  # 至少保留75%，但至少保留大部分
selected_features = feature_importance.head(n_features_to_keep)['feature'].tolist()

# 如果选择的特征太少，使用所有特征
if len(selected_features) < 10:
    print("警告：选择的特征太少，使用所有特征")
    selected_features = X.columns.tolist()

print(f"原始特征数: {len(X.columns)}")
print(f"选择特征数: {len(selected_features)}")
print(f"特征保留率: {len(selected_features)/len(X.columns)*100:.1f}%")
print(f"\nTop 10重要特征:")
print(feature_importance.head(10)[['feature', 'importance']].to_string(index=False))

X_train_selected = X_train[selected_features]
X_val_selected = X_val[selected_features]

# ============================================================================
# 6. 使用最佳参数训练最终模型
# ============================================================================
print("\n6. 训练最终模型...")
print("=" * 80)

# XGBoost
dtrain_selected = xgb.DMatrix(X_train_selected, label=y_train_log)
dval_selected = xgb.DMatrix(X_val_selected, label=y_val_log)

xgb_final = xgb.train(
    {**xgb_params_final, **best_params_xgb},
    dtrain_selected,
    num_boost_round=2000,
    evals=[(dval_selected, 'val')],
    early_stopping_rounds=100,
    verbose_eval=False
)
val_pred_xgb = np.expm1(xgb_final.predict(dval_selected))
val_mae_xgb = mean_absolute_error(y_val_orig, val_pred_xgb)
print(f"XGBoost验证集MAE: {val_mae_xgb:.2f}")

# LightGBM
train_data_selected = lgb.Dataset(X_train_selected, label=y_train_log)
val_data_selected = lgb.Dataset(X_val_selected, label=y_val_log, reference=train_data_selected)

lgb_final = lgb.train(
    {**best_params_lgb, 'objective': 'regression', 'metric': 'mae', 'boosting_type': 'gbdt', 'random_state': 42, 'verbosity': -1, 'feature_pre_filter': False},
    train_data_selected,
    num_boost_round=2000,
    valid_sets=[val_data_selected],
    callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)]
)
val_pred_lgb = np.expm1(lgb_final.predict(X_val_selected, num_iteration=lgb_final.best_iteration))
val_mae_lgb = mean_absolute_error(y_val_orig, val_pred_lgb)
print(f"LightGBM验证集MAE: {val_mae_lgb:.2f}")

# CatBoost
cb_final = cb.CatBoostRegressor(
    iterations=2000,
    random_state=42,
    verbose=False,
    loss_function='MAE',
    eval_metric='MAE',
    **best_params_cb
)
cb_final.fit(
    X_train_selected, y_train_log,
    eval_set=(X_val_selected, y_val_log),
    early_stopping_rounds=100,
    verbose=False
)
val_pred_cb = np.expm1(cb_final.predict(X_val_selected))
val_mae_cb = mean_absolute_error(y_val_orig, val_pred_cb)
print(f"CatBoost验证集MAE: {val_mae_cb:.2f}")

# ============================================================================
# 7. 模型集成
# ============================================================================
print("\n7. 模型集成...")
print("=" * 80)

maes = {
    'XGBoost': val_mae_xgb,
    'LightGBM': val_mae_lgb,
    'CatBoost': val_mae_cb
}

weights = {}
for name, mae in maes.items():
    weights[name] = 1.0 / (mae + 1e-6)

total_weight = sum(weights.values())
weights = {k: v / total_weight for k, v in weights.items()}

print("模型权重:")
for name, weight in sorted(weights.items(), key=lambda x: x[1], reverse=True):
    print(f"  {name}: {weight:.4f} (MAE: {maes[name]:.2f})")

ensemble_pred = (
    weights['XGBoost'] * val_pred_xgb +
    weights['LightGBM'] * val_pred_lgb +
    weights['CatBoost'] * val_pred_cb
)
ensemble_mae = mean_absolute_error(y_val_orig, ensemble_pred)

print(f"\n集成模型验证集MAE: {ensemble_mae:.2f}")

# 计算改进
improvement = (baseline_mae - ensemble_mae) / baseline_mae * 100
print(f"\n相比基线模型改进: {improvement:.2f}%")
print(f"基线MAE: {baseline_mae:.2f} -> 集成MAE: {ensemble_mae:.2f}")

# ============================================================================
# 8. 预测测试集
# ============================================================================
print("\n8. 预测测试集...")
print("=" * 80)

test_df = pd.read_csv(test_file, sep=' ')
test_sale_ids = test_df['SaleID'].copy()
X_test = preprocess_data(test_df, X_train_ref=X, fit_mode=False)
X_test_selected = X_test.reindex(columns=selected_features, fill_value=0)

# 使用完整训练数据重新训练
dtrain_full = xgb.DMatrix(X_train_selected, label=y_train_log)
xgb_final_full = xgb.train(
    {**xgb_params_final, **best_params_xgb},
    dtrain_full,
    num_boost_round=2000,
    verbose_eval=False
)

train_data_full = lgb.Dataset(X_train_selected, label=y_train_log)
lgb_final_full = lgb.train(
    {**best_params_lgb, 'objective': 'regression', 'metric': 'mae', 'boosting_type': 'gbdt', 'random_state': 42, 'verbosity': -1, 'feature_pre_filter': False},
    train_data_full,
    num_boost_round=2000,
    callbacks=[lgb.log_evaluation(0)]  # 禁用日志输出
)

cb_final_full = cb.CatBoostRegressor(
    iterations=2000,
    random_state=42,
    verbose=False,
    loss_function='MAE',
    eval_metric='MAE',
    **best_params_cb
)
cb_final_full.fit(X_train_selected, y_train_log, verbose=False)

# 预测
dtest = xgb.DMatrix(X_test_selected)
test_pred_xgb = np.expm1(xgb_final_full.predict(dtest))
test_pred_lgb = np.expm1(lgb_final_full.predict(X_test_selected, num_iteration=lgb_final_full.best_iteration))
test_pred_cb = np.expm1(cb_final_full.predict(X_test_selected))

final_pred = (
    weights['XGBoost'] * test_pred_xgb +
    weights['LightGBM'] * test_pred_lgb +
    weights['CatBoost'] * test_pred_cb
)

final_pred = np.maximum(final_pred, 0)
final_pred = final_pred.round().astype(int)

result_df = pd.DataFrame({
    'SaleID': test_sale_ids,
    'price': final_pred
})

result_df.to_csv('xgboost_predictions.csv', index=False, sep=',')
print(f"预测结果已保存到: xgboost_predictions.csv")

print("\n" + "=" * 80)
print("优化完成!")
print("=" * 80)
print(f"\n总结:")
print(f"  - 基线模型MAE: {baseline_mae:.2f}")
print(f"  - 集成模型MAE: {ensemble_mae:.2f}")
print(f"  - 改进幅度: {improvement:.2f}%")
print(f"  - 预测结果: xgboost_predictions.csv")
print("=" * 80)

