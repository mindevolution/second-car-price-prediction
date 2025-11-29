import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("Learning Rate 调优 - 寻找最小MAE")
print("=" * 80)

# 读取数据
train_file = 'data/used_car_train_20200313.csv'
df = pd.read_csv(train_file, sep=' ')

# 数据预处理（简化版，只做必要的处理）
X = df.drop(['SaleID', 'price'], axis=1)
y = df['price'].copy()

# 处理特殊值
if 'notRepairedDamage' in X.columns:
    X['notRepairedDamage'] = X['notRepairedDamage'].replace('-', np.nan)
    X['notRepairedDamage'] = pd.to_numeric(X['notRepairedDamage'], errors='coerce')

# 填充缺失值
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
for col in numeric_cols:
    if X[col].isnull().sum() > 0:
        X[col].fillna(X[col].median(), inplace=True)

categorical_cols = ['bodyType', 'fuelType', 'gearbox']
for col in categorical_cols:
    if col in X.columns and X[col].isnull().sum() > 0:
        mode_val = X[col].mode()[0] if len(X[col].mode()) > 0 else 0
        X[col].fillna(mode_val, inplace=True)

for col in X.columns:
    if X[col].dtype == 'object':
        X[col] = pd.to_numeric(X[col], errors='coerce')
        X[col].fillna(0, inplace=True)

# 目标变量变换
y_log = np.log1p(y)

# 划分训练集和验证集 (85/15)
train_size = 127500
val_size = 22500
X_train, X_val, y_train_log, y_val_log = train_test_split(
    X, y_log, train_size=train_size, test_size=val_size, random_state=42, shuffle=True
)
y_train_orig = np.expm1(y_train_log)
y_val_orig = np.expm1(y_val_log)

dtrain = xgb.DMatrix(X_train, label=y_train_log)
dval = xgb.DMatrix(X_val, label=y_val_log)

# 测试不同的learning_rate值
learning_rates = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1]
results = []

print("\n测试不同的 learning_rate 值...")
print("=" * 80)

for lr in learning_rates:
    print(f"\n测试 learning_rate = {lr}...")
    
    params = {
        'objective': 'reg:absoluteerror',
        'max_depth': 6,
        'learning_rate': lr,
        'subsample': 0.9,
        'colsample_bytree': 0.9,
        'colsample_bylevel': 0.9,
        'min_child_weight': 8,
        'gamma': 0.2,
        'reg_alpha': 0.3,
        'reg_lambda': 3,
        'random_state': 42,
        'eval_metric': 'mae',
        'tree_method': 'hist',
        'max_bin': 512
    }
    
    evals_result = {}
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=2500,
        evals=[(dtrain, 'train'), (dval, 'validation')],
        early_stopping_rounds=150,
        evals_result=evals_result,
        verbose_eval=False
    )
    
    # 评估验证集MAE
    y_val_pred_log = model.predict(dval)
    y_val_pred = np.expm1(y_val_pred_log)
    val_mae = mean_absolute_error(y_val_orig, y_val_pred)
    
    best_iter = model.best_iteration if hasattr(model, 'best_iteration') else 2500
    results.append({
        'learning_rate': lr,
        'val_mae': val_mae,
        'best_iteration': best_iter
    })
    
    print(f"  learning_rate={lr}: 验证集MAE={val_mae:.2f}, 最佳迭代={best_iter}")

# 找到最佳learning_rate
results_df = pd.DataFrame(results)
best_lr = results_df.loc[results_df['val_mae'].idxmin()]
best_mae = best_lr['val_mae']
best_lr_value = best_lr['learning_rate']

print("\n" + "=" * 80)
print("调优结果")
print("=" * 80)
print("\n所有结果:")
print(results_df.to_string(index=False))
print(f"\n最佳 learning_rate: {best_lr_value}")
print(f"最佳验证集 MAE: {best_mae:.2f}")
print("=" * 80)

