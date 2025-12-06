# load_models_example.py
# 使用保存的模型进行快速预测

import pandas as pd
import numpy as np
import pickle
import os
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
from sklearn.linear_model import Ridge

# ============================================================================
# 配置
# ============================================================================
# 选择要加载的模型目录
# 选项1: 使用最新模型
model_dir = 'saved_models_latest' if os.path.exists('saved_models_latest') else None

# 选项2: 手动指定模型目录
# model_dir = 'saved_models_20251205_143022'  # 替换为实际的目录名

# 如果未找到，列出可用的模型目录
if model_dir is None or not os.path.exists(model_dir):
    print("可用的模型目录:")
    model_dirs = [d for d in os.listdir('.') if d.startswith('saved_models_') and os.path.isdir(d)]
    for i, d in enumerate(model_dirs, 1):
        print(f"  {i}. {d}")
    
    if model_dirs:
        # 使用最新的目录
        model_dir = sorted(model_dirs)[-1]
        print(f"\n使用最新模型: {model_dir}")
    else:
        print("\n❌ 未找到保存的模型!")
        print("请先运行 xgboost_model.py 并保存模型")
        exit(1)

# ============================================================================
# 1. 加载模型和配置
# ============================================================================
print("=" * 80)
print("加载保存的模型...")
print("=" * 80)
print(f"模型目录: {model_dir}")

# 加载配置
config_path = os.path.join(model_dir, 'model_config.pkl')
if not os.path.exists(config_path):
    print(f"❌ 配置文件不存在: {config_path}")
    exit(1)

with open(config_path, 'rb') as f:
    config = pickle.load(f)

selected_features = config['selected_features']
ensemble_weight_xgb = config['ensemble_weight_xgb']
ensemble_weight_lgb = config['ensemble_weight_lgb']
ensemble_weight_cb = config['ensemble_weight_cb']
use_stacking = config['use_stacking']

print(f"\n模型信息:")
print(f"  - 特征数: {len(selected_features)}")
print(f"  - 使用Stacking: {use_stacking}")
print(f"  - XGBoost验证集MAE: {config.get('val_mae_xgb', 'N/A')}")
print(f"  - LightGBM验证集MAE: {config.get('val_mae_lgb', 'N/A')}")
print(f"  - CatBoost验证集MAE: {config.get('val_mae_cb', 'N/A')}")
print(f"  - 最终验证集MAE: {config.get('final_mae', 'N/A')}")

# 加载XGBoost模型
xgb_model_path = os.path.join(model_dir, 'xgb_model.json')
xgb_model = xgb.Booster()
xgb_model.load_model(xgb_model_path)
print(f"\n  ✓ XGBoost模型已加载")

# 加载LightGBM模型
lgb_model_path = os.path.join(model_dir, 'lgb_model.txt')
lgb_model = lgb.Booster(model_file=lgb_model_path)
print(f"  ✓ LightGBM模型已加载")

# 加载CatBoost模型
cb_model_path = os.path.join(model_dir, 'cb_model.cbm')
cb_model = cb.CatBoostRegressor()
cb_model.load_model(cb_model_path)
print(f"  ✓ CatBoost模型已加载")

# 加载Stacking元模型（如果使用）
if use_stacking:
    meta_model_path = os.path.join(model_dir, 'meta_model.pkl')
    if os.path.exists(meta_model_path):
        with open(meta_model_path, 'rb') as f:
            meta_model = pickle.load(f)
        print(f"  ✓ Stacking元模型已加载")
    else:
        print(f"  ⚠ Stacking元模型文件不存在，将使用加权集成")
        use_stacking = False

print("\n" + "=" * 80)

# ============================================================================
# 2. 读取测试数据
# ============================================================================
print("\n读取测试数据...")
test_file = 'data/used_car_testB_20200421.csv'
if not os.path.exists(test_file):
    print(f"❌ 测试文件不存在: {test_file}")
    exit(1)

test_df = pd.read_csv(test_file, sep=' ')
test_sale_ids = test_df['SaleID'].copy()
print(f"  ✓ 测试数据已加载: {test_df.shape}")

# ============================================================================
# 3. 数据预处理
# ============================================================================
print("\n数据预处理...")
print("⚠️  注意: 这里需要复制 xgboost_model.py 中的完整预处理代码")
print("    为了简化，这里假设 X_test 已经预处理完成")
print("    实际使用时，请确保预处理与训练时完全一致")

# TODO: 在这里添加完整的预处理代码
# 包括：
# - 移除无用特征
# - 处理缺失值
# - 特征工程
# - 特征选择
# - 等等...

# 临时示例（需要替换为完整预处理）
X_test = test_df.copy()  # 这需要替换为完整的预处理

# 确保特征一致
for col in selected_features:
    if col not in X_test.columns:
        X_test[col] = 0

X_test = X_test[selected_features]
print(f"  ✓ 预处理完成，特征数: {X_test.shape[1]}")

# ============================================================================
# 4. 进行预测
# ============================================================================
print("\n生成预测...")

# XGBoost预测
dtest = xgb.DMatrix(X_test)
y_test_pred_xgb_log = xgb_model.predict(dtest)
y_test_pred_xgb = np.expm1(y_test_pred_xgb_log)

# LightGBM预测
y_test_pred_lgb_log = lgb_model.predict(X_test.values)
y_test_pred_lgb = np.expm1(y_test_pred_lgb_log)

# CatBoost预测
y_test_pred_cb_log = cb_model.predict(X_test)
y_test_pred_cb = np.expm1(y_test_pred_cb_log)

# 集成预测
if use_stacking:
    # Stacking预测
    meta_features = np.column_stack([
        y_test_pred_xgb,
        y_test_pred_lgb,
        y_test_pred_cb
    ])
    y_test_pred = meta_model.predict(meta_features)
    method = "Stacking"
else:
    # 加权集成预测
    y_test_pred = (y_test_pred_xgb * ensemble_weight_xgb) + \
                  (y_test_pred_lgb * ensemble_weight_lgb) + \
                  (y_test_pred_cb * ensemble_weight_cb)
    method = "加权集成"

# 确保非负
y_test_pred = np.maximum(y_test_pred, 0)

print(f"  ✓ 预测完成 (方法: {method})")
print(f"\n预测统计:")
print(f"  - 最小值: {y_test_pred.min():.2f}")
print(f"  - 最大值: {y_test_pred.max():.2f}")
print(f"  - 均值: {y_test_pred.mean():.2f}")
print(f"  - 中位数: {np.median(y_test_pred):.2f}")

# ============================================================================
# 5. 保存预测结果
# ============================================================================
print("\n保存预测结果...")
result_df = pd.DataFrame({
    'SaleID': test_sale_ids,
    'price': y_test_pred.round().astype(int)
})

output_file = 'predictions_from_saved_models.csv'
result_df.to_csv(output_file, index=False, sep=',')
print(f"  ✓ 预测结果已保存到: {output_file}")
print(f"  ✓ 结果形状: {result_df.shape}")

print("\n" + "=" * 80)
print("完成!")
print("=" * 80)
print(f"\n使用模型: {model_dir}")
print(f"预测方法: {method}")
print(f"输出文件: {output_file}")
print("=" * 80)

