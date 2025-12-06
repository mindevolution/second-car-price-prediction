# 模型保存和加载指南

**目的:** 保存训练好的模型，避免每次重新训练  
**适用文件:** xgboost_model.py

---

## 📦 需要保存的模型

训练完成后，需要保存以下模型：

1. **XGBoost模型** (`xgb_final`)
2. **LightGBM模型** (`lgb_final`)
3. **CatBoost模型** (`cb_final`)
4. **Stacking元模型** (`meta_model`) - 如果使用Stacking
5. **特征列表** (`selected_features`) - 用于确保测试集特征一致
6. **Optuna最佳参数** (`best_xgb_params`, `best_lgb_params`, `best_cb_params`)
7. **集成权重** (`ensemble_weight_xgb`, `ensemble_weight_lgb`, `ensemble_weight_cb`)

---

## 💾 方法1: 在现有代码中添加保存功能（推荐）

### **步骤1: 在脚本末尾添加保存代码**

在 `xgboost_model.py` 的最后（`print("=" * 80)` 之后），添加以下代码：

```python
# ============================================================================
# 14. 保存训练好的模型
# ============================================================================
print("\n14. 保存训练好的模型...")
print("=" * 80)

import pickle
import os

# 创建模型保存目录
model_dir = 'saved_models'
os.makedirs(model_dir, exist_ok=True)

# 保存XGBoost模型
xgb_model_path = os.path.join(model_dir, 'xgb_model.json')
xgb_final.save_model(xgb_model_path)
print(f"  ✓ XGBoost模型已保存: {xgb_model_path}")

# 保存LightGBM模型
lgb_model_path = os.path.join(model_dir, 'lgb_model.txt')
lgb_final.booster_.save_model(lgb_model_path)
print(f"  ✓ LightGBM模型已保存: {lgb_model_path}")

# 保存CatBoost模型
cb_model_path = os.path.join(model_dir, 'cb_model.cbm')
cb_final.save_model(cb_model_path)
print(f"  ✓ CatBoost模型已保存: {cb_model_path}")

# 保存Stacking元模型（如果使用）
if use_stacking:
    meta_model_path = os.path.join(model_dir, 'meta_model.pkl')
    with open(meta_model_path, 'wb') as f:
        pickle.dump(meta_model, f)
    print(f"  ✓ Stacking元模型已保存: {meta_model_path}")

# 保存特征列表和配置
config_path = os.path.join(model_dir, 'model_config.pkl')
config = {
    'selected_features': selected_features,
    'best_xgb_params': best_xgb_params,
    'best_lgb_params': best_lgb_params,
    'best_cb_params': best_cb_params,
    'ensemble_weight_xgb': ensemble_weight_xgb,
    'ensemble_weight_lgb': ensemble_weight_lgb,
    'ensemble_weight_cb': ensemble_weight_cb,
    'use_stacking': use_stacking,
    'best_iteration_xgb': best_iteration,
    'best_iteration_lgb': lgb_model.best_iteration_ if hasattr(lgb_model, 'best_iteration_') else None,
    'best_iteration_cb': cb_model.get_best_iteration() if hasattr(cb_model, 'get_best_iteration') else None,
    'val_mae_xgb': val_mae,
    'val_mae_lgb': val_mae_lgb,
    'val_mae_cb': val_mae_cb,
    'val_mae_ensemble': val_mae_ensemble,
    'val_mae_stacking': val_mae_stacking if use_stacking else None,
    'final_mae': final_mae
}

with open(config_path, 'wb') as f:
    pickle.dump(config, f)
print(f"  ✓ 模型配置已保存: {config_path}")

print(f"\n所有模型已保存到目录: {model_dir}/")
print("=" * 80)
```

---

## 🔄 方法2: 创建独立的保存脚本

创建一个新文件 `save_models.py`，在训练完成后运行：

```python
# save_models.py
# 在 xgboost_model.py 运行完成后执行此脚本

import pickle
import os
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
from sklearn.linear_model import Ridge

# 注意：需要先运行 xgboost_model.py 生成模型
# 然后修改此脚本，将模型变量赋值

# 假设模型已经训练完成，从 xgboost_model.py 中获取变量
# 你需要手动复制这些变量，或者使用 exec() 执行主脚本

print("保存模型...")
model_dir = 'saved_models'
os.makedirs(model_dir, exist_ok=True)

# 这里需要从 xgboost_model.py 中获取模型对象
# 建议使用方法1，直接在 xgboost_model.py 中添加保存代码
```

---

## 📥 加载和使用保存的模型

创建新文件 `load_and_predict.py`：

```python
# load_and_predict.py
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
# 1. 加载模型和配置
# ============================================================================
print("加载保存的模型...")
model_dir = 'saved_models'

# 加载配置
config_path = os.path.join(model_dir, 'model_config.pkl')
with open(config_path, 'rb') as f:
    config = pickle.load(f)

selected_features = config['selected_features']
best_xgb_params = config['best_xgb_params']
best_lgb_params = config['best_lgb_params']
best_cb_params = config['best_cb_params']
ensemble_weight_xgb = config['ensemble_weight_xgb']
ensemble_weight_lgb = config['ensemble_weight_lgb']
ensemble_weight_cb = config['ensemble_weight_cb']
use_stacking = config['use_stacking']

print(f"  ✓ 配置已加载")
print(f"  - 特征数: {len(selected_features)}")
print(f"  - 使用Stacking: {use_stacking}")

# 加载XGBoost模型
xgb_model_path = os.path.join(model_dir, 'xgb_model.json')
xgb_model = xgb.Booster()
xgb_model.load_model(xgb_model_path)
print(f"  ✓ XGBoost模型已加载")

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
    with open(meta_model_path, 'rb') as f:
        meta_model = pickle.load(f)
    print(f"  ✓ Stacking元模型已加载")

# ============================================================================
# 2. 读取测试数据
# ============================================================================
print("\n读取测试数据...")
test_file = 'data/used_car_testB_20200421.csv'
test_df = pd.read_csv(test_file, sep=' ')
test_sale_ids = test_df['SaleID'].copy()

# ============================================================================
# 3. 数据预处理（与训练时相同）
# ============================================================================
print("\n数据预处理...")
# 注意：这里需要复制 xgboost_model.py 中的预处理代码
# 包括：特征工程、缺失值处理、特征选择等
# 为了简化，这里假设你已经有了预处理后的 X_test

# 你需要：
# 1. 复制 xgboost_model.py 中的预处理函数
# 2. 或者将预处理步骤也保存为函数，然后在这里调用

# 示例（需要根据实际情况修改）：
X_test = preprocess_test_data(test_df, selected_features, config)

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
else:
    # 加权集成预测
    y_test_pred = (y_test_pred_xgb * ensemble_weight_xgb) + \
                  (y_test_pred_lgb * ensemble_weight_lgb) + \
                  (y_test_pred_cb * ensemble_weight_cb)

# 确保非负
y_test_pred = np.maximum(y_test_pred, 0)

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
print(f"预测结果已保存到: {output_file}")
print(f"结果形状: {result_df.shape}")
```

---

## 🎯 完整的工作流程

### **第一次运行（训练并保存）:**
```bash
# 1. 运行训练脚本（会自动保存模型）
python3 xgboost_model.py

# 2. 检查保存的模型
ls -lh saved_models/
```

### **后续运行（快速预测）:**
```bash
# 使用保存的模型进行预测（需要先创建 load_and_predict.py）
python3 load_and_predict.py
```

---

## 📁 保存的文件结构

```
saved_models/
├── xgb_model.json          # XGBoost模型
├── lgb_model.txt           # LightGBM模型
├── cb_model.cbm            # CatBoost模型
├── meta_model.pkl          # Stacking元模型（如果使用）
└── model_config.pkl        # 模型配置和参数
```

---

## ⚠️ 重要注意事项

### **1. 特征一致性**
- 测试集必须使用与训练集**完全相同**的特征工程
- 必须使用保存的 `selected_features` 列表
- 特征顺序必须一致

### **2. 预处理一致性**
- 缺失值处理方式必须相同
- 异常值处理方式必须相同
- 特征缩放/变换必须相同

### **3. 模型版本兼容性**
- 确保加载时使用的库版本与训练时相同
- XGBoost、LightGBM、CatBoost版本要匹配

### **4. 数据格式**
- 测试数据格式必须与训练数据格式相同
- 列名必须一致

---

## 🔧 简化方案：保存预处理函数

为了更方便地使用保存的模型，建议：

1. **将预处理代码提取为函数**
2. **保存预处理参数**（如缺失值填充值、分位数等）
3. **创建统一的预处理函数**

示例：

```python
# 在 xgboost_model.py 中
def preprocess_data(df, is_test=False, preprocess_params=None):
    """
    统一的数据预处理函数
    
    Args:
        df: 输入DataFrame
        is_test: 是否为测试集
        preprocess_params: 预处理参数（从训练集计算）
    """
    # 预处理逻辑...
    return X_processed

# 保存预处理参数
preprocess_params = {
    'mean_power': X[X['power'] >= 0]['power'].mean(),
    'kilometer_q1': X['kilometer'].quantile(0.01),
    'kilometer_q99': X['kilometer'].quantile(0.99),
    # ... 其他参数
}

# 保存到config
config['preprocess_params'] = preprocess_params
```

---

## 📊 性能对比

### **重新训练:**
- 时间: 40-60分钟
- 包括: Optuna优化 + 模型训练 + 预测

### **使用保存的模型:**
- 时间: 2-5分钟
- 包括: 加载模型 + 数据预处理 + 预测
- **速度提升: 10-20倍** ⚡

---

## 🚀 快速开始

### **步骤1: 添加保存代码**
在 `xgboost_model.py` 末尾添加方法1中的保存代码

### **步骤2: 运行一次完整训练**
```bash
python3 xgboost_model.py
```

### **步骤3: 验证保存的模型**
```bash
ls -lh saved_models/
```

### **步骤4: 创建加载脚本**
创建 `load_and_predict.py`（参考上面的示例）

### **步骤5: 使用保存的模型**
```bash
python3 load_and_predict.py
```

---

## 💡 额外建议

1. **版本控制**: 在模型文件名中包含日期或版本号
   ```python
   model_dir = f'saved_models_v{datetime.now().strftime("%Y%m%d")}'
   ```

2. **模型验证**: 加载后在小样本上验证预测是否一致
   ```python
   # 验证预测一致性
   sample_pred_old = original_model.predict(sample_data)
   sample_pred_new = loaded_model.predict(sample_data)
   assert np.allclose(sample_pred_old, sample_pred_new)
   ```

3. **定期更新**: 当数据分布变化时，重新训练模型

4. **备份模型**: 定期备份 `saved_models/` 目录

---

**最后更新:** 2025-12-05  
**状态:** ✅ 可以使用


