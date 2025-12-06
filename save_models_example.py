# save_models_example.py
# 在 xgboost_model.py 运行完成后，手动执行此脚本保存模型
# 或者将以下代码添加到 xgboost_model.py 的末尾

"""
使用方法：
1. 运行 xgboost_model.py 完成训练
2. 在 Python 交互环境中执行：
   exec(open('save_models_example.py').read())
   
   或者
   
3. 将以下代码复制到 xgboost_model.py 末尾
"""

import pickle
import os
from datetime import datetime

# 创建模型保存目录（带时间戳）
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
model_dir = f'saved_models_{timestamp}'
os.makedirs(model_dir, exist_ok=True)

print("=" * 80)
print("保存训练好的模型...")
print("=" * 80)
print(f"保存目录: {model_dir}")

# 注意：以下变量需要在 xgboost_model.py 运行后存在
# 如果单独运行此脚本，需要先运行 xgboost_model.py

try:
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
    if 'use_stacking' in locals() and use_stacking:
        meta_model_path = os.path.join(model_dir, 'meta_model.pkl')
        with open(meta_model_path, 'wb') as f:
            pickle.dump(meta_model, f)
        print(f"  ✓ Stacking元模型已保存: {meta_model_path}")
    
    # 保存模型配置
    config_path = os.path.join(model_dir, 'model_config.pkl')
    config = {
        'selected_features': selected_features,
        'best_xgb_params': best_xgb_params if 'best_xgb_params' in locals() else None,
        'best_lgb_params': best_lgb_params if 'best_lgb_params' in locals() else None,
        'best_cb_params': best_cb_params if 'best_cb_params' in locals() else None,
        'ensemble_weight_xgb': ensemble_weight_xgb,
        'ensemble_weight_lgb': ensemble_weight_lgb,
        'ensemble_weight_cb': ensemble_weight_cb,
        'use_stacking': use_stacking if 'use_stacking' in locals() else False,
        'best_iteration_xgb': best_iteration,
        'best_iteration_lgb': lgb_model.best_iteration_ if hasattr(lgb_model, 'best_iteration_') else None,
        'best_iteration_cb': cb_model.get_best_iteration() if hasattr(cb_model, 'get_best_iteration') else None,
        'val_mae_xgb': val_mae,
        'val_mae_lgb': val_mae_lgb,
        'val_mae_cb': val_mae_cb,
        'val_mae_ensemble': val_mae_ensemble,
        'val_mae_stacking': val_mae_stacking if 'val_mae_stacking' in locals() else None,
        'final_mae': final_mae if 'final_mae' in locals() else val_mae_ensemble,
        'timestamp': timestamp
    }
    
    with open(config_path, 'wb') as f:
        pickle.dump(config, f)
    print(f"  ✓ 模型配置已保存: {config_path}")
    
    # 创建符号链接到最新模型（可选）
    latest_link = 'saved_models_latest'
    if os.path.exists(latest_link):
        os.remove(latest_link)
    os.symlink(model_dir, latest_link)
    print(f"  ✓ 创建最新模型链接: {latest_link} -> {model_dir}")
    
    print("\n" + "=" * 80)
    print("所有模型已成功保存!")
    print("=" * 80)
    print(f"\n保存的文件:")
    print(f"  - XGBoost: {xgb_model_path}")
    print(f"  - LightGBM: {lgb_model_path}")
    print(f"  - CatBoost: {cb_model_path}")
    if 'use_stacking' in locals() and use_stacking:
        print(f"  - Stacking: {meta_model_path}")
    print(f"  - 配置: {config_path}")
    print(f"\n模型目录: {model_dir}")
    print("=" * 80)
    
except NameError as e:
    print(f"\n❌ 错误: 变量未定义 - {e}")
    print("\n请确保:")
    print("  1. 已经运行了 xgboost_model.py")
    print("  2. 在同一个 Python 会话中执行此脚本")
    print("  3. 或者将代码添加到 xgboost_model.py 末尾")
except Exception as e:
    print(f"\n❌ 保存失败: {e}")
    import traceback
    traceback.print_exc()

