# Goal: 优化 xgboost_model.py，将MEA降低

# 请选择一下下一步优化方向进行模型优化，将MEA至少降低10%
交叉验证：使用K折交叉验证训练更稳健的模型
特征选择：基于重要性筛选特征
超参数调优：使用Optuna或GridSearch进行系统调优
模型多样性：尝试LightGBM、CatBoost等不同算法
时间序列特征：如果数据有时间顺序，可添加时间相关特征


TODO
- 运行Optuna超参数调优（XGBoost: 50次试验，LightGBM: 30次，CatBoost: 30次）
- 基于特征重要性进行特征选择
- 使用K折交叉验证训练最终模型
- 多模型集成（XGBoost + LightGBM + CatBoost）
- 评估集成模型性能，确保MAE降低至少10%
- 生成预测结果和优化报告


进一步优化建议
增加 Optuna 试验次数（当前 20/15/15，可增加到 50/30/30）
尝试 Stacking 方法（元模型融合）
更精细的特征工程
使用 K 折交叉验证训练更稳健的模型
