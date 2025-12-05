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


Gemini 2.5 Pro
1. Automated Hyperparameter Tuning
The current parameters for XGBoost, LightGBM, and CatBoost are manually set. While they are reasonable, they are likely not perfectly optimized for your specific dataset and feature set.
Suggestion: Implement automated hyperparameter tuning using a library like Optuna or Hyperopt. These tools can efficiently search through a wide range of parameter combinations for each of the three models to find the optimal settings, which often leads to a significant reduction in MAE.
2. More Advanced Ensembling Strategies
The script currently uses a fixed weighted average (60%, 20%, 20%). This can be improved.
Dynamic Weighting: Instead of fixed weights, you could calculate them dynamically based on each model's performance on the validation set. A simple and effective method is to assign weights that are inversely proportional to each model's MAE. This ensures that the best-performing models have the most influence on the final prediction.
Stacking: A more powerful technique is stacking. You would first train your base models (XGBoost, LightGBM, CatBoost). Then, you use their predictions on the validation set as input features to train a second-level "meta-model" (e.g., a simple Ridge or Lasso regression). This allows the meta-model to learn the optimal way to combine the base model predictions.
3. Feature Selection
The script currently uses all the engineered features. It's possible that some of these features are not very informative or are redundant, which can add noise and slightly degrade performance.
Suggestion: After training an initial model (like your XGBoost model), you can analyze its feature importance scores. You could then implement a feature selection step to keep only the most impactful features (e.g., the top 80% or features above a certain importance threshold) and retrain your models on this refined feature set. This can sometimes improve accuracy and reduce model complexity.
4. K-Fold Cross-Validation
The model's performance is currently evaluated on a single, fixed train-validation split. This result might be slightly biased by the specific way the data was split.
Suggestion: Use K-Fold Cross-Validation for a more robust evaluation and training process. By training and evaluating the model on multiple different "folds" of the data and averaging the results, you get a more reliable estimate of its true performance. The final test set predictions can be made by averaging the predictions from the models trained on each fold.
5. Advanced Feature Engineering
While the current feature engineering is quite good, you could explore a few more advanced techniques.
Statistical Features: Create more statistical features based on categorical variables. For example, for each brand, you could calculate the mean, median, and std of power or car_age_years.
Frequency and Target Encoding: For categorical features, you could encode them based on their frequency (how often they appear) or, carefully, based on the average price associated with them (target encoding).
Implementing one or more of these suggestions, especially hyperparameter tuning and a more dynamic ensembling strategy, would be a strong next step toward further lowering the MAE.