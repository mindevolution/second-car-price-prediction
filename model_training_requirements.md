# 你是一个数据分析专家，可以选择以下不同的数据模型进行数据建模和预测，也可以组合使用各种模型

模型选择 y = f(x) 
- 选择决策树
- 随机森林 RF
- XGBoost
- 朴素贝叶斯
- SVM
_ 线性回归

## 训练数据
- **Training data** data/used_car_train_20200313.csv
- **Testing data** data/used_car_testB_20200421.csv


## 测试结果

# 训练步骤
1. 数据加载，使用13万条数据作为训练数据集，2万数据作为验证集
2. 使用探索性数据分析 （EDA）
3. 选择合适的模型或者模型组合
4. 测试不同的方案看谁的MEAE最小
5. 模型预测
6. 使用训练集used_car_testB_20200421.csv进行预测得到price，写入到results.csv，表头是SaleID, price
7. 记录每个模型的使用方案和模型的运行概况，记录MAE历史记录

15万数据，13万做训练，2万做验证(MAE)