import pandas as pd
import os
from datetime import datetime

# 设置pandas显示选项，显示所有列
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

# 读取训练数据的前5行
print("=" * 80)
print("训练数据 (used_car_train_20200313.csv) 前5行:")
print("=" * 80)
train_file = 'data/used_car_train_20200313.csv'
train_df = pd.read_csv(train_file, sep=' ', nrows=5)
print(train_df)
print(f"\n训练数据形状: {train_df.shape}")
print(f"训练数据列数: {len(train_df.columns)}")
print(f"训练数据列名: {list(train_df.columns)}")

print("\n" + "=" * 80)
print("测试数据前5行:")
print("=" * 80)
# 尝试用户指定的文件名，如果不存在则使用实际文件名
test_file_1 = 'data/used_car_testB_20200313.csv'
test_file_2 = 'data/used_car_testB_20200421.csv'

if os.path.exists(test_file_1):
    test_file = test_file_1
    print(f"使用文件: {test_file_1}")
elif os.path.exists(test_file_2):
    test_file = test_file_2
    print(f"使用文件: {test_file_2} (用户指定的文件不存在)")
else:
    raise FileNotFoundError(f"找不到测试文件: {test_file_1} 或 {test_file_2}")

test_df = pd.read_csv(test_file, sep=' ', nrows=5)
print(test_df)
print(f"\n测试数据形状: {test_df.shape}")
print(f"测试数据列数: {len(test_df.columns)}")
print(f"测试数据列名: {list(test_df.columns)}")

# 字段含义字典
field_meanings = {
    'SaleID': '销售ID，唯一标识符，用于标识每笔交易',
    'name': '汽车交易名称/编号，汽车编码',
    'regDate': '汽车注册日期，格式为YYYYMMDD',
    'model': '车型编码，表示汽车的型号',
    'brand': '品牌编码，表示汽车品牌',
    'bodyType': '车身类型，编码表示不同的车身类型（如轿车、SUV等）',
    'fuelType': '燃料类型，编码表示燃料类型（如汽油、柴油等）',
    'gearbox': '变速箱类型，编码表示变速箱类型（如手动、自动等）',
    'power': '汽车功率，单位为马力或千瓦',
    'kilometer': '汽车行驶里程，单位为万公里',
    'notRepairedDamage': '汽车有尚未修复的损坏，0.0表示无损坏，"-"表示未知',
    'regionCode': '看车地区编码，表示看车所在地区的编码',
    'seller': '销售方，0表示个人，1表示商家',
    'offerType': '报价类型，0表示提供报价，1表示请求报价',
    'creatDate': '广告创建时间，格式为YYYYMMDD',
    'price': '汽车价格，目标变量，单位为元（仅训练数据有）',
    'v_0': '匿名特征变量0，经过脱敏处理的特征',
    'v_1': '匿名特征变量1，经过脱敏处理的特征',
    'v_2': '匿名特征变量2，经过脱敏处理的特征',
    'v_3': '匿名特征变量3，经过脱敏处理的特征',
    'v_4': '匿名特征变量4，经过脱敏处理的特征',
    'v_5': '匿名特征变量5，经过脱敏处理的特征',
    'v_6': '匿名特征变量6，经过脱敏处理的特征',
    'v_7': '匿名特征变量7，经过脱敏处理的特征',
    'v_8': '匿名特征变量8，经过脱敏处理的特征',
    'v_9': '匿名特征变量9，经过脱敏处理的特征',
    'v_10': '匿名特征变量10，经过脱敏处理的特征',
    'v_11': '匿名特征变量11，经过脱敏处理的特征',
    'v_12': '匿名特征变量12，经过脱敏处理的特征',
    'v_13': '匿名特征变量13，经过脱敏处理的特征',
    'v_14': '匿名特征变量14，经过脱敏处理的特征'
}

# 读取更多数据以获取数据类型和示例值
train_df_full = pd.read_csv(train_file, sep=' ', nrows=1000)
test_df_full = pd.read_csv(test_file, sep=' ', nrows=1000)

# 生成Markdown文档
md_content = """# 数据表字段说明（含字段含义）

## 训练数据表 (used_car_train_20200313.csv)

### 基本信息
- **总列数**: {train_cols}
- **数据行数**: 150,001 (包含表头)
- **文件格式**: 空格分隔的CSV文件

### 字段详情

| 序号 | 字段名 | 数据类型 | 字段含义 | 示例值 |
|------|--------|----------|----------|--------|
""".format(train_cols=len(train_df_full.columns))

# 添加训练数据字段信息
for idx, col in enumerate(train_df_full.columns, 1):
    dtype = str(train_df_full[col].dtype)
    meaning = field_meanings.get(col, '未知字段')
    sample_value = str(train_df_full[col].iloc[0]) if len(train_df_full) > 0 else "N/A"
    # 截断过长的示例值
    if len(sample_value) > 30:
        sample_value = sample_value[:27] + "..."
    md_content += f"| {idx} | {col} | {dtype} | {meaning} | {sample_value} |\n"

md_content += f"""
---

## 测试数据表 (used_car_testB_20200421.csv)

### 基本信息
- **总列数**: {len(test_df_full.columns)}
- **数据行数**: 50,000+ (包含表头)
- **文件格式**: 空格分隔的CSV文件

### 字段详情

| 序号 | 字段名 | 数据类型 | 字段含义 | 示例值 |
|------|--------|----------|----------|--------|
"""

# 添加测试数据字段信息
for idx, col in enumerate(test_df_full.columns, 1):
    dtype = str(test_df_full[col].dtype)
    meaning = field_meanings.get(col, '未知字段')
    sample_value = str(test_df_full[col].iloc[0]) if len(test_df_full) > 0 else "N/A"
    # 截断过长的示例值
    if len(sample_value) > 30:
        sample_value = sample_value[:27] + "..."
    md_content += f"| {idx} | {col} | {dtype} | {meaning} | {sample_value} |\n"

md_content += f"""
---

## 字段对比说明

### 训练数据与测试数据的差异

- **训练数据**包含 `price` 字段（目标变量），共 **{len(train_df_full.columns)}** 个字段
- **测试数据**不包含 `price` 字段，共 **{len(test_df_full.columns)}** 个字段
- 其他字段在两个数据表中保持一致

### 字段分类说明

#### 基础信息字段
- **SaleID**: 销售ID（唯一标识符）
- **name**: 汽车交易名称/编号
- **regDate**: 汽车注册日期
- **creatDate**: 广告创建时间

#### 汽车属性字段
- **model**: 车型编码
- **brand**: 品牌编码
- **bodyType**: 车身类型
- **fuelType**: 燃料类型
- **gearbox**: 变速箱类型
- **power**: 汽车功率
- **kilometer**: 汽车行驶里程
- **notRepairedDamage**: 汽车有尚未修复的损坏

#### 交易相关字段
- **regionCode**: 看车地区编码
- **seller**: 销售方（0=个人，1=商家）
- **offerType**: 报价类型（0=提供报价，1=请求报价）
- **price**: 汽车价格（仅训练数据有，目标变量）

#### 匿名特征字段
- **v_0 到 v_14**: 匿名特征变量（共15个），经过脱敏处理的特征，用于模型训练

---

*文档生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""

# 写入文件
output_file = 'data/数据表字段说明.md'
with open(output_file, 'w', encoding='utf-8') as f:
    f.write(md_content)

print("\n" + "=" * 80)
print(f"字段说明文档已生成: {output_file}")
print("=" * 80)

