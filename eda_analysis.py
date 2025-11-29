import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
from datetime import datetime

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置图表样式
sns.set_style("whitegrid")
plt.style.use('seaborn-v0_8')

print("=" * 80)
print("开始探索性数据分析 (EDA)")
print("=" * 80)

# 读取数据
train_file = 'data/used_car_train_20200313.csv'
print(f"\n正在读取数据: {train_file}")
train_df = pd.read_csv(train_file, sep=' ')

print(f"数据形状: {train_df.shape}")
print(f"数据列数: {len(train_df.columns)}")

# 创建输出目录
output_dir = 'eda_results'
os.makedirs(output_dir, exist_ok=True)

# ============================================================================
# 1. 数据概览
# ============================================================================
print("\n" + "=" * 80)
print("1. 数据概览")
print("=" * 80)

print("\n前5行数据:")
print(train_df.head())

print("\n数据基本信息:")
print(train_df.info())

print("\n数据描述性统计:")
print(train_df.describe())

# 保存基本信息
with open(f'{output_dir}/01_数据概览.txt', 'w', encoding='utf-8') as f:
    f.write("数据概览\n")
    f.write("=" * 80 + "\n")
    f.write(f"数据形状: {train_df.shape}\n")
    f.write(f"数据列数: {len(train_df.columns)}\n\n")
    f.write("数据列名:\n")
    f.write(str(list(train_df.columns)) + "\n\n")
    f.write("数据类型:\n")
    f.write(str(train_df.dtypes) + "\n\n")
    f.write("描述性统计:\n")
    f.write(str(train_df.describe()))

# ============================================================================
# 2. 缺失值分析
# ============================================================================
print("\n" + "=" * 80)
print("2. 缺失值分析")
print("=" * 80)

missing_data = train_df.isnull().sum()
missing_percent = (missing_data / len(train_df)) * 100
missing_df = pd.DataFrame({
    '缺失数量': missing_data,
    '缺失比例(%)': missing_percent
})
missing_df = missing_df[missing_df['缺失数量'] > 0].sort_values('缺失数量', ascending=False)

print("\n缺失值统计:")
if len(missing_df) > 0:
    print(missing_df)
else:
    print("没有发现缺失值")

# 处理特殊值 "-" (在notRepairedDamage字段中)
print("\n特殊值分析:")
for col in train_df.columns:
    if train_df[col].dtype == 'object':
        unique_vals = train_df[col].unique()
        print(f"{col}: {unique_vals}")

# 可视化缺失值
if len(missing_df) > 0:
    plt.figure(figsize=(12, 6))
    missing_df['缺失比例(%)'].plot(kind='barh')
    plt.title('缺失值分析', fontsize=16, fontweight='bold')
    plt.xlabel('缺失比例 (%)')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/02_缺失值分析.png', dpi=300, bbox_inches='tight')
    plt.close()

# 保存缺失值信息
with open(f'{output_dir}/02_缺失值分析.txt', 'w', encoding='utf-8') as f:
    f.write("缺失值分析\n")
    f.write("=" * 80 + "\n")
    if len(missing_df) > 0:
        f.write(str(missing_df))
    else:
        f.write("没有发现缺失值")

# ============================================================================
# 3. 目标变量分析 (price)
# ============================================================================
print("\n" + "=" * 80)
print("3. 目标变量分析 (price)")
print("=" * 80)

price = train_df['price']
print(f"\n价格统计信息:")
print(price.describe())

print(f"\n价格范围: {price.min()} - {price.max()}")
print(f"价格中位数: {price.median()}")
print(f"价格均值: {price.mean():.2f}")
print(f"价格标准差: {price.std():.2f}")

# 价格分布可视化
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 直方图
axes[0, 0].hist(price, bins=50, edgecolor='black', alpha=0.7)
axes[0, 0].set_title('价格分布直方图', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('价格')
axes[0, 0].set_ylabel('频数')
axes[0, 0].axvline(price.mean(), color='r', linestyle='--', label=f'均值: {price.mean():.0f}')
axes[0, 0].axvline(price.median(), color='g', linestyle='--', label=f'中位数: {price.median():.0f}')
axes[0, 0].legend()

# 箱线图
axes[0, 1].boxplot(price, vert=True)
axes[0, 1].set_title('价格箱线图', fontsize=14, fontweight='bold')
axes[0, 1].set_ylabel('价格')

# 对数变换后的分布
price_log = np.log1p(price)
axes[1, 0].hist(price_log, bins=50, edgecolor='black', alpha=0.7, color='orange')
axes[1, 0].set_title('价格对数分布', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('log(价格+1)')
axes[1, 0].set_ylabel('频数')

# Q-Q图（检查正态性）
from scipy import stats
stats.probplot(price_log, dist="norm", plot=axes[1, 1])
axes[1, 1].set_title('价格对数Q-Q图', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{output_dir}/03_目标变量分析.png', dpi=300, bbox_inches='tight')
plt.close()

# 保存目标变量信息
with open(f'{output_dir}/03_目标变量分析.txt', 'w', encoding='utf-8') as f:
    f.write("目标变量分析 (price)\n")
    f.write("=" * 80 + "\n")
    f.write(str(price.describe()) + "\n\n")
    f.write(f"价格范围: {price.min()} - {price.max()}\n")
    f.write(f"价格中位数: {price.median()}\n")
    f.write(f"价格均值: {price.mean():.2f}\n")
    f.write(f"价格标准差: {price.std():.2f}\n")
    f.write(f"偏度: {price.skew():.4f}\n")
    f.write(f"峰度: {price.kurtosis():.4f}\n")

# ============================================================================
# 4. 数值型特征分析
# ============================================================================
print("\n" + "=" * 80)
print("4. 数值型特征分析")
print("=" * 80)

# 选择数值型特征（排除目标变量）
numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
if 'price' in numeric_cols:
    numeric_cols.remove('price')

print(f"\n数值型特征数量: {len(numeric_cols)}")
print(f"数值型特征: {numeric_cols}")

# 主要数值特征的分布
main_numeric_cols = ['power', 'kilometer', 'model', 'brand', 'bodyType', 'fuelType', 'gearbox']
main_numeric_cols = [col for col in main_numeric_cols if col in train_df.columns]

fig, axes = plt.subplots(3, 3, figsize=(18, 15))
axes = axes.flatten()

for idx, col in enumerate(main_numeric_cols[:9]):
    if col in train_df.columns:
        axes[idx].hist(train_df[col].dropna(), bins=30, edgecolor='black', alpha=0.7)
        axes[idx].set_title(f'{col} 分布', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel('频数')

# 隐藏多余的子图
for idx in range(len(main_numeric_cols), 9):
    axes[idx].axis('off')

plt.tight_layout()
plt.savefig(f'{output_dir}/04_数值型特征分布.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# 5. 特征与目标变量的相关性分析
# ============================================================================
print("\n" + "=" * 80)
print("5. 特征与目标变量的相关性分析")
print("=" * 80)

# 计算相关性
correlation = train_df[numeric_cols + ['price']].corr()['price'].sort_values(ascending=False)
correlation = correlation.drop('price')

print("\n与价格的相关性 (Top 20):")
print(correlation.head(20))

# 可视化相关性
plt.figure(figsize=(12, 8))
top_corr = correlation.head(20)
top_corr.plot(kind='barh')
plt.title('特征与价格的相关性 (Top 20)', fontsize=16, fontweight='bold')
plt.xlabel('相关系数')
plt.tight_layout()
plt.savefig(f'{output_dir}/05_特征相关性分析.png', dpi=300, bbox_inches='tight')
plt.close()

# 相关性热力图（选择主要特征）
main_features = ['price', 'power', 'kilometer', 'model', 'brand', 'bodyType', 
                 'fuelType', 'gearbox', 'v_0', 'v_1', 'v_2', 'v_3']
main_features = [col for col in main_features if col in train_df.columns]

if len(main_features) > 1:
    plt.figure(figsize=(12, 10))
    corr_matrix = train_df[main_features].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('主要特征相关性热力图', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/05_特征相关性热力图.png', dpi=300, bbox_inches='tight')
    plt.close()

# 保存相关性信息
with open(f'{output_dir}/05_特征相关性分析.txt', 'w', encoding='utf-8') as f:
    f.write("特征与目标变量的相关性分析\n")
    f.write("=" * 80 + "\n")
    f.write("所有特征的相关性:\n")
    f.write(str(correlation) + "\n\n")
    f.write("Top 20 相关性特征:\n")
    f.write(str(correlation.head(20)))

# ============================================================================
# 6. 分类特征分析
# ============================================================================
print("\n" + "=" * 80)
print("6. 分类特征分析")
print("=" * 80)

categorical_cols = ['brand', 'bodyType', 'fuelType', 'gearbox', 'seller', 'offerType']
categorical_cols = [col for col in categorical_cols if col in train_df.columns]

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

for idx, col in enumerate(categorical_cols[:6]):
    if col in train_df.columns:
        value_counts = train_df[col].value_counts().head(10)
        axes[idx].bar(range(len(value_counts)), value_counts.values)
        axes[idx].set_title(f'{col} 分布 (Top 10)', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel('数量')
        axes[idx].set_xticks(range(len(value_counts)))
        axes[idx].set_xticklabels(value_counts.index, rotation=45, ha='right')

plt.tight_layout()
plt.savefig(f'{output_dir}/06_分类特征分析.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# 7. 异常值检测
# ============================================================================
print("\n" + "=" * 80)
print("7. 异常值检测")
print("=" * 80)

# 使用IQR方法检测异常值
outlier_info = {}
for col in main_numeric_cols:
    if col in train_df.columns:
        Q1 = train_df[col].quantile(0.25)
        Q3 = train_df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = train_df[(train_df[col] < lower_bound) | (train_df[col] > upper_bound)]
        outlier_count = len(outliers)
        outlier_percent = (outlier_count / len(train_df)) * 100
        outlier_info[col] = {
            '异常值数量': outlier_count,
            '异常值比例(%)': outlier_percent,
            '下界': lower_bound,
            '上界': upper_bound
        }

outlier_df = pd.DataFrame(outlier_info).T
print("\n异常值统计:")
print(outlier_df)

# 保存异常值信息
with open(f'{output_dir}/07_异常值检测.txt', 'w', encoding='utf-8') as f:
    f.write("异常值检测 (IQR方法)\n")
    f.write("=" * 80 + "\n")
    f.write(str(outlier_df))

# ============================================================================
# 8. 时间特征分析
# ============================================================================
print("\n" + "=" * 80)
print("8. 时间特征分析")
print("=" * 80)

# 转换日期格式
if 'regDate' in train_df.columns:
    train_df['regDate_parsed'] = pd.to_datetime(train_df['regDate'].astype(str), format='%Y%m%d', errors='coerce')
    train_df['regYear'] = train_df['regDate_parsed'].dt.year
    train_df['regMonth'] = train_df['regDate_parsed'].dt.month
    
    # 注册年份分布
    plt.figure(figsize=(12, 6))
    train_df['regYear'].value_counts().sort_index().plot(kind='bar')
    plt.title('汽车注册年份分布', fontsize=16, fontweight='bold')
    plt.xlabel('注册年份')
    plt.ylabel('数量')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/08_注册年份分布.png', dpi=300, bbox_inches='tight')
    plt.close()

if 'creatDate' in train_df.columns:
    train_df['creatDate_parsed'] = pd.to_datetime(train_df['creatDate'].astype(str), format='%Y%m%d', errors='coerce')
    train_df['creatYear'] = train_df['creatDate_parsed'].dt.year
    train_df['creatMonth'] = train_df['creatDate_parsed'].dt.month

# ============================================================================
# 9. 生成EDA报告摘要
# ============================================================================
print("\n" + "=" * 80)
print("9. 生成EDA报告摘要")
print("=" * 80)

report = f"""
# 探索性数据分析 (EDA) 报告

生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 1. 数据概览
- 数据形状: {train_df.shape}
- 特征数量: {len(train_df.columns)}
- 样本数量: {len(train_df)}

## 2. 目标变量 (price)
- 最小值: {price.min()}
- 最大值: {price.max()}
- 均值: {price.mean():.2f}
- 中位数: {price.median()}
- 标准差: {price.std():.2f}
- 偏度: {price.skew():.4f}

## 3. 缺失值
- 缺失值字段数: {len(missing_df) if len(missing_df) > 0 else 0}

## 4. 主要发现
- 与价格相关性最高的特征: {correlation.index[0] if len(correlation) > 0 else 'N/A'} (相关系数: {correlation.iloc[0]:.4f} if len(correlation) > 0 else 'N/A')
- 数值型特征数量: {len(numeric_cols)}
- 分类特征数量: {len(categorical_cols)}

## 5. 建议
1. 目标变量(price)分布右偏，建议使用对数变换
2. 检查并处理异常值
3. 考虑特征工程，如创建新特征（车龄等）
4. 重点关注与价格相关性高的特征

详细分析结果请查看各分析图表和文本文件。
"""

with open(f'{output_dir}/EDA_报告摘要.md', 'w', encoding='utf-8') as f:
    f.write(report)

print(report)
print(f"\n所有EDA结果已保存到目录: {output_dir}/")
print("=" * 80)

