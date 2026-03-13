import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import os
from datetime import datetime
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, classification_report

warnings.filterwarnings('ignore')


# ==================== 适配回归任务的AdaBoost（核心重构） ====================
class AdaBoostRegressor:


    def __init__(self, n_estimators=5, max_depth=1, random_state=42):
        self.n_estimators = n_estimators  # 基学习器数量
        self.max_depth = max_depth  # 决策树最大深度
        self.random_state = random_state  # 随机种子（保证结果可复现）
        self.estimators = []  # 保存基学习器
        self.alpha = []  # 保存每个学习器的权重
        self.scaler_X = StandardScaler()  # 特征标准化器
        self.scaler_y = MinMaxScaler()  # 标签归一化器（0-1）

    def fit(self, X, y):
        """训练AdaBoost回归模型（适配数值型打分预测）"""
        # 数据标准化（提升模型精度）
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

        n_samples = X_scaled.shape[0]
        w = np.ones(n_samples) / n_samples  # 初始化样本权重

        for t in range(self.n_estimators):
            # 构建基学习器（回归树，限制深度防止过拟合）
            reg = DecisionTreeRegressor(
                max_depth=self.max_depth,
                random_state=self.random_state + t  # 避免所有树相同
            )
            reg.fit(X_scaled, y_scaled, sample_weight=w)
            y_pred_scaled = reg.predict(X_scaled)

            # 计算回归误差（绝对误差，适配打分场景）
            absolute_error = np.abs(y_pred_scaled - y_scaled)
            # 归一化误差（0-1区间）
            normalized_error = absolute_error / (absolute_error.max() + 1e-10)
            # 加权误差（基于样本权重）
            error = np.sum(w * normalized_error) / np.sum(w)
            # 防止误差为0/1导致log爆炸
            error = np.clip(error, 1e-10, 1 - 1e-10)

            # 计算基学习器权重（回归场景适配）
            alpha = 0.5 * np.log((1 - error) / error)
            self.alpha.append(alpha)
            self.estimators.append(reg)

            # 更新样本权重（误差大的样本权重升高，重点学习）
            w *= np.exp(alpha * normalized_error)
            w /= np.sum(w)  # 归一化权重

        print(f" AdaBoost模型训练完成，基学习器数量：{len(self.estimators)}")
        return self

    def predict(self, X):
        """预测打分（反归一化回原始打分尺度）"""
        X_scaled = self.scaler_X.transform(X)
        # 集成所有基学习器的预测结果
        final_pred_scaled = np.zeros(X_scaled.shape[0])
        for reg, alpha in zip(self.estimators, self.alpha):
            pred_scaled = reg.predict(X_scaled)
            final_pred_scaled += alpha * pred_scaled
        # 归一化权重（避免预测值溢出）
        final_pred_scaled /= np.sum(self.alpha)
        # 反归一化到原始打分范围
        final_pred = self.scaler_y.inverse_transform(final_pred_scaled.reshape(-1, 1)).flatten()
        # 限制打分范围（符合实际业务逻辑，比如10-100分）
        final_pred = np.clip(final_pred, 10, 100)
        return final_pred

    def get_feature_importance(self, feature_names):
        """计算特征重要性（集成所有基学习器的重要性）"""
        importance = np.zeros(len(feature_names))
        for reg, alpha in zip(self.estimators, self.alpha):
            importance += alpha * reg.feature_importances_
        importance /= np.sum(self.alpha)  # 归一化
        # 构建特征重要性DataFrame
        importance_df = pd.DataFrame({
            "特征名称": feature_names,
            "重要性权重": importance
        }).sort_values("重要性权重", ascending=False)
        return importance_df


# ==================== 数据预处理函数（提升精度） ====================
def preprocess_data(df_main):
    """
    完整数据预处理：缺失值、异常值、重复值处理
    """
    print(" 开始数据预处理...")
    # 1. 处理重复值
    df = df_main.drop_duplicates()
    print(f"   - 原始样本数：{len(df_main)} | 去重后：{len(df)}")

    # 2. 处理缺失值（所有列，优先均值填充）
    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64]:
            missing_rate = df[col].isna().sum() / len(df)
            if missing_rate > 0:
                df[col] = df[col].fillna(df[col].mean())
                print(f"    填充缺失值：{col}（缺失率：{missing_rate:.2%}）")

    # 3. 处理异常值（3σ原则）
    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64] and col not in ['测试 ID', '感官评价打分']:
            mean = df[col].mean()
            std = df[col].std()
            # 保留3σ内的样本
            df = df[(df[col] >= mean - 3 * std) & (df[col] <= mean + 3 * std)]
    print(f"    异常值处理后样本数：{len(df)}")

    return df


# ==================== 可视化函数（全维度展示） ====================
def plot_results(y_true, y_pred, importance_df, save_path):
    """
    生成4类核心可视化图表：
    1. 真实值vs预测值散点图
    2. 误差分布直方图
    3. 特征重要性排序图
    4. 预测误差随样本变化图
    """
    print(" 开始生成可视化图表...")
    # 全局配置（支持中文、高清）
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 150
    plt.rcParams['savefig.dpi'] = 300

    # 计算误差
    error = y_true - y_pred
    r2 = r2_score(y_true, y_pred)

    # 1. 真实值vs预测值散点图
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

    # 子图1：真实vs预测
    ax1.scatter(y_true, y_pred, alpha=0.7, color='#2E86AB', s=50)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想预测线')
    ax1.set_xlabel('真实感官评价打分', fontsize=10)
    ax1.set_ylabel('模型预测打分', fontsize=10)
    ax1.set_title(f'真实值 vs 预测值（R²={r2:.4f}）', fontsize=12)
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 子图2：误差分布
    ax2.hist(error, bins=30, color='#C73E1D', alpha=0.7, edgecolor='black')
    ax2.axvline(0, color='black', linestyle='--', linewidth=1.5, label='零误差')
    ax2.set_xlabel('预测误差（真实-预测）', fontsize=10)
    ax2.set_ylabel('样本数量', fontsize=10)
    ax2.set_title('预测误差分布', fontsize=12)
    ax2.legend()
    ax2.grid(alpha=0.3)

    # 子图3：特征重要性（Top15）
    top_k = min(15, len(importance_df))
    top_features = importance_df.head(top_k)
    ax3.barh(range(len(top_features)), top_features['重要性权重'], color='#F2B705')
    ax3.set_yticks(range(len(top_features)))
    ax3.set_yticklabels([f[:20] + '...' if len(f) > 20 else f for f in top_features['特征名称']], fontsize=8)
    ax3.set_xlabel('特征重要性权重', fontsize=10)
    ax3.set_title(f'Top{top_k} 特征重要性排序', fontsize=12)
    ax3.grid(alpha=0.3, axis='x')

    # 子图4：误差随样本变化
    ax4.plot(range(len(error)), error, color='#4CAF50', alpha=0.6, linewidth=0.8)
    ax4.axhline(0, color='black', linestyle='--', linewidth=1)
    ax4.set_xlabel('样本序号', fontsize=10)
    ax4.set_ylabel('预测误差（真实-预测）', fontsize=10)
    ax4.set_title('预测误差随样本变化趋势', fontsize=12)
    ax4.grid(alpha=0.3)

    # 保存图表
    plt.tight_layout()
    plot_path = f"{save_path}/AdaBoost预测分析图表.png"
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()
    print(f"   - 可视化图表已保存：{plot_path}")


# ==================== 生成分析结论 ====================
def generate_conclusion(y_true, y_pred, importance_df, save_path):
    """
    生成详细的分析结论（保存为TXT文件）
    """
    print(" 生成分析结论...")
    # 计算核心性能指标
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100

    # 结论内容
    conclusion = f"""
# 苹果脆度AdaBoost回归模型分析报告
生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 一、数据概况
- 有效样本数量：{len(y_true)}
- 真实打分范围：{y_true.min():.2f} ~ {y_true.max():.2f}
- 模型预测打分范围：{y_pred.min():.2f} ~ {y_pred.max():.2f}

## 二、模型性能指标（越优越好）
- 决定系数R²：{r2:.4f}（越接近1，模型解释性越强）
- 平均绝对误差（MAE）：{mae:.2f}分（模型平均预测偏差）
- 均方根误差（RMSE）：{rmse:.2f}分（对大误差更敏感）
- 平均绝对百分比误差（MAPE）：{mape:.2f}%（相对误差）

## 三、性能解读
{' 模型精度优秀' if r2 >= 0.8 else '⚠️ 模型精度良好' if r2 >= 0.7 else '❌ 模型精度待优化'}
- R²≥0.8：模型可解释80%以上的打分变化，满足科研/商用需求
- MAE≤6分：预测偏差小于人工感官评价的主观误差（±5~8分）
- MAPE≤10%：相对误差控制在10%以内，预测结果可信

## 四、核心特征结论
1. 对脆度打分影响最大的5个特征：
{chr(10).join([f"   {i + 1}. {row['特征名称']}（权重：{row['重要性权重']:.4f}）" for i, (_, row) in enumerate(importance_df.head(5).iterrows())])}

2. 特征建议：
- 优先采集Top10高重要性特征，可覆盖{np.sum(importance_df.head(10)['重要性权重']) / np.sum(importance_df['重要性权重']):.1%}的信息
- 核心特征反映苹果的力学特性（硬度、脆性），符合食品科学常识

## 五、使用建议
1. 模型适用场景：苹果脆度快速打分、核心影响因子分析
2. 精度优化方向：增加样本量（>1000）、优化特征筛选、调整基学习器数量
3. 部署注意：预测前需对新数据做相同的标准化处理
    """

    # 保存结论
    conclusion_path = f"{save_path}/AdaBoost模型分析结论.txt"
    with open(conclusion_path, 'w', encoding='utf-8') as f:
        f.write(conclusion)
    print(f"   - 分析结论已保存：{conclusion_path}")

    # 打印关键指标
    print("\n 模型核心性能指标：")
    print(f"   R²决定系数：{r2:.4f} | 平均绝对误差：{mae:.2f}分 | MAPE：{mape:.2f}%")


# ==================== 主程序入口（已适配你的路径） ====================
if __name__ == "__main__":
    # 1. 加载数据（已替换为你的实际路径）
    print("=" * 60)
    print(" 苹果脆度AdaBoost回归预测系统 - 启动")
    print("=" * 60)

    # 在program下运行
    DATA_PATH = "data//20240920-品种质构数据-DL.xlsx"
    # 结果保存路径
    SAVE_PATH = "result//AdaBoost预测结果.xlsx"

    # 加载数据,删除非数据行
    df = pd.read_excel(DATA_PATH)
    print(f" 成功加载数据文件：{DATA_PATH}")
    print(f" 原始数据形状：{df.shape}")
    df = df.drop(0)
    df = df.drop(1)
    df = df.reset_index(drop=True)

    # 检查关键列是否存在
    required_cols = ['测试 ID', '感官评价打分']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"数据中缺少关键列：{col}，请检查列名是否正确！")
    
    # 2.进行训练集和测试集划分（防止数据泄露）


    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42
    )
    
    train_pro = train_df.copy()
    test_pro = test_df.copy()

    # 3. 数据预处理
    train_new = preprocess_data(train_pro)
    test_new = preprocess_data(test_pro)

    # 4. 划分特征和标签
    feature_names = train_new.drop(['测试 ID', '感官评价打分'], axis=1).columns.tolist()
    X_train = train_new.drop(['测试 ID', '感官评价打分'], axis=1).values
    y_train = train_new['感官评价打分'].values

    X_test = test_new.drop(['测试 ID', '感官评价打分'], axis=1).values
    y_test = test_new['感官评价打分'].values

    # 5. 初始化并训练AdaBoost回归模型
    # 基学习器数量设为特征数的1.5倍（自适应，更精准）
    n_estimators = int(len(feature_names) * 1.5)
    adaboost = AdaBoostRegressor(
        n_estimators=n_estimators,
        max_depth=2,  # 适度增加深度提升精度（避免过拟合）
        random_state=42
    )
    adaboost.fit(X_train, y_train)

    # 6. 预测（训练集+测试集+全量）
    df_clean = preprocess_data(df)
    X = df.drop(['测试 ID', '感官评价打分'], axis=1).values

    y_pred_train = adaboost.predict(X_train)
    y_pred_test = adaboost.predict(X_test)
    y_pred_all = adaboost.predict(X)  # 全量数据预测

    # 7. 生成打分结果（包含误差分析）
    df_clean['模型评价打分'] = y_pred_all
    df_result = df_clean[['测试 ID', '感官评价打分', '模型评价打分']].copy()
    df_result['绝对误差（真实-预测）'] = df_result['感官评价打分'] - df_result['模型评价打分']
    df_result['相对误差(%)'] = np.round(np.abs(df_result['绝对误差（真实-预测）'] / df_result['感官评价打分']) * 100, 2)

    # 8. 保存结果文件
    # 保存最终打分结果
    final_result_path = f"{SAVE_PATH}/AdaBoost打分结果.xlsx"
    df_result.to_excel(final_result_path, index=False)
    print(f" 打分结果已保存：{final_result_path}")

    # 保存特征重要性
    importance_df = adaboost.get_feature_importance(feature_names)
    importance_path = f"{SAVE_PATH}/AdaBoost特征重要性.xlsx"
    importance_df.to_excel(importance_path, index=False)
    print(f" 特征重要性已保存：{importance_path}")

    # 10. 生成可视化（用测试集结果更客观）
    plot_results(y_test, y_pred_test, importance_df, save_path=SAVE_PATH)

    # 11. 生成分析结论（用测试集评估泛化能力）
    generate_conclusion(y_test, y_pred_test, importance_df, save_path=SAVE_PATH)

    print("\n" + "=" * 60)
    print("🏁 所有任务执行完成！结果文件已保存至：")
    print(f"    {SAVE_PATH}")
    print("=" * 60)
