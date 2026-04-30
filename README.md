# 彩票预测项目（DLT & SSQ）

> **⚠️ 免责声明**：本项目是一个数据科学与机器学习的技术练习项目，**不具有任何实际预测彩票开奖结果的能力**。彩票开奖是独立随机过程，历史数据对未来开奖没有任何预测价值。请勿基于本项目进行真实投注，作者不对任何因此产生的财务损失负责。

## 项目简介

本项目基于 Python + TensorFlow 实现了一个彩票数据爬取、模型训练和"预测"的完整流程，支持中国体彩大乐透（DLT）和福彩双色球（SSQ）两种玩法。

项目核心动机是**探索机器学习在不可预测随机过程中的行为边界**，并通过对比"AI 模型"与完全随机策略的回测结果，展示彩票预测的统计学本质。

## 技术栈

- **Python 3.6+**
- **TensorFlow 2.x**（以 `tf.compat.v1` 兼容模式运行，用于支持 `tensorflow-addons` 的 CRF 层）
- **LSTM + CRF** 序列模型
- **requests + BeautifulSoup** 数据爬取

## 项目结构

```
.
├── config.py              # 模型参数与路径配置
├── get_data.py            # 从 500.com 爬取历史开奖数据
├── modeling.py            # LSTM + CRF 模型定义
├── run_train_model.py     # 模型训练入口
├── run_predict.py         # 模型预测入口
├── random_backtest.py     # 完全随机策略回测脚本
├── requirements.txt       # Python 依赖
└── README.md              # 本文件
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 获取历史数据

```bash
# 大乐透
python get_data.py --name dlt

# 双色球
python get_data.py --name ssq
```

数据将保存到 `data/dlt/data.csv` 或 `data/ssq/data.csv`。

### 3. 训练模型

```bash
# 大乐透
python run_train_model.py --name dlt

# 双色球
python run_train_model.py --name ssq
```

模型参数可在 `config.py` 中调整。

### 4. 预测下一期

```bash
# 大乐透
python run_predict.py --name dlt

# 双色球
python run_predict.py --name ssq
```

### 5. 随机策略回测（推荐）

运行随机策略回测，对比"AI 预测"与完全随机在历史数据上的表现：

```bash
python random_backtest.py --data data/dlt/data.csv --bets 1
```

参数说明：
- `--data`: 历史数据 CSV 路径
- `--bets`: 每期随机投注数量（默认 1 注）
- `--seed`: 随机种子（默认 42，保证结果可复现）

## 模型架构

### 红球模型（LSTM + CRF）

```
Input: (batch, window_size, ball_num)
  ├── Embedding(vocab_size, embedding_dim)
  ├── first_lstm:  对每个球独立做 LSTM（时间维度建模）
  ├── second_lstm: 对球序列做 LSTM（球间依赖建模）
  ├── Dense(n_class) → CRF 层
  └── CRF Viterbi 解码输出最优序列
```

### 蓝球模型

- **双色球**：单球分类（`SignalLstmModel` + Softmax）
- **大乐透**：双球序列（`LstmWithCRFModel`，同红球）

## 关键技术说明

1. **CRF 的作用**：通过转移矩阵约束输出序列，避免重复号码，并学习球号间的顺序关系。但请注意，这**不是预测规律**，而是数据预处理约束（开奖号码本身就是升序排列的）。

2. **数据顺序**：爬取的数据按**最新→最旧**排列，滑动窗口构建样本时用历史信息预测较新的一期。

3. **TensorFlow 兼容模式**：由于 `tensorflow-addons` 的 CRF API 需要图模式，项目使用 `tf.compat.v1.disable_eager_execution()` 在 TF 2.x 中运行 1.x 代码。

## 随机回测结果示例

以 2864 期大乐透历史数据、每期 1 注随机号码为例：

| 指标 | 数值 |
|---|---|
| 总投入 | 5,728 元 |
| 总奖金（估算） | 1,225 元 |
| **净盈亏** | **-4,503 元** |
| **ROI** | **-78.61%** |

奖项命中（1 注/期）：
- 九等奖（5元）：180 次（实际 6.28%，理论 ~6.67%）
- 八等奖（15元）：15 次
- 七等奖（100元）：1 次
- 五等奖及以上：0 次

**结论**：完全随机的命中分布与理论概率高度吻合，不存在任何可被利用的预测优势。

## 为什么彩票无法预测？

从数学角度：
- 每次开奖是**独立同分布（i.i.d.）的均匀随机抽样**
- 历史开奖与未来开奖之间的**互信息为零**
- 任何模型（LSTM、Transformer、甚至 GPT-5）都无法从纯随机序列中提取预测信号

当前 LSTM+CRF 模型学到的只是：
- 每个位置的经验边缘分布（如第 1 位很少出 >20 的球）
- 号码必须升序排列的约束

这些"模式"对预测未来开奖**毫无帮助**。

## 伦理与法律声明

- 本项目仅供技术学习与研究使用
- **禁止**以"AI 预测准确率 XX%"为由进行商业推广、收费荐号或诱导投注
- 根据《彩票管理条例》，未经许可从事彩票预测收费服务可能涉嫌违法
- 作者强烈建议：不要基于任何"预测模型"进行真实投注

## 许可证

MIT License

## 致谢

本项目原始代码 fork 自 [BigCat](https://github.com/BigCat) 的彩票预测项目，在此基础上进行了代码清理、数据修复和随机回测实验。
