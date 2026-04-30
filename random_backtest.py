# -*- coding: utf-8 -*-
"""
随机预测回测脚本

用法:
    python random_backtest.py --data data/dlt/data.csv --bets 1

说明:
    对历史上的每一期开奖，使用完全随机的方式生成指定数量的投注号码，
    然后与真实开奖结果对比，统计中奖情况。

    这是一个统计基准测试，用于证明：即使完全随机，在历史长河中
    也会"命中"一定次数的低等奖——而这与任何"AI 模型"并无本质区别。
"""
import argparse
import random
import pandas as pd
from collections import Counter
from loguru import logger

# 大乐透奖项规则: (红球命中数, 蓝球命中数) -> (奖项名称, 单注奖金/元)
# 一等奖、二等奖为浮动奖金，这里用历史典型值估算
PRIZE_TABLE = [
    ((5, 2), "一等奖", 5_000_000),
    ((5, 1), "二等奖", 200_000),
    ((5, 0), "三等奖", 10_000),
    ((4, 2), "四等奖", 3_000),
    ((4, 1), "五等奖", 300),
    ((3, 2), "六等奖", 200),
    ((4, 0), "七等奖", 100),
    ((3, 1), "八等奖", 15),
    ((2, 2), "八等奖", 15),
    ((3, 0), "九等奖", 5),
    ((2, 1), "九等奖", 5),
    ((1, 2), "九等奖", 5),
    ((0, 2), "九等奖", 5),
]


def check_prize(red_hit: int, blue_hit: int):
    """根据红球和蓝球命中数判定奖项"""
    for (r, b), name, reward in PRIZE_TABLE:
        if red_hit == r and blue_hit == b:
            return name, reward
    return None, 0


def random_predict():
    """生成一组完全随机的大乐透号码"""
    red = sorted(random.sample(range(1, 36), 5))
    blue = sorted(random.sample(range(1, 13), 2))
    return red, blue


def backtest(data_path: str, bets_per_draw: int = 1):
    """
    回测主函数

    :param data_path: CSV 数据文件路径
    :param bets_per_draw: 每期投注数量（模拟买几注）
    """
    df = pd.read_csv(data_path)
    logger.info("历史数据共 {} 期".format(len(df)))
    logger.info("每期随机投注 {} 注，单注 2 元".format(bets_per_draw))

    total_cost = 0          # 总投入
    total_reward = 0        # 总奖金（估算）
    prize_counter = Counter()  # 各奖项命中次数
    max_hits = {"red": 0, "blue": 0}  # 单次最高命中

    for idx, row in df.iterrows():
        true_red = [int(row[f"红球_{i}"]) for i in range(1, 6)]
        true_blue = [int(row[f"蓝球_{j}"]) for j in range(1, 3)]
        true_red_set = set(true_red)
        true_blue_set = set(true_blue)

        for _ in range(bets_per_draw):
            pred_red, pred_blue = random_predict()
            red_hit = len(set(pred_red) & true_red_set)
            blue_hit = len(set(pred_blue) & true_blue_set)

            prize, reward = check_prize(red_hit, blue_hit)
            total_cost += 2
            if prize:
                prize_counter[prize] += 1
                total_reward += reward

            # 记录单次最高命中（用于展示运气最好的一次）
            if red_hit > max_hits["red"] or (red_hit == max_hits["red"] and blue_hit > max_hits["blue"]):
                max_hits = {"red": red_hit, "blue": blue_hit}

    # ========== 统计输出 ==========
    logger.info("=" * 50)
    logger.info("回测结果统计")
    logger.info("=" * 50)
    logger.info("总期数: {}".format(len(df)))
    logger.info("总投注数: {} 注".format(total_cost // 2))
    logger.info("总投入: {} 元".format(total_cost))
    logger.info("总奖金(估算): {} 元".format(total_reward))
    logger.info("净盈亏: {} 元".format(total_reward - total_cost))
    logger.info("回报率(ROI): {}%".format(round((total_reward - total_cost) / total_cost * 100, 2)))
    logger.info("-" * 50)
    logger.info("各奖项命中次数:")

    prize_order = ["一等奖", "二等奖", "三等奖", "四等奖", "五等奖",
                   "六等奖", "七等奖", "八等奖", "九等奖"]
    for p in prize_order:
        count = prize_counter.get(p, 0)
        if count > 0:
            logger.info("  {}: {} 次".format(p, count))
        else:
            logger.info("  {}: 0 次".format(p))

    logger.info("-" * 50)
    logger.info("历史最高单次命中: 红球 {} 个 + 蓝球 {} 个".format(max_hits["red"], max_hits["blue"]))

    # 随机期望参考
    logger.info("-" * 50)
    logger.info("理论概率参考（单注）:")
    logger.info("  九等奖: ~6.67%")
    logger.info("  八等奖: ~1.08%")
    logger.info("  七等奖: ~0.43%")
    logger.info("  六等奖: ~0.31%")
    logger.info("  五等奖: ~0.09%")
    logger.info("  四等奖: ~0.0052%")
    logger.info("  三等奖: ~0.0021%")
    logger.info("  二等奖: ~0.000085%")
    logger.info("  一等奖: ~0.00000467% (约 1/21,425,712)")
    logger.info("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="大乐透随机预测回测")
    parser.add_argument("--data", default="data/dlt/data.csv", help="历史数据 CSV 路径")
    parser.add_argument("--bets", type=int, default=1, help="每期投注数量（默认 1 注）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，保证结果可复现")
    args = parser.parse_args()

    random.seed(args.seed)
    backtest(args.data, args.bets)
