"""原论文方法无计费公式。工程适配按单卡计时，项目研究改动为记录各阶段估算费用。"""
import argparse
import math
import time


def hourly_rate(value: str) -> float:
    rate = float(value)
    if not math.isfinite(rate) or rate < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative finite hourly rate")
    return rate


def add_cost_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hourly-rate", type=hourly_rate, help="Single GPU rental rate in CNY/hour")


def wall_metrics(start: float, rate: float | None) -> dict:
    elapsed = time.perf_counter() - start
    return {
        "wall_seconds": elapsed,
        "hourly_rate_cny": rate,
        "estimated_cost_cny": None if rate is None else rate * elapsed / 3600,
    }
