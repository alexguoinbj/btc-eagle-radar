"""三层门控信号合成、保守撮合回测与四组消融实验模块。"""

from .ablation import run_ablation_suite
from .engine import BacktestResult, ConservativeBacktestEngine
from .signal_composer import compose_signal_for_row, compose_signals_df

__all__ = [
    "BacktestResult",
    "ConservativeBacktestEngine",
    "compose_signal_for_row",
    "compose_signals_df",
    "run_ablation_suite",
]
