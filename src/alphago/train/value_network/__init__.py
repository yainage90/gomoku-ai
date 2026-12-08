"""15x15 렌주 Value Network 학습 및 자가 대국 데이터 생성 패키지."""

from src.alphago.train.value_network.dataset import ValueDataset
from src.alphago.train.value_network.model import ValueNetwork

__all__ = ["ValueDataset", "ValueNetwork"]
