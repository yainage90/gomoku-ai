"""실제 대국에서 사용하는 에이전트 래퍼 (AlphaGo MCTS 플레이어 및 순수 Policy 베이스라인)."""

from pathlib import Path

import numpy as np
import torch

from src.alphago.mcts.config import MCTSConfig
from src.alphago.mcts.evaluator import _encoder_from_ckpt
from src.alphago.mcts.search import AlphaGoMCTS, SearchResult
from src.alphago.train.sl_policy.model import PolicyNetwork
from src.common.utils import resolve_device
from src.env.renju import RenjuEnv


class MCTSPlayer:
    """AlphaGo 1 MCTS 기반 오목 AI 플레이어."""

    def __init__(self, mcts: AlphaGoMCTS, name: str = "AlphaGo-MCTS") -> None:
        self.mcts = mcts
        self.name = name
        self.last_result: SearchResult | None = None

    @classmethod
    def from_config(cls, config: MCTSConfig, name: str = "AlphaGo-MCTS") -> "MCTSPlayer":
        return cls(mcts=AlphaGoMCTS.from_config(config), name=name)

    def reset(self) -> None:
        self.mcts.reset()
        self.last_result = None

    def notify_move(self, action: int) -> None:
        self.mcts.advance(action)

    def select_move(
        self,
        env: RenjuEnv,
        *,
        num_simulations: int | None = None,
        time_limit: float | None = None,
    ) -> SearchResult:
        result = self.mcts.search(
            env,
            num_simulations=num_simulations,
            time_limit=time_limit,
        )
        self.last_result = result
        return result


class PolicyPlayer:
    """MCTS 없이 SL 또는 RL Policy Network만 사용하는 대조군 플레이어."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str = "auto",
        temperature: float = 0.0,
        seed: int | None = None,
        name: str = "Policy-Only",
    ) -> None:
        self.device = resolve_device(device)
        self.model, ckpt = PolicyNetwork.from_checkpoint(checkpoint_path, map_location=self.device)
        self.model.to(self.device).eval()
        self.encoder = _encoder_from_ckpt(ckpt)
        self.temperature = float(temperature)
        self.rng = np.random.default_rng(seed)
        self.name = name

    def reset(self) -> None:
        pass

    def notify_move(self, action: int) -> None:
        pass

    @torch.inference_mode()
    def select_move(self, env: RenjuEnv) -> int:
        legal_mask = env.get_legal_mask()
        if not np.any(legal_mask):
            raise ValueError("합법수가 없습니다.")
        state_np = self.encoder.encode_env(env)
        x = torch.from_numpy(state_np).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(legal_mask).unsqueeze(0).to(self.device)
        probs = self.model.predict_probs(x, legal_mask=mask_t).squeeze(0).cpu().numpy()

        if self.temperature <= 1e-6:
            return int(np.argmax(probs))
        logits = np.log(np.maximum(probs, 1e-12)) / self.temperature
        logits[~legal_mask] = -np.inf
        logits -= np.max(logits)
        weights = np.exp(logits)
        weights[~legal_mask] = 0.0
        probs_t = weights / weights.sum()
        return int(self.rng.choice(len(probs_t), p=probs_t))
