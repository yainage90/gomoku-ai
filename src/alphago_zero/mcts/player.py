"""AlphaGo Zero 대국용 플레이어 래퍼 (`SearchPlayer` / `BasePlayer` 호환)."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from src.alphago_zero.mcts.config import ZeroMCTSConfig
from src.alphago_zero.mcts.evaluator import DualHeadEvaluator
from src.alphago_zero.mcts.search import AlphaGoZeroMCTS
from src.common.player import SearchResult
from src.env.renju import TAC_NONE, TAC_VCF_WIN, TAC_VCT_WIN, TAC_WIN_NOW, RenjuEnv


class ZeroMCTSPlayer:
    """AlphaGo Zero MCTS 기반 오목 AI 플레이어 (`SearchPlayer` 프로토콜 준수)."""

    def __init__(self, mcts: AlphaGoZeroMCTS, name: str = "AlphaGoZero-MCTS") -> None:
        self.mcts = mcts
        self.name = name
        self.last_result: SearchResult | None = None

    @classmethod
    def from_config(
        cls,
        config: ZeroMCTSConfig,
        name: str = "AlphaGoZero-MCTS",
    ) -> "ZeroMCTSPlayer":
        return cls(mcts=AlphaGoZeroMCTS.from_config(config), name=name)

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
        if getattr(self.mcts.config, "defense_filter", False):
            result = self._apply_defense_filter(env, result)
        self.last_result = result
        return result

    def _gives_forced_win(self, env: RenjuEnv, action: int) -> bool:
        """`action`을 둔 뒤 상대가 즉승/VCF/VCT 필승을 갖는지 검사합니다 (VCF/VCT 판정은 건전: 오탐 없음)."""
        cfg = self.mcts.config
        nxt = env.clone()
        nxt.step(action)
        if nxt.done:
            return False
        code, _ = nxt.tactics(
            cfg.defense_vcf_depth, cfg.defense_vcf_budget,
            cfg.defense_vct_depth, cfg.defense_vct_budget,
        )
        return code in (TAC_WIN_NOW, TAC_VCF_WIN, TAC_VCT_WIN)

    def _apply_defense_filter(self, env: RenjuEnv, result: SearchResult) -> SearchResult:
        """대국 전용: 선택 수가 상대에게 필승을 내주면 방문 수 순으로 안전한 차선 수로 교체합니다.

        자신에게 즉승/필수 방어/패배 확정/필승 수순이 있으면 탐색 결과를 그대로 둡니다.
        상위 후보가 모두 위험하면(이미 진 국면) 원래 선택을 유지합니다.
        """
        cfg = self.mcts.config
        own_code, _ = env.tactics(
            cfg.vcf_root_depth, cfg.vcf_root_budget, cfg.vct_root_depth, cfg.vct_root_budget
        )
        if own_code != TAC_NONE:
            return result
        if not self._gives_forced_win(env, result.action):
            return result
        visits = np.asarray(result.visit_distribution, dtype=np.float64)
        legal = env.get_legal_mask().astype(bool)
        order = [int(a) for a in np.argsort(-visits, kind="stable") if legal[a] and a != result.action]
        # 방문 수 상위 후보 우선 → 없으면(안전수가 소수의 방어점뿐인 경우) 나머지 합법수 전체를 방문 수 순으로 검사
        visited = [a for a in order if visits[a] > 0][: max(1, cfg.defense_top_k)]
        rest = [a for a in order if a not in set(visited)] if cfg.defense_full_scan else []
        for action in visited + rest:
            if not self._gives_forced_win(env, action):
                return replace(result, action=action)
        return result


class ZeroPolicyPlayer:
    """MCTS 없이 Dual-Head ResNet 정책 헤드만 사용하는 경량 대조군 플레이어."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str = "auto",
        amp: bool = True,
        temperature: float = 0.0,
        seed: int | None = None,
        name: str = "AlphaGoZero-Policy",
    ) -> None:
        self.evaluator = DualHeadEvaluator.from_checkpoint(
            checkpoint_path,
            device=device,
            amp=amp,
            policy_temperature=1.0,
        )
        self.temperature = float(temperature)
        self.rng = np.random.default_rng(seed)
        self.name = name

    def reset(self) -> None:
        pass

    def notify_move(self, action: int) -> None:
        pass

    def select_move(self, env: RenjuEnv) -> int:
        legal_mask = env.get_legal_mask()
        if not np.any(legal_mask):
            raise ValueError("합법수가 없습니다.")
        probs, _ = self.evaluator.evaluate_single(env, legal_mask)
        if self.temperature <= 1e-6:
            return int(np.argmax(probs))
        logits = np.log(np.maximum(probs, 1e-12)) / self.temperature
        logits[~legal_mask] = -np.inf
        logits -= np.max(logits)
        weights = np.exp(logits)
        weights[~legal_mask] = 0.0
        probs_t = weights / weights.sum()
        return int(self.rng.choice(len(probs_t), p=probs_t))
