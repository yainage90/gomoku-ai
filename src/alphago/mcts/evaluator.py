"""AlphaGo 1 신경망 평가기 (Prior Policy + Value Network + Fast Rollout Policy).

AlphaGo 1 논문(Silver et al., 2016)의 리프 평가 방식:
    - 확장(Expansion): 사전 확률 P(s, a) = p_sigma(a | s) (SL 또는 RL Policy Network)
    - 평가(Evaluation): V(s_L) = (1 - lambda) * v_theta(s_L) + lambda * z_L
        * v_theta(s_L): Value Network 출력 [-1, 1] (현재 차례 플레이어 시점)
        * z_L: Fast Rollout Policy(p_pi)로 종료까지 시뮬레이션한 승패 {-1, 0, +1}
"""

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.alphago.features import StateEncoder
from src.alphago.mcts.config import MCTSConfig
from src.alphago.train.roll_policy.model import RolloutPolicyNetwork
from src.alphago.train.sl_policy.model import PolicyNetwork
from src.alphago.train.value_network.model import ValueNetwork
from src.common.utils import resolve_device
from src.env.renju import BLACK, BOARD_SIZE, EMPTY, NUM_CELLS, WHITE, RenjuEnv


def _encoder_from_ckpt(ckpt: dict[str, Any]) -> StateEncoder:
    enc_cfg = ckpt.get("encoder_config") or {}
    return StateEncoder(
        history_len=int(enc_cfg.get("history_len", 4)),
        include_forbidden=bool(enc_cfg.get("include_forbidden", False)),
    )


def _same_encoder(a: StateEncoder, b: StateEncoder) -> bool:
    return a.history_len == b.history_len and a.include_forbidden == b.include_forbidden


def terminal_value(env: RenjuEnv) -> float:
    """종료 상태 `env`의 가치를 `env.current_player` 시점 스칼라 {-1.0, 0.0, +1.0}로 반환합니다."""
    if env.winner == EMPTY:
        return 0.0
    return 1.0 if env.winner == env.current_player else -1.0


class AlphaGoEvaluator:
    """AlphaGo 1의 Policy / Value / Rollout 네트워크를 통합 관리하는 평가기."""

    def __init__(
        self,
        policy_net: PolicyNetwork,
        policy_encoder: StateEncoder,
        *,
        value_net: ValueNetwork | None = None,
        value_encoder: StateEncoder | None = None,
        rollout_net: RolloutPolicyNetwork | None = None,
        rollout_encoder: StateEncoder | None = None,
        device: torch.device | str = "cpu",
        rollout_device: torch.device | str = "cpu",
        mixing_lambda: float = 0.5,
        policy_temperature: float = 1.0,
        rollout_temperature: float = 1.0,
        max_rollout_steps: int = NUM_CELLS,
    ) -> None:
        self.device = torch.device(device)
        self.rollout_device = torch.device(rollout_device)
        self.mixing_lambda = float(mixing_lambda)
        self.policy_temperature = float(policy_temperature)
        self.rollout_temperature = float(rollout_temperature)
        self.max_rollout_steps = int(max_rollout_steps)

        self.policy_net = policy_net.to(self.device).eval()
        self.policy_encoder = policy_encoder

        self.value_net = value_net.to(self.device).eval() if value_net is not None else None
        self.value_encoder = value_encoder or policy_encoder

        self.rollout_net = (
            rollout_net.to(self.rollout_device).eval() if rollout_net is not None else None
        )
        self.rollout_encoder = rollout_encoder or policy_encoder

        self._share_policy_value_enc = _same_encoder(self.policy_encoder, self.value_encoder)

    @classmethod
    def from_config(cls, cfg: MCTSConfig) -> "AlphaGoEvaluator":
        """`MCTSConfig`의 체크포인트 경로에서 학습된 네트워크들을 로드합니다."""
        device = resolve_device(cfg.device)
        rollout_device = resolve_device(cfg.rollout_device)

        policy_net, policy_ckpt = PolicyNetwork.from_checkpoint(
            cfg.policy_checkpoint, map_location=device
        )
        policy_encoder = _encoder_from_ckpt(policy_ckpt)

        value_net: ValueNetwork | None = None
        value_encoder: StateEncoder | None = None
        if cfg.mixing_lambda < 1.0 and cfg.value_checkpoint is not None:
            value_net, value_ckpt = ValueNetwork.from_checkpoint(
                cfg.value_checkpoint, map_location=device
            )
            value_encoder = _encoder_from_ckpt(value_ckpt)

        rollout_net: RolloutPolicyNetwork | None = None
        rollout_encoder: StateEncoder | None = None
        if cfg.mixing_lambda > 0.0 and cfg.rollout_checkpoint is not None:
            rollout_net, rollout_ckpt = RolloutPolicyNetwork.from_checkpoint(
                cfg.rollout_checkpoint, map_location=rollout_device
            )
            rollout_encoder = _encoder_from_ckpt(rollout_ckpt)

        return cls(
            policy_net=policy_net,
            policy_encoder=policy_encoder,
            value_net=value_net,
            value_encoder=value_encoder,
            rollout_net=rollout_net,
            rollout_encoder=rollout_encoder,
            device=device,
            rollout_device=rollout_device,
            mixing_lambda=cfg.mixing_lambda,
            policy_temperature=cfg.policy_temperature,
            rollout_temperature=cfg.rollout_temperature,
            max_rollout_steps=cfg.max_rollout_steps,
        )

    def _to_tensor(self, state_np: np.ndarray, device: torch.device) -> torch.Tensor:
        return torch.from_numpy(state_np).unsqueeze(0).to(device, non_blocking=False)

    @torch.inference_mode()
    def predict_policy(
        self,
        env: RenjuEnv,
        legal_mask: np.ndarray,
        encoded_state: np.ndarray | None = None,
    ) -> np.ndarray:
        """현재 상태의 합법수 사전 확률 분포 `float32[225]`를 반환합니다."""
        if not np.any(legal_mask):
            return np.zeros(NUM_CELLS, dtype=np.float32)

        state_np = encoded_state if encoded_state is not None else self.policy_encoder.encode_env(env)
        x = self._to_tensor(state_np, self.device)
        logits = self.policy_net(x).squeeze(0)
        if self.policy_temperature != 1.0:
            logits = logits / self.policy_temperature

        mask_t = torch.from_numpy(legal_mask).to(self.device)
        logits = logits.masked_fill(~mask_t, float("-inf"))
        probs = F.softmax(logits, dim=-1).cpu().numpy().astype(np.float32, copy=False)
        return probs

    @torch.inference_mode()
    def predict_value(
        self,
        env: RenjuEnv,
        encoded_state: np.ndarray | None = None,
    ) -> float:
        """Value Network로 현재 차례 플레이어 기준 승률 `[-1, 1]`을 추정합니다."""
        if self.value_net is None:
            raise RuntimeError("Value Network가 로드되지 않았습니다.")
        state_np = encoded_state if encoded_state is not None else self.value_encoder.encode_env(env)
        x = self._to_tensor(state_np, self.device)
        val = self.value_net(x).item()
        return float(val)

    @torch.inference_mode()
    def _sample_rollout_action(
        self,
        sim: RenjuEnv,
        rng: np.random.Generator,
    ) -> int | None:
        """RolloutPolicyNetwork로 합법수를 빠르게 샘플링합니다.

        흑 차례에는 빈 칸 기준 샘플링 후 금수일 때만 기각(rejection sampling)하여
        매 스텝 전체 보드 금수 검사를 피하면서 렌주 규칙을 100% 준수합니다.
        """
        assert self.rollout_net is not None
        empty_mask = (sim.board == EMPTY).reshape(-1)
        if not np.any(empty_mask):
            return None

        state_np = self.rollout_encoder.encode_env(sim)
        x = self._to_tensor(state_np, self.rollout_device)
        logits = self.rollout_net(x).squeeze(0).cpu().numpy().astype(np.float64, copy=False)

        if self.rollout_temperature != 1.0:
            logits = logits / self.rollout_temperature

        logits[~empty_mask] = -np.inf
        max_logit = float(np.max(logits))
        if not np.isfinite(max_logit):
            return None

        weights = np.exp(logits - max_logit)
        weights[~empty_mask] = 0.0

        # 백 차례는 모든 빈 칸이 합법수
        if sim.current_player == WHITE:
            total = float(weights.sum())
            if total <= 0.0:
                return int(rng.choice(np.flatnonzero(empty_mask)))
            probs = weights / total
            return int(rng.choice(NUM_CELLS, p=probs))

        # 흑 차례: 기각 샘플링으로 금수 회피 (최대 8회 시도 후 정확한 legal_mask 폴백)
        for _ in range(8):
            total = float(weights.sum())
            if total <= 0.0:
                break
            probs = weights / total
            action = int(rng.choice(NUM_CELLS, p=probs))
            r, c = divmod(action, BOARD_SIZE)
            if not sim.is_forbidden(r, c):
                return action
            weights[action] = 0.0

        legal_mask = sim.get_legal_mask()
        if not np.any(legal_mask):
            return None
        weights[~legal_mask] = 0.0
        total = float(weights.sum())
        if total <= 0.0:
            return int(rng.choice(np.flatnonzero(legal_mask)))
        probs = weights / total
        return int(rng.choice(NUM_CELLS, p=probs))

    def run_rollout(self, env: RenjuEnv, rng: np.random.Generator) -> float:
        """리프 상태 `env`에서 Rollout Policy로 종료까지 시뮬레이션하여 승패 `{-1, 0, +1}`를 반환합니다.

        반환값은 리프 진입 시점의 `env.current_player` 기준입니다.
        """
        if self.rollout_net is None:
            raise RuntimeError("Rollout Policy Network가 로드되지 않았습니다.")

        root_player = env.current_player
        sim = env.clone()

        steps = 0
        while not sim.done and steps < self.max_rollout_steps:
            action = self._sample_rollout_action(sim, rng)
            if action is None:
                # 흑에게 합법수가 전혀 없는 드문 경우(모든 빈 칸이 금수) -> 백 승리 처리
                sim.done = True
                sim.winner = -sim.current_player if sim.current_player == BLACK else EMPTY
                break
            sim.step(action, check_legal=False)
            steps += 1

        if not sim.done or sim.winner == EMPTY:
            return 0.0
        return 1.0 if sim.winner == root_player else -1.0

    def evaluate_and_expand(
        self,
        env: RenjuEnv,
        legal_mask: np.ndarray,
        rng: np.random.Generator,
        *,
        need_policy: bool = True,
    ) -> tuple[np.ndarray | None, float]:
        """리프 상태에서 사전 확률(선택)과 AlphaGo 1 혼합 가치 `V(s_L)`를 함께 계산합니다.

        Policy와 Value 인코더가 동일하면 상태 인코딩을 1회만 수행합니다.
        """
        if env.done:
            return None, terminal_value(env)

        encoded: np.ndarray | None = None
        if need_policy or self.mixing_lambda < 1.0:
            encoded = self.policy_encoder.encode_env(env)

        priors: np.ndarray | None = None
        if need_policy:
            priors = self.predict_policy(env, legal_mask, encoded_state=encoded)

        v_net = 0.0
        if self.mixing_lambda < 1.0:
            val_encoded = encoded if self._share_policy_value_enc else None
            v_net = self.predict_value(env, encoded_state=val_encoded)

        z_roll = 0.0
        if self.mixing_lambda > 0.0:
            z_roll = self.run_rollout(env, rng)

        leaf_value = (1.0 - self.mixing_lambda) * v_net + self.mixing_lambda * z_roll
        return priors, float(leaf_value)
