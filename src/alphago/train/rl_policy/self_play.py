"""배치 단위 자가 대국(Self-Play) 및 모델 간 대국 평가 엔진."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src.alphago.features import StateEncoder
from src.alphago.train.sl_policy.model import PolicyNetwork
from src.env.renju import BLACK, EMPTY, NUM_CELLS, WHITE, RenjuEnv


@dataclass
class SelfPlayBatch:
    """RL 정책 업데이트용 궤적(trajectory) 배치와 대국 통계."""

    states: np.ndarray        # float32[N, C, 15, 15]
    actions: np.ndarray       # int64[N]
    legal_masks: np.ndarray   # bool[N, 225]
    rewards: np.ndarray       # float32[N]  (+1 승, -1 패, 0 무)
    colors: np.ndarray        # int8[N]     (BLACK=1, WHITE=-1)
    num_games: int
    wins: int
    losses: int
    draws: int
    black_wins: int
    white_wins: int
    avg_moves: float


@dataclass
class BatchMatchResult:
    """두 정책 모델 간 배치 대국 평가 결과."""

    num_games: int
    wins: int
    losses: int
    draws: int
    black_wins: int
    black_games: int
    white_wins: int
    white_games: int
    avg_moves: float

    @property
    def win_rate(self) -> float:
        if self.num_games == 0:
            return 0.0
        return (self.wins + 0.5 * self.draws) / self.num_games


@torch.inference_mode()
def _sample_actions(
    model: PolicyNetwork,
    states_np: np.ndarray,
    legal_masks_np: np.ndarray,
    device: torch.device,
    *,
    temperature: float = 1.0,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    """배치 상태에서 합법수 마스크를 적용해 착수를 샘플링합니다."""
    states = torch.from_numpy(states_np).to(device, non_blocking=True)
    legal_masks = torch.from_numpy(legal_masks_np).to(device, non_blocking=True)

    use_autocast = amp_dtype is not None
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
        logits = model(states)

    logits = logits.float().masked_fill(~legal_masks, float("-inf"))

    if temperature <= 1e-6:
        actions = logits.argmax(dim=-1)
    else:
        if temperature != 1.0:
            logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        actions = torch.multinomial(probs, num_samples=1).squeeze(-1)

    return actions.cpu().numpy()


def _advance_game_no_legal(env: RenjuEnv) -> None:
    """합법수가 없는 경우(예: 모든 빈 칸이 흑 금수) 게임을 종료 처리합니다."""
    env.done = True
    if np.any(env.board == EMPTY):
        # 빈 칸이 남았으나 현재 플레이어(흑)가 둘 곳이 없으므로 상대(백) 승리
        env.winner = -env.current_player
    else:
        env.winner = EMPTY


def play_self_play_batch(
    rl_model: PolicyNetwork,
    opponent_model: PolicyNetwork,
    encoder: StateEncoder,
    *,
    num_games: int,
    device: torch.device,
    temperature: float = 1.0,
    opponent_temperature: float = 1.0,
    amp_dtype: torch.dtype | None = None,
    max_moves: int = NUM_CELLS,
) -> SelfPlayBatch:
    """`rl_model`과 `opponent_model` 간 `num_games` 판을 병렬로 대국하고 RL 궤적을 수집합니다.

    절반은 `rl_model`이 흑(BLACK), 절반은 백(WHITE)으로 대국합니다.
    """
    rl_model.eval()
    opponent_model.eval()

    envs = [RenjuEnv() for _ in range(num_games)]
    # 짝수 인덱스 게임은 RL이 흑, 홀수 인덱스 게임은 RL이 백
    rl_colors = np.array([BLACK if (i % 2 == 0) else WHITE for i in range(num_games)], dtype=np.int8)

    # 게임별 RL 착수 기록 버퍼
    game_states: list[list[np.ndarray]] = [[] for _ in range(num_games)]
    game_actions: list[list[int]] = [[] for _ in range(num_games)]
    game_masks: list[list[np.ndarray]] = [[] for _ in range(num_games)]

    active_indices = list(range(num_games))

    while active_indices:
        rl_turn_idx: list[int] = []
        opp_turn_idx: list[int] = []
        rl_states_list: list[np.ndarray] = []
        rl_masks_list: list[np.ndarray] = []
        opp_states_list: list[np.ndarray] = []
        opp_masks_list: list[np.ndarray] = []

        still_active: list[int] = []
        for gi in active_indices:
            env = envs[gi]
            if env.done or len(env.move_history) >= max_moves:
                env.done = True
                continue

            legal_mask = env.get_legal_mask()
            if not np.any(legal_mask):
                _advance_game_no_legal(env)
                continue

            state = encoder.encode_env(env)
            still_active.append(gi)

            if env.current_player == rl_colors[gi]:
                rl_turn_idx.append(gi)
                rl_states_list.append(state)
                rl_masks_list.append(legal_mask)
            else:
                opp_turn_idx.append(gi)
                opp_states_list.append(state)
                opp_masks_list.append(legal_mask)

        if not still_active:
            break

        if rl_turn_idx:
            rl_states_np = np.stack(rl_states_list, axis=0)
            rl_masks_np = np.stack(rl_masks_list, axis=0)
            rl_actions_np = _sample_actions(
                rl_model,
                rl_states_np,
                rl_masks_np,
                device,
                temperature=temperature,
                amp_dtype=amp_dtype,
            )
            for k, gi in enumerate(rl_turn_idx):
                act = int(rl_actions_np[k])
                game_states[gi].append(rl_states_list[k])
                game_actions[gi].append(act)
                game_masks[gi].append(rl_masks_list[k])
                envs[gi].step(act, check_legal=False)

        if opp_turn_idx:
            opp_states_np = np.stack(opp_states_list, axis=0)
            opp_masks_np = np.stack(opp_masks_list, axis=0)
            opp_actions_np = _sample_actions(
                opponent_model,
                opp_states_np,
                opp_masks_np,
                device,
                temperature=opponent_temperature,
                amp_dtype=amp_dtype,
            )
            for k, gi in enumerate(opp_turn_idx):
                act = int(opp_actions_np[k])
                envs[gi].step(act, check_legal=False)

        active_indices = [gi for gi in still_active if not envs[gi].done]

    # 결과 집계 및 궤적 평탄화
    all_states: list[np.ndarray] = []
    all_actions: list[int] = []
    all_masks: list[np.ndarray] = []
    all_rewards: list[float] = []
    all_colors: list[int] = []

    wins = 0
    losses = 0
    draws = 0
    black_wins = 0
    white_wins = 0
    total_moves = 0

    for gi, env in enumerate(envs):
        total_moves += len(env.move_history)
        rl_color = int(rl_colors[gi])
        winner = int(env.winner)

        if winner == EMPTY:
            reward = 0.0
            draws += 1
        elif winner == rl_color:
            reward = 1.0
            wins += 1
            if rl_color == BLACK:
                black_wins += 1
            else:
                white_wins += 1
        else:
            reward = -1.0
            losses += 1

        n_steps = len(game_actions[gi])
        if n_steps > 0:
            all_states.extend(game_states[gi])
            all_actions.extend(game_actions[gi])
            all_masks.extend(game_masks[gi])
            all_rewards.extend([reward] * n_steps)
            all_colors.extend([rl_color] * n_steps)

    if all_states:
        states_arr = np.stack(all_states, axis=0).astype(np.float32, copy=False)
        actions_arr = np.asarray(all_actions, dtype=np.int64)
        masks_arr = np.stack(all_masks, axis=0).astype(np.bool_, copy=False)
        rewards_arr = np.asarray(all_rewards, dtype=np.float32)
        colors_arr = np.asarray(all_colors, dtype=np.int8)
    else:
        states_arr = np.empty((0, encoder.num_channels, 15, 15), dtype=np.float32)
        actions_arr = np.empty((0,), dtype=np.int64)
        masks_arr = np.empty((0, NUM_CELLS), dtype=np.bool_)
        rewards_arr = np.empty((0,), dtype=np.float32)
        colors_arr = np.empty((0,), dtype=np.int8)

    return SelfPlayBatch(
        states=states_arr,
        actions=actions_arr,
        legal_masks=masks_arr,
        rewards=rewards_arr,
        colors=colors_arr,
        num_games=num_games,
        wins=wins,
        losses=losses,
        draws=draws,
        black_wins=black_wins,
        white_wins=white_wins,
        avg_moves=total_moves / max(num_games, 1),
    )


def evaluate_head_to_head(
    candidate_model: PolicyNetwork,
    baseline_model: PolicyNetwork,
    encoder: StateEncoder,
    *,
    num_games: int,
    device: torch.device,
    temperature: float = 0.5,
    amp_dtype: torch.dtype | None = None,
    max_moves: int = NUM_CELLS,
) -> BatchMatchResult:
    """`candidate_model`과 `baseline_model`을 흑/백 반반으로 대국시켜 승률을 측정합니다."""
    batch = play_self_play_batch(
        candidate_model,
        baseline_model,
        encoder,
        num_games=num_games,
        device=device,
        temperature=temperature,
        opponent_temperature=temperature,
        amp_dtype=amp_dtype,
        max_moves=max_moves,
    )
    black_games = (num_games + 1) // 2
    white_games = num_games - black_games
    return BatchMatchResult(
        num_games=num_games,
        wins=batch.wins,
        losses=batch.losses,
        draws=batch.draws,
        black_wins=batch.black_wins,
        black_games=black_games,
        white_wins=batch.white_wins,
        white_games=white_games,
        avg_moves=batch.avg_moves,
    )
