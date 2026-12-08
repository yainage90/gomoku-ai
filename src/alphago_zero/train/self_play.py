"""BatchedAlphaGoZeroMCTS 기반 고속 자가 대국(Self-Play) 데이터 생성 엔진."""

from dataclasses import dataclass
import time

import numpy as np

from src.alphago_zero.mcts.evaluator import DualHeadEvaluator
from src.alphago_zero.mcts.node import ZeroMCTSNode
from src.alphago_zero.mcts.search import BatchedAlphaGoZeroMCTS
from src.env.renju import BLACK, BOARD_SIZE, EMPTY, NUM_CELLS, WHITE, RenjuEnv


@dataclass
class SelfPlayResult:
    """한 이터레이션의 자가 대국으로 수집된 학습 샘플과 대국 통계."""

    states: np.ndarray        # uint8[N, C, 15, 15]
    policies: np.ndarray      # float32[N, 225]
    values: np.ndarray        # float32[N]
    num_games: int
    black_wins: int
    white_wins: int
    draws: int
    resigned_games: int
    false_positive_resigns: int
    total_positions: int
    avg_moves: float
    elapsed_sec: float
    limited_games: int = 0    # VCF/VCT 필승 탐색을 끈 '전술 제한' 판 수


def run_self_play_games(
    evaluator: DualHeadEvaluator,
    num_games: int,
    *,
    batch_games: int = 64,
    num_simulations: int = 200,
    c_puct: float = 1.5,
    dirichlet_alpha: float = 0.15,
    dirichlet_epsilon: float = 0.25,
    temp_threshold: int = 24,
    random_opening_prob: float = 0.0,
    resign_threshold: float | None = None,
    resign_consecutive_moves: int = 3,
    resign_disable_prob: float = 0.1,
    seed: int | None = None,
) -> SelfPlayResult:
    """`evaluator`를 사용해 `num_games`판의 AlphaGo Zero 자가 대국을 배치 병렬로 수행합니다."""
    start_t = time.perf_counter()
    rng = np.random.default_rng(seed)
    mcts = BatchedAlphaGoZeroMCTS(
        evaluator=evaluator,
        c_puct=c_puct,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_epsilon=dirichlet_epsilon,
        seed=int(rng.integers(0, 2**31 - 1)),
    )

    all_states: list[np.ndarray] = []
    all_policies: list[np.ndarray] = []
    all_values: list[np.ndarray] = []

    black_wins = 0
    white_wins = 0
    draws = 0
    resigned_games = 0
    false_positive_resigns = 0
    total_moves = 0

    games_left = num_games
    while games_left > 0:
        cur_batch = min(batch_games, games_left)
        games_left -= cur_batch

        envs = [RenjuEnv() for _ in range(cur_batch)]
        roots = [ZeroMCTSNode(to_play=BLACK) for _ in range(cur_batch)]
        if random_opening_prob > 0.0:
            center = BOARD_SIZE // 2
            center_act = center * BOARD_SIZE + center
            adj_offsets = [
                (dr, dc)
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if not (dr == 0 and dc == 0)
            ]
            box5 = [
                r * BOARD_SIZE + c
                for r in range(center - 2, center + 3)
                for c in range(center - 2, center + 3)
            ]
            for gid in range(cur_batch):
                if rng.random() < random_opening_prob:
                    dr, dc = adj_offsets[int(rng.integers(0, len(adj_offsets)))]
                    m2 = (center + dr) * BOARD_SIZE + (center + dc)
                    candidates3 = [a for a in box5 if a != center_act and a != m2]
                    m3 = candidates3[int(rng.integers(0, len(candidates3)))]
                    env = envs[gid]
                    env.step(center_act, check_legal=False)
                    env.step(m2, check_legal=False)
                    env.step(m3, check_legal=False)
                    roots[gid] = ZeroMCTSNode(to_play=env.current_player)
        # 각 게임별 궤적: (state_uint8, policy_f32, current_player)
        trajectories: list[list[tuple[np.ndarray, np.ndarray, int]]] = [
            [] for _ in range(cur_batch)
        ]
        resign_disabled = [
            bool(rng.random() < resign_disable_prob) for _ in range(cur_batch)
        ]
        # 흑/백 플레이어별로 연속 저평가 횟수를 독립 추적
        low_val_streak: list[dict[int, int]] = [
            {BLACK: 0, WHITE: 0} for _ in range(cur_batch)
        ]
        would_have_resigned_by: list[int | None] = [None for _ in range(cur_batch)]
        active_ids = list(range(cur_batch))

        while active_ids:
            # 합법수 없는 교착 상태 선제 처리
            still_active: list[int] = []
            for gid in active_ids:
                env = envs[gid]
                if env.done:
                    continue
                if not np.any(env.get_legal_mask()):
                    env.done = True
                    env.winner = -env.current_player if env.current_player == BLACK else EMPTY
                    continue
                still_active.append(gid)

            if not still_active:
                break

            active_envs = [envs[gid] for gid in still_active]
            active_roots = [roots[gid] for gid in still_active]

            mcts.search_batch(
                active_envs,
                active_roots,
                num_simulations=num_simulations,
                add_dirichlet_noise=True,
            )

            next_active: list[int] = []
            for gid in still_active:
                env = envs[gid]
                root = roots[gid]
                cur_player = env.current_player

                # 기권 조건 평가 (옵션 활성화 시, 플레이어별 연속 저평가 횟수 추적)
                if resign_threshold is not None and len(env.move_history) >= 10:
                    player_streaks = low_val_streak[gid]
                    if root.root_value() < resign_threshold:
                        player_streaks[cur_player] += 1
                    else:
                        player_streaks[cur_player] = 0

                    if player_streaks[cur_player] >= resign_consecutive_moves:
                        if resign_disabled[gid]:
                            if would_have_resigned_by[gid] is None:
                                would_have_resigned_by[gid] = cur_player
                        else:
                            env.done = True
                            env.winner = -cur_player
                            resigned_games += 1
                            continue

                # 현재 상태 및 MCTS 정규화 방문 분포(tau=1) 기록
                state_u8 = evaluator.encoder.encode_env_uint8(env)
                pi = root.get_policy_target()
                trajectories[gid].append((state_u8, pi, cur_player))

                # 온도 스케줄에 따라 착수 선택
                temp = 1.0 if len(env.move_history) < temp_threshold else 0.0
                action, _ = root.sample_action(temp, rng)
                env.step(action, check_legal=False)

                if not env.done:
                    child = root.children.get(action)
                    if child is not None and child.to_play == env.current_player:
                        child.clear_dirichlet_noise()
                        roots[gid] = child
                    else:
                        roots[gid] = ZeroMCTSNode(to_play=env.current_player)
                    next_active.append(gid)

            active_ids = next_active

        # 배치 내 완료된 게임들의 최종 승패 라벨링
        for gid in range(cur_batch):
            env = envs[gid]
            winner = env.winner
            total_moves += len(env.move_history)

            if winner == BLACK:
                black_wins += 1
            elif winner == WHITE:
                white_wins += 1
            else:
                draws += 1

            if (
                would_have_resigned_by[gid] is not None
                and winner == would_have_resigned_by[gid]
            ):
                false_positive_resigns += 1

            traj = trajectories[gid]
            if not traj:
                continue

            g_states = np.stack([t[0] for t in traj], axis=0)
            g_policies = np.stack([t[1] for t in traj], axis=0)
            g_values = np.array(
                [0.0 if winner == EMPTY else (1.0 if winner == t[2] else -1.0) for t in traj],
                dtype=np.float32,
            )
            all_states.append(g_states)
            all_policies.append(g_policies)
            all_values.append(g_values)

    elapsed = time.perf_counter() - start_t
    if all_states:
        states_cat = np.concatenate(all_states, axis=0)
        policies_cat = np.concatenate(all_policies, axis=0)
        values_cat = np.concatenate(all_values, axis=0)
    else:
        c = evaluator.encoder.num_channels
        states_cat = np.empty((0, c, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
        policies_cat = np.empty((0, NUM_CELLS), dtype=np.float32)
        values_cat = np.empty((0,), dtype=np.float32)

    return SelfPlayResult(
        states=states_cat,
        policies=policies_cat,
        values=values_cat,
        num_games=num_games,
        black_wins=black_wins,
        white_wins=white_wins,
        draws=draws,
        resigned_games=resigned_games,
        false_positive_resigns=false_positive_resigns,
        total_positions=len(values_cat),
        avg_moves=(total_moves / num_games) if num_games > 0 else 0.0,
        elapsed_sec=elapsed,
    )


class _PoolGame:
    """연속 자가 대국 풀의 한 슬롯: 진행 중인 게임 상태와 궤적."""

    __slots__ = (
        "env",
        "root",
        "trajectory",
        "resign_disabled",
        "low_val_streak",
        "would_have_resigned_by",
        "resigned",
        "limited_tactics",
    )

    def __init__(
        self,
        env: RenjuEnv,
        root: ZeroMCTSNode,
        resign_disabled: bool,
        limited_tactics: bool = False,
    ) -> None:
        self.limited_tactics = limited_tactics
        self.env = env
        self.root = root
        self.trajectory: list[tuple[np.ndarray, np.ndarray, int]] = []
        self.resign_disabled = resign_disabled
        self.low_val_streak: dict[int, int] = {BLACK: 0, WHITE: 0}
        self.would_have_resigned_by: int | None = None
        self.resigned = False


class SelfPlayPool:
    """이터레이션 경계를 넘어 `batch_games`개 슬롯을 항상 채워 두는 연속 자가 대국 풀.

    기존 `run_self_play_games`는 배치의 마지막 몇 판이 끝날 때까지 GPU 배치가 1~3까지
    줄어드는 꼬리 구간이 자가 대국 시간의 절반가량을 차지했습니다. 이 풀은 끝난 슬롯을 즉시
    새 게임으로 채우고, `run()` 호출마다 `num_games`판이 *완료*되면 반환하며, 미완료 게임은
    다음 호출로 이월합니다. (AlphaZero의 비동기 자가 대국과 같이 한 게임이 여러 모델 버전에
    걸쳐 진행될 수 있습니다.) `model_version`이 바뀌면 진행 중 게임의 탐색 트리는 버립니다.
    """

    def __init__(
        self,
        *,
        batch_games: int = 64,
        num_simulations: int = 200,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.15,
        dirichlet_epsilon: float = 0.25,
        temp_threshold: int = 24,
        random_opening_prob: float = 0.0,
        resign_threshold: float | None = None,
        resign_consecutive_moves: int = 3,
        resign_disable_prob: float = 0.1,
        limited_tactics_prob: float = 0.0,
    ) -> None:
        self.batch_games = int(batch_games)
        # 이 확률로 VCF/VCT 필승 탐색을 끈 판을 둠: 상대가 필승 수순을 놓칠 수 있는 데이터로
        # 가치망이 '쉽게 지는 국면'과 '버티면 어려운 국면'을 구분하도록 함
        self.limited_tactics_prob = float(limited_tactics_prob)
        self.num_simulations = int(num_simulations)
        self.c_puct = float(c_puct)
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.dirichlet_epsilon = float(dirichlet_epsilon)
        self.temp_threshold = int(temp_threshold)
        self.random_opening_prob = float(random_opening_prob)
        self.resign_threshold = resign_threshold
        self.resign_consecutive_moves = int(resign_consecutive_moves)
        self.resign_disable_prob = float(resign_disable_prob)
        self.games: list[_PoolGame] = []
        self._done_carry: list[_PoolGame] = []  # 직전 호출에서 num_games를 초과해 끝난 게임
        self._model_version: object = None
        self.rng = np.random.default_rng()

        center = BOARD_SIZE // 2
        self._center_act = center * BOARD_SIZE + center
        self._adj_actions = [
            (center + dr) * BOARD_SIZE + (center + dc)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if not (dr == 0 and dc == 0)
        ]
        self._box5 = [
            r * BOARD_SIZE + c
            for r in range(center - 2, center + 3)
            for c in range(center - 2, center + 3)
        ]

    @property
    def num_in_progress(self) -> int:
        return len(self.games)

    def _new_game(self) -> _PoolGame:
        rng = self.rng
        env = RenjuEnv()
        if self.random_opening_prob > 0.0 and rng.random() < self.random_opening_prob:
            m2 = self._adj_actions[int(rng.integers(0, len(self._adj_actions)))]
            candidates3 = [a for a in self._box5 if a != self._center_act and a != m2]
            m3 = candidates3[int(rng.integers(0, len(candidates3)))]
            env.step(self._center_act, check_legal=False)
            env.step(m2, check_legal=False)
            env.step(m3, check_legal=False)
        resign_disabled = bool(rng.random() < self.resign_disable_prob)
        limited = bool(self.limited_tactics_prob > 0.0 and rng.random() < self.limited_tactics_prob)
        return _PoolGame(env, ZeroMCTSNode(to_play=env.current_player), resign_disabled, limited)

    def run(
        self,
        evaluator: DualHeadEvaluator,
        num_games: int,
        *,
        seed: int | None = None,
        model_version: object = None,
    ) -> SelfPlayResult:
        """`num_games`판 이상이 완료될 때까지 자가 대국을 진행하고 완료된 게임의 샘플을 반환합니다."""
        start_t = time.perf_counter()
        self.rng = np.random.default_rng(seed)
        rng = self.rng
        mcts = BatchedAlphaGoZeroMCTS(
            evaluator=evaluator,
            c_puct=self.c_puct,
            dirichlet_alpha=self.dirichlet_alpha,
            dirichlet_epsilon=self.dirichlet_epsilon,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        if model_version != self._model_version:
            # 모델이 바뀌면 이전 모델의 사전확률/가치가 쌓인 트리는 버리고 새로 탐색
            for g in self.games:
                g.root = ZeroMCTSNode(to_play=g.env.current_player)
            self._model_version = model_version

        finished: list[_PoolGame] = self._done_carry
        self._done_carry = []
        encoder = evaluator.encoder

        while len(finished) < num_games:
            while len(self.games) < self.batch_games:
                self.games.append(self._new_game())

            # 합법수 없는 교착 상태 선제 처리
            active: list[_PoolGame] = []
            for g in self.games:
                env = g.env
                if not env.done and not np.any(env.get_legal_mask()):
                    env.done = True
                    env.winner = -env.current_player if env.current_player == BLACK else EMPTY
                if env.done:
                    finished.append(g)
                else:
                    active.append(g)
            if len(active) != len(self.games):
                self.games = active
                continue

            mcts.search_batch(
                [g.env for g in active],
                [g.root for g in active],
                num_simulations=self.num_simulations,
                add_dirichlet_noise=True,
                limited_tactics=[g.limited_tactics for g in active],
            )

            still: list[_PoolGame] = []
            for g in active:
                env = g.env
                root = g.root
                cur_player = env.current_player

                if self.resign_threshold is not None and len(env.move_history) >= 10:
                    streaks = g.low_val_streak
                    if root.root_value() < self.resign_threshold:
                        streaks[cur_player] += 1
                    else:
                        streaks[cur_player] = 0
                    if streaks[cur_player] >= self.resign_consecutive_moves:
                        if g.resign_disabled:
                            if g.would_have_resigned_by is None:
                                g.would_have_resigned_by = cur_player
                        else:
                            env.done = True
                            env.winner = -cur_player
                            g.resigned = True
                            finished.append(g)
                            continue

                state_u8 = encoder.encode_env_uint8(env)
                pi = root.get_policy_target()
                g.trajectory.append((state_u8, pi, cur_player))

                temp = 1.0 if len(env.move_history) < self.temp_threshold else 0.0
                action, _ = root.sample_action(temp, rng)
                env.step(action, check_legal=False)

                if env.done:
                    finished.append(g)
                    continue
                child = root.children.get(action)
                if child is not None and child.to_play == env.current_player:
                    child.clear_dirichlet_noise()
                    g.root = child
                else:
                    g.root = ZeroMCTSNode(to_play=env.current_player)
                still.append(g)
            self.games = still

        # 정확히 num_games판만 반환하고 초과분은 다음 호출로 이월
        self._done_carry = finished[num_games:]
        finished = finished[:num_games]
        resigned_games = sum(1 for g in finished if g.resigned)
        limited_games = sum(1 for g in finished if g.limited_tactics)

        # 완료된 게임 라벨링
        all_states: list[np.ndarray] = []
        all_policies: list[np.ndarray] = []
        all_values: list[np.ndarray] = []
        black_wins = white_wins = draws = false_positive_resigns = total_moves = 0
        for g in finished:
            winner = g.env.winner
            total_moves += len(g.env.move_history)
            if winner == BLACK:
                black_wins += 1
            elif winner == WHITE:
                white_wins += 1
            else:
                draws += 1
            if g.would_have_resigned_by is not None and winner == g.would_have_resigned_by:
                false_positive_resigns += 1
            traj = g.trajectory
            if not traj:
                continue
            all_states.append(np.stack([t[0] for t in traj], axis=0))
            all_policies.append(np.stack([t[1] for t in traj], axis=0))
            all_values.append(
                np.array(
                    [0.0 if winner == EMPTY else (1.0 if winner == t[2] else -1.0) for t in traj],
                    dtype=np.float32,
                )
            )

        elapsed = time.perf_counter() - start_t
        if all_states:
            states_cat = np.concatenate(all_states, axis=0)
            policies_cat = np.concatenate(all_policies, axis=0)
            values_cat = np.concatenate(all_values, axis=0)
        else:
            c = encoder.num_channels
            states_cat = np.empty((0, c, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
            policies_cat = np.empty((0, NUM_CELLS), dtype=np.float32)
            values_cat = np.empty((0,), dtype=np.float32)

        n_done = len(finished)
        return SelfPlayResult(
            states=states_cat,
            policies=policies_cat,
            values=values_cat,
            num_games=n_done,
            black_wins=black_wins,
            white_wins=white_wins,
            draws=draws,
            resigned_games=resigned_games,
            false_positive_resigns=false_positive_resigns,
            total_positions=len(values_cat),
            avg_moves=(total_moves / n_done) if n_done > 0 else 0.0,
            elapsed_sec=elapsed,
            limited_games=limited_games,
        )
