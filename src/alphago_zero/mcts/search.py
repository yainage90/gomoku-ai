"""AlphaGo Zero Monte Carlo Tree Search (단일 대국용 & 다중 게임 배치 병렬 탐색기).

Rollout 없이 단일 Dual-Head ResNet의 (P, v)만으로 트리를 확장·평가합니다:
    1. Selection  : PUCT 공식 Q(s, a) + c_puct * P(s, a) * sqrt(sum_b N(s, b)) / (1 + N(s, a))
    2. Expansion & Evaluation : 단일 forward로 사전 확률 P(s_L, a)와 가치 v(s_L) 동시 획득
    3. Backup     : 탐색 경로를 역전파하며 매 수마다 부호를 반전해 N, W 갱신
"""

from collections.abc import Sequence
import time

import numpy as np

from src.alphago_zero.mcts.config import ZeroMCTSConfig
from src.alphago_zero.mcts.evaluator import DualHeadEvaluator, terminal_value
from src.alphago_zero.mcts.node import ZeroMCTSNode
from src.common.player import SearchResult
from src.env.renju import (
    BLACK,
    NUM_CELLS,
    TAC_FORCED,
    TAC_LOSE,
    TAC_NONE,
    TAC_VCF_WIN,
    TAC_VCT_WIN,
    TAC_WIN_NOW,
    RenjuEnv,
)

# 전술 규칙 기본값 (말단: 대국 국면 기준 VCF 검출률 ~99% / ~30us, 루트: 실제 착수용 정밀 탐색)
DEFAULT_VCF_LEAF_DEPTH = 8
DEFAULT_VCF_LEAF_BUDGET = 300
DEFAULT_VCF_ROOT_DEPTH = 14
DEFAULT_VCF_ROOT_BUDGET = 20000
# VCT(4·열린 3 위협)는 국면당 수 ms로 비싸 루트(실제 착수)에서만 사용 (깊이 4: 대국 국면 기준 ~12ms)
DEFAULT_VCT_ROOT_DEPTH = 4
DEFAULT_VCT_ROOT_BUDGET = 10000


def tactical_override(
    env: RenjuEnv,
    legal_mask: np.ndarray,
    vcf_depth: int,
    vcf_budget: int,
    vct_depth: int = 0,
    vct_budget: int = 0,
) -> tuple[np.ndarray | None, float | None]:
    """전술 규칙으로 확장 후보와 가치를 덮어씁니다.

    반환 `(mask, value)`:
        - mask  : 확장할 후보수 마스크 (None이면 신경망 그대로)
        - value : 현재 차례 시점 확정 가치 (None이면 신경망 가치 사용)

    규칙:
        즉승(5목 자리)        -> 그 수만, 가치 +1
        상대 4 (막을 곳 1개)   -> 막는 수만, 가치는 신경망
        상대 5목 자리 2개 이상 / 막을 곳이 흑 금수 -> 가치 -1 (후보: 상대 5목 자리 중 합법수)
        VCF(연속 4) / VCT(4·열린 3) 필승 -> 첫 수만, 가치 +1
    """
    code, moves = env.tactics(vcf_depth, vcf_budget, vct_depth, vct_budget)
    if code == TAC_NONE:
        return None, None
    mask = np.zeros(NUM_CELLS, dtype=np.bool_)
    if moves:
        mask[moves] = True
    mask &= legal_mask
    if code == TAC_LOSE:
        if not mask.any():
            mask = legal_mask
        return mask, -1.0
    if not mask.any():  # 방어적 폴백 (정상적으로는 발생하지 않음)
        return None, None
    if code == TAC_FORCED:
        return mask, None
    if code in (TAC_WIN_NOW, TAC_VCF_WIN, TAC_VCT_WIN):
        return mask, 1.0
    return None, None


def _uniform_priors(mask: np.ndarray) -> np.ndarray:
    priors = np.zeros(NUM_CELLS, dtype=np.float32)
    priors[mask] = 1.0
    return priors


def _reexpand(node: ZeroMCTSNode, mask: np.ndarray, priors: np.ndarray) -> None:
    """루트를 새 후보 집합으로 다시 확장합니다 (기존 통계와 자식 폐기)."""
    node.children = {}
    node.total_visits = 0
    node.expand(mask, priors)


class AlphaGoZeroMCTS:
    """단일 대국(CLI / 웹)용 AlphaGo Zero MCTS 탐색기 (서브트리 재사용 지원)."""

    def __init__(
        self,
        evaluator: DualHeadEvaluator,
        config: ZeroMCTSConfig | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.config = config or ZeroMCTSConfig()
        self.rng = np.random.default_rng(self.config.seed)

        self._root: ZeroMCTSNode | None = None
        self._root_history: list[int] = []

    @classmethod
    def from_config(cls, config: ZeroMCTSConfig) -> "AlphaGoZeroMCTS":
        evaluator = DualHeadEvaluator.from_config(config)
        return cls(evaluator=evaluator, config=config)

    def reset(self) -> None:
        """보관 중인 탐색 트리를 초기화합니다."""
        self._root = None
        self._root_history = []

    def advance(self, action: int) -> None:
        """실제 착수된 `action`의 자식 노드를 새 루트로 승격해 트리를 재사용합니다."""
        if self._root is not None and action in self._root.children:
            self._root = self._root.children[action]
            self._root.clear_dirichlet_noise()
            self._root_history.append(int(action))
        else:
            self.reset()

    def _sync_root(self, env: RenjuEnv) -> ZeroMCTSNode:
        """현재 `env.move_history`와 내부 루트 노드를 동기화합니다."""
        history = env.move_history
        if self._root is not None:
            prefix_len = len(self._root_history)
            if history == self._root_history:
                return self._root
            if len(history) > prefix_len and history[:prefix_len] == self._root_history:
                node = self._root
                matched = True
                for act in history[prefix_len:]:
                    child = node.children.get(act)
                    if child is None:
                        matched = False
                        break
                    node = child
                if matched and node.to_play == env.current_player:
                    node.clear_dirichlet_noise()
                    self._root = node
                    self._root_history = history.copy()
                    return self._root

        self._root = ZeroMCTSNode(to_play=env.current_player)
        self._root_history = history.copy()
        return self._root

    def _ensure_root_expanded(
        self,
        root: ZeroMCTSNode,
        env: RenjuEnv,
        legal_mask: np.ndarray,
    ) -> None:
        override_mask = None
        if self.config.tactics:
            override_mask, _ = tactical_override(
                env,
                legal_mask,
                self.config.vcf_root_depth,
                self.config.vcf_root_budget,
                self.config.vct_root_depth,
                self.config.vct_root_budget,
            )
        if override_mask is not None:
            same = root.is_expanded and np.array_equal(
                root.legal_actions, np.flatnonzero(override_mask).astype(np.int32)
            )
            if not same:
                if int(override_mask.sum()) > 1:
                    # 인코더의 금수 채널은 실제 합법수 마스크로 계산해야 하므로 legal_mask로 평가
                    priors, _ = self.evaluator.evaluate_single(env, legal_mask)
                else:
                    priors = _uniform_priors(override_mask)
                _reexpand(root, override_mask, priors)
        elif not root.is_expanded:
            priors, _ = self.evaluator.evaluate_single(env, legal_mask)
            root.expand(legal_mask, priors)
        if self.config.dirichlet_epsilon > 0.0:
            root.apply_dirichlet_noise(
                alpha=self.config.dirichlet_alpha,
                epsilon=self.config.dirichlet_epsilon,
                rng=self.rng,
            )
        else:
            root.clear_dirichlet_noise()

    def _run_simulation(self, root: ZeroMCTSNode, env: RenjuEnv) -> None:
        sim_env = env.clone()
        node = root
        path: list[tuple[ZeroMCTSNode, int]] = []

        # 1. Selection
        while node.is_expanded and not sim_env.done and len(node.legal_actions) > 0:
            local_idx, action = node.select_action_idx(self.config.c_puct)
            path.append((node, local_idx))
            sim_env.step(action, check_legal=False)
            child = node.children.get(action)
            if child is None:
                child = ZeroMCTSNode(to_play=sim_env.current_player)
                node.children[action] = child
            node = child

        # 2. Expansion & Evaluation
        if sim_env.done:
            leaf_value = terminal_value(sim_env)
        else:
            legal_mask = sim_env.get_legal_mask()
            if not np.any(legal_mask):
                leaf_value = -1.0 if sim_env.current_player == BLACK else 0.0
            else:
                ov_mask, ov_value = (None, None)
                if self.config.tactics:
                    ov_mask, ov_value = tactical_override(
                        sim_env, legal_mask, self.config.vcf_leaf_depth, self.config.vcf_leaf_budget
                    )
                if ov_value is not None:
                    node.expand(ov_mask, _uniform_priors(ov_mask))
                    leaf_value = ov_value
                else:
                    priors, leaf_value = self.evaluator.evaluate_single(sim_env, legal_mask)
                    node.expand(legal_mask if ov_mask is None else ov_mask, priors)

        # 3. Backup
        value = leaf_value
        for parent, local_idx in reversed(path):
            value = -value
            parent.update_edge(local_idx, value)

    def search(
        self,
        env: RenjuEnv,
        *,
        num_simulations: int | None = None,
        time_limit: float | None = None,
        temperature: float | None = None,
    ) -> SearchResult:
        """현재 상태 `env`에서 MCTS 탐색을 수행하고 최적 착수와 통계를 반환합니다."""
        if env.done:
            raise ValueError("이미 종료된 게임에서는 탐색할 수 없습니다.")

        start_t = time.perf_counter()
        legal_mask = env.get_legal_mask()
        if not np.any(legal_mask):
            raise ValueError("현재 보드 상태에 합법수가 없습니다.")

        root = self._sync_root(env)
        self._ensure_root_expanded(root, env, legal_mask)

        if len(root.legal_actions) == 1:
            action = int(root.legal_actions[0])
            elapsed = time.perf_counter() - start_t
            return SearchResult(
                action=action,
                visit_distribution=root.get_policy_target(),
                q_value=0.0,
                win_rate=0.5,
                simulations=0,
                elapsed_sec=elapsed,
                top_moves=root.top_moves(1),
            )

        max_sims = self.config.num_simulations if num_simulations is None else num_simulations
        max_time = self.config.time_limit if time_limit is None else time_limit
        deadline = (start_t + max_time) if (max_time is not None and max_time > 0) else None

        sims_done = 0
        while True:
            if max_sims > 0 and sims_done >= max_sims:
                break
            if deadline is not None and sims_done > 0 and time.perf_counter() >= deadline:
                break
            self._run_simulation(root, env)
            sims_done += 1

        elapsed = time.perf_counter() - start_t
        temp = self.config.move_temperature if temperature is None else temperature
        action, q_value = root.sample_action(temp, self.rng)
        win_rate = 0.5 * (q_value + 1.0)

        return SearchResult(
            action=action,
            visit_distribution=root.get_policy_target(),
            q_value=q_value,
            win_rate=win_rate,
            simulations=sims_done,
            elapsed_sec=elapsed,
            top_moves=root.top_moves(5),
        )


class BatchedAlphaGoZeroMCTS:
    """다수 게임의 리프 평가를 1회 GPU 배치 추론으로 묶어 고속 탐색하는 Self-Play/Arena용 MCTS."""

    def __init__(
        self,
        evaluator: DualHeadEvaluator,
        *,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.15,
        dirichlet_epsilon: float = 0.25,
        seed: int | None = None,
        tactics: bool = True,
        vcf_leaf_depth: int = DEFAULT_VCF_LEAF_DEPTH,
        vcf_leaf_budget: int = DEFAULT_VCF_LEAF_BUDGET,
        vcf_root_depth: int = DEFAULT_VCF_ROOT_DEPTH,
        vcf_root_budget: int = DEFAULT_VCF_ROOT_BUDGET,
        vct_root_depth: int = DEFAULT_VCT_ROOT_DEPTH,
        vct_root_budget: int = DEFAULT_VCT_ROOT_BUDGET,
    ) -> None:
        self.evaluator = evaluator
        self.c_puct = float(c_puct)
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.dirichlet_epsilon = float(dirichlet_epsilon)
        self.rng = np.random.default_rng(seed)
        self.tactics = bool(tactics)
        self.vcf_leaf_depth = int(vcf_leaf_depth)
        self.vcf_leaf_budget = int(vcf_leaf_budget)
        self.vcf_root_depth = int(vcf_root_depth)
        self.vcf_root_budget = int(vcf_root_budget)
        self.vct_root_depth = int(vct_root_depth)
        self.vct_root_budget = int(vct_root_budget)

    def search_batch(
        self,
        envs: Sequence[RenjuEnv],
        roots: Sequence[ZeroMCTSNode],
        *,
        num_simulations: int,
        add_dirichlet_noise: bool = False,
        limited_tactics: Sequence[bool] | None = None,
    ) -> list[ZeroMCTSNode]:
        """활성 게임 `envs`와 대응 루트 `roots`에 대해 락스텝으로 `num_simulations`회 배치 MCTS를 수행합니다.

        `limited_tactics[i]`가 참인 게임은 VCF/VCT 필승 탐색을 끄고(루트·말단 모두)
        즉승 / 상대 4 방어 / 패배 확정 판정만 사용합니다.
        """
        n_games = len(envs)
        if n_games == 0:
            return []
        limited = [False] * n_games if limited_tactics is None else [bool(x) for x in limited_tactics]
        if len(limited) != n_games:
            raise ValueError("limited_tactics 길이가 게임 수와 다릅니다.")

        # 1. 합법수가 있는 루트를 선별하고 미확장 루트를 배치 추론
        active_indices: list[int] = []
        eval_roots: list[ZeroMCTSNode] = []
        eval_envs: list[RenjuEnv] = []
        eval_masks: list[np.ndarray] = []
        eval_expand_masks: list[np.ndarray] = []
        for i, env in enumerate(envs):
            mask = env.get_legal_mask()
            if not np.any(mask):
                continue
            active_indices.append(i)
            root = roots[i]
            expand_mask = mask
            if self.tactics:
                if limited[i]:
                    ov_mask, _ = tactical_override(env, mask, 0, 0, 0, 0)
                else:
                    ov_mask, _ = tactical_override(
                        env,
                        mask,
                        self.vcf_root_depth,
                        self.vcf_root_budget,
                        self.vct_root_depth,
                        self.vct_root_budget,
                    )
                if ov_mask is not None:
                    same = root.is_expanded and np.array_equal(
                        root.legal_actions, np.flatnonzero(ov_mask).astype(np.int32)
                    )
                    if not same:
                        if int(ov_mask.sum()) > 1:
                            root.children = {}
                            root.total_visits = 0
                            root.is_expanded = False
                            expand_mask = ov_mask
                        else:
                            _reexpand(root, ov_mask, _uniform_priors(ov_mask))
                            continue
                    else:
                        continue
            if not root.is_expanded:
                eval_roots.append(root)
                eval_envs.append(env)
                eval_masks.append(mask)
                eval_expand_masks.append(expand_mask)

        if eval_envs:
            priors_batch, _ = self.evaluator.evaluate_batch(eval_envs, eval_masks)
            for root, emask, priors in zip(eval_roots, eval_expand_masks, priors_batch):
                root.expand(emask, priors)

        # 2. 루트 Dirichlet 노이즈 설정 (또는 초기화) 및 시뮬레이션 대상 선별
        searchable: list[int] = []
        for i in active_indices:
            root = roots[i]
            if add_dirichlet_noise and self.dirichlet_epsilon > 0.0:
                root.apply_dirichlet_noise(self.dirichlet_alpha, self.dirichlet_epsilon, self.rng)
            else:
                root.clear_dirichlet_noise()
            if len(root.legal_actions) > 1:
                searchable.append(i)

        if not searchable or num_simulations <= 0:
            return list(roots)

        # 3. 락스텝 시뮬레이션: 모든 활성 게임에서 Selection -> 1회 Batch Eval -> Expansion & Backup
        c_puct = self.c_puct
        for _ in range(num_simulations):
            pending_nodes: list[ZeroMCTSNode] = []
            pending_envs: list[RenjuEnv] = []
            pending_masks: list[np.ndarray] = []
            pending_expand_masks: list[np.ndarray] = []
            pending_paths: list[list[tuple[ZeroMCTSNode, int]]] = []

            for i in searchable:
                sim_env = envs[i].clone()
                node = roots[i]
                path: list[tuple[ZeroMCTSNode, int]] = []

                while node.is_expanded and not sim_env.done and len(node.legal_actions) > 0:
                    local_idx, action = node.select_action_idx(c_puct)
                    path.append((node, local_idx))
                    sim_env.step(action, check_legal=False)
                    child = node.children.get(action)
                    if child is None:
                        child = ZeroMCTSNode(to_play=sim_env.current_player)
                        node.children[action] = child
                    node = child

                if sim_env.done:
                    val = terminal_value(sim_env)
                    for parent, local_idx in reversed(path):
                        val = -val
                        parent.update_edge(local_idx, val)
                    continue

                legal_mask = sim_env.get_legal_mask()
                if not np.any(legal_mask):
                    val = -1.0 if sim_env.current_player == BLACK else 0.0
                    for parent, local_idx in reversed(path):
                        val = -val
                        parent.update_edge(local_idx, val)
                    continue

                expand_mask = legal_mask
                if self.tactics:
                    leaf_depth = 0 if limited[i] else self.vcf_leaf_depth
                    leaf_budget = 0 if limited[i] else self.vcf_leaf_budget
                    ov_mask, ov_value = tactical_override(sim_env, legal_mask, leaf_depth, leaf_budget)
                    if ov_value is not None:
                        node.expand(ov_mask, _uniform_priors(ov_mask))
                        val = ov_value
                        for parent, local_idx in reversed(path):
                            val = -val
                            parent.update_edge(local_idx, val)
                        continue
                    if ov_mask is not None:
                        expand_mask = ov_mask

                pending_nodes.append(node)
                pending_envs.append(sim_env)
                pending_masks.append(legal_mask)
                pending_expand_masks.append(expand_mask)
                pending_paths.append(path)

            if pending_envs:
                priors_batch, values_batch = self.evaluator.evaluate_batch(
                    pending_envs, pending_masks
                )
                for node, mask, priors, leaf_val, path in zip(
                    pending_nodes,
                    pending_expand_masks,
                    priors_batch,
                    values_batch,
                    pending_paths,
                ):
                    node.expand(mask, priors)
                    val = float(leaf_val)
                    for parent, local_idx in reversed(path):
                        val = -val
                        parent.update_edge(local_idx, val)

        return list(roots)
