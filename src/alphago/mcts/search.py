"""AlphaGo 1 스타일 Monte Carlo Tree Search (MCTS) 탐색 엔진.

탐색 4단계:
    1. Selection  : PUCT 공식 Q(s, a) + c_puct * P(s, a) * sqrt(sum_b N(s, b)) / (1 + N(s, a))
    2. Expansion  : Policy Network(p_sigma)로 합법수 사전 확률 P(s_L, a) 초기화
    3. Evaluation : V(s_L) = (1 - lambda) * v_theta(s_L) + lambda * z_L
    4. Backup     : 탐색 경로를 역전파하며 매 수마다 부호를 반전해 N, W 갱신
"""

import time

import numpy as np

from src.alphago.mcts.config import MCTSConfig
from src.alphago.mcts.evaluator import AlphaGoEvaluator, terminal_value
from src.alphago.mcts.node import MCTSNode
from src.common.player import SearchResult
from src.env.renju import BLACK, RenjuEnv


class AlphaGoMCTS:
    """15x15 렌주용 AlphaGo 1 MCTS 탐색기 (서브트리 재사용 지원)."""

    def __init__(
        self,
        evaluator: AlphaGoEvaluator,
        config: MCTSConfig | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.config = config or MCTSConfig()
        self.rng = np.random.default_rng(self.config.seed)

        self._root: MCTSNode | None = None
        self._root_history: list[int] = []

    @classmethod
    def from_config(cls, config: MCTSConfig) -> "AlphaGoMCTS":
        evaluator = AlphaGoEvaluator.from_config(config)
        return cls(evaluator=evaluator, config=config)

    def reset(self) -> None:
        """보관 중인 탐색 트리를 초기화합니다."""
        self._root = None
        self._root_history = []

    def advance(self, action: int) -> None:
        """실제 착수된 `action`의 자식 노드를 새 루트로 승격해 트리를 재사용합니다."""
        if self._root is not None and action in self._root.children:
            self._root = self._root.children[action]
            self._root_history.append(int(action))
        else:
            self.reset()

    def _sync_root(self, env: RenjuEnv) -> MCTSNode:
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
                    self._root = node
                    self._root_history = history.copy()
                    return self._root

        self._root = MCTSNode(to_play=env.current_player)
        self._root_history = history.copy()
        return self._root

    def _ensure_root_expanded(self, root: MCTSNode, env: RenjuEnv) -> np.ndarray:
        legal_mask = env.get_legal_mask()
        if not np.any(legal_mask):
            raise ValueError("현재 보드 상태에 합법수가 없습니다.")
        if not root.is_expanded:
            priors = self.evaluator.predict_policy(env, legal_mask)
            root.expand(legal_mask, priors)
        if self.config.dirichlet_epsilon > 0.0:
            root.add_dirichlet_noise(
                alpha=self.config.dirichlet_alpha,
                epsilon=self.config.dirichlet_epsilon,
                rng=self.rng,
            )
        return legal_mask

    def _run_simulation(self, root: MCTSNode, env: RenjuEnv) -> None:
        sim_env = env.clone()
        node = root
        path: list[tuple[MCTSNode, int]] = []

        # 1. Selection
        while node.is_expanded and not sim_env.done and len(node.legal_actions) > 0:
            local_idx, action = node.select_action_idx(self.config.c_puct)
            path.append((node, local_idx))
            sim_env.step(action, check_legal=False)
            child = node.children.get(action)
            if child is None:
                child = MCTSNode(to_play=sim_env.current_player)
                node.children[action] = child
            node = child

        # 2. Expansion & 3. Evaluation
        if sim_env.done:
            leaf_value = terminal_value(sim_env)
        else:
            legal_mask = sim_env.get_legal_mask()
            if not np.any(legal_mask):
                # 흑에게 합법수가 없는 교착 상태는 흑 패배로 간주
                leaf_value = -1.0 if sim_env.current_player == BLACK else 0.0
            else:
                edge_visits = path[-1][0].visit_counts[path[-1][1]] if path else 0
                should_expand = edge_visits >= self.config.expand_threshold
                priors, leaf_value = self.evaluator.evaluate_and_expand(
                    sim_env,
                    legal_mask,
                    self.rng,
                    need_policy=should_expand,
                )
                if should_expand and priors is not None:
                    node.expand(legal_mask, priors)

        # 4. Backup (매 수마다 플레이어가 교대하므로 부호 반전)
        value = leaf_value
        for parent, local_idx in reversed(path):
            value = -value
            parent.update_edge(local_idx, value)

    def _select_root_action(self, root: MCTSNode) -> tuple[int, float]:
        visits = root.visit_counts
        q_values = np.divide(
            root.value_sums,
            visits,
            out=np.zeros_like(root.value_sums, dtype=np.float64),
            where=visits > 0,
        )

        temp = self.config.move_temperature
        if temp <= 1e-6 or root.total_visits == 0:
            order = np.lexsort((-root.priors, -q_values, -visits))
            best_idx = int(order[0])
        else:
            counts = visits.astype(np.float64)
            if counts.sum() <= 0.0:
                probs = root.priors.astype(np.float64)
                probs = probs / probs.sum()
            else:
                scaled = np.power(counts, 1.0 / temp)
                probs = scaled / scaled.sum()
            best_idx = int(self.rng.choice(len(root.legal_actions), p=probs))

        return int(root.legal_actions[best_idx]), float(q_values[best_idx])

    def search(
        self,
        env: RenjuEnv,
        *,
        num_simulations: int | None = None,
        time_limit: float | None = None,
    ) -> SearchResult:
        """현재 상태 `env`에서 MCTS 탐색을 수행하고 최적 착수와 통계를 반환합니다."""
        if env.done:
            raise ValueError("이미 종료된 게임에서는 탐색할 수 없습니다.")

        start_t = time.perf_counter()
        root = self._sync_root(env)
        self._ensure_root_expanded(root, env)

        # 합법수가 1개뿐이면 즉시 반환
        if len(root.legal_actions) == 1:
            action = int(root.legal_actions[0])
            elapsed = time.perf_counter() - start_t
            return SearchResult(
                action=action,
                visit_distribution=root.get_visit_distribution(),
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
        action, q_value = self._select_root_action(root)
        win_rate = 0.5 * (q_value + 1.0)

        return SearchResult(
            action=action,
            visit_distribution=root.get_visit_distribution(),
            q_value=q_value,
            win_rate=win_rate,
            simulations=sims_done,
            elapsed_sec=elapsed,
            top_moves=root.top_moves(5),
        )
