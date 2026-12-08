"""AlphaGo Zero 단일/배치 MCTS, 노드, 평가기, 플레이어 단위 테스트."""

import unittest

import numpy as np
import torch

from src.alphago_zero.features import ZeroStateEncoder
from src.alphago_zero.mcts import (
    DEFAULT_ZERO_MCTS_CONFIG_PATH,
    AlphaGoZeroMCTS,
    BatchedAlphaGoZeroMCTS,
    DualHeadEvaluator,
    ZeroMCTSConfig,
    ZeroMCTSNode,
    ZeroMCTSPlayer,
)
from src.alphago_zero.model import DualHeadResNet
from src.common.coords import coord_to_action
from src.common.player import SearchPlayer
from src.env.renju import BLACK, BOARD_SIZE, NUM_CELLS, WHITE, RenjuEnv


class _BiasedEvaluator:
    """특정 미끼 수에 높은 사전확률과 가치를 부여해 PUCT 편향을 재현하는 목 평가기."""

    def __init__(self, decoy_action: int, value: float = 0.9) -> None:
        self.decoy_action = decoy_action
        self.value = float(value)

    def _priors(self, legal_mask: np.ndarray) -> np.ndarray:
        priors = np.where(legal_mask, 1e-4, 0.0).astype(np.float32)
        if legal_mask[self.decoy_action]:
            priors[self.decoy_action] = 0.95
        s = float(priors.sum())
        return priors / s if s > 0 else priors

    def evaluate_single(self, env: RenjuEnv, legal_mask: np.ndarray) -> tuple[np.ndarray, float]:
        return self._priors(legal_mask), self.value

    def evaluate_batch(
        self, envs: list[RenjuEnv], legal_masks: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        probs = np.stack([self._priors(m) for m in legal_masks], axis=0)
        vals = np.full(len(envs), self.value, dtype=np.float32)
        return probs, vals


def _make_tiny_evaluator() -> DualHeadEvaluator:
    torch.manual_seed(0)
    enc = ZeroStateEncoder(history_mode="compact")
    model = DualHeadResNet(
        in_channels=enc.num_channels,
        channels=16,
        num_blocks=1,
        value_hidden_dim=16,
    )
    return DualHeadEvaluator(model=model, encoder=enc, device="cpu", amp=False)


class TestZeroMCTSNodeAndConfig(unittest.TestCase):
    def test_config_loads_default_yaml(self) -> None:
        cfg = ZeroMCTSConfig.from_file(DEFAULT_ZERO_MCTS_CONFIG_PATH)
        self.assertGreater(cfg.num_simulations, 0)
        self.assertGreater(cfg.c_puct, 0.0)
        self.assertEqual(str(cfg.checkpoint), "checkpoints/alphago_zero/best.pt")

    def test_non_destructive_dirichlet_noise(self) -> None:
        node = ZeroMCTSNode(to_play=BLACK)
        legal = np.zeros(225, dtype=np.bool_)
        legal[[10, 20, 30]] = True
        priors = np.zeros(225, dtype=np.float32)
        priors[10] = 0.2
        priors[20] = 0.5
        priors[30] = 0.3

        node.expand(legal, priors)
        raw_copy = node.raw_priors.copy()

        rng = np.random.default_rng(7)
        node.apply_dirichlet_noise(alpha=0.3, epsilon=0.25, rng=rng)
        self.assertFalse(np.allclose(node.priors, raw_copy))
        np.testing.assert_allclose(node.raw_priors, raw_copy)

        node.clear_dirichlet_noise()
        np.testing.assert_allclose(node.priors, raw_copy)


class TestAlphaGoZeroMCTS(unittest.TestCase):
    def test_finds_immediate_winning_move(self) -> None:
        """흑이 한 수로 즉시 5목 승리가 가능할 때 AlphaGo Zero MCTS가 해당 수를 찾아야 함."""
        env = RenjuEnv()
        moves = [
            7 * BOARD_SIZE + 3, 0 * BOARD_SIZE + 0,
            7 * BOARD_SIZE + 4, 0 * BOARD_SIZE + 1,
            7 * BOARD_SIZE + 5, 0 * BOARD_SIZE + 2,
            7 * BOARD_SIZE + 6, 0 * BOARD_SIZE + 10,
        ]
        for m in moves:
            env.step(m)

        ev = _make_tiny_evaluator()
        cfg = ZeroMCTSConfig(num_simulations=400, c_puct=1.5, seed=42)
        mcts = AlphaGoZeroMCTS(ev, cfg)
        res = mcts.search(env)
        winning_moves = {7 * BOARD_SIZE + 2, 7 * BOARD_SIZE + 7}
        self.assertIn(res.action, winning_moves)
        self.assertAlmostEqual(float(res.visit_distribution.sum()), 1.0, places=5)

    def test_tree_reuse_and_protocol_compliance(self) -> None:
        ev = _make_tiny_evaluator()
        cfg = ZeroMCTSConfig(num_simulations=16, seed=123)
        player = ZeroMCTSPlayer(AlphaGoZeroMCTS(ev, cfg))
        self.assertIsInstance(player, SearchPlayer)

        env = RenjuEnv()
        res1 = player.select_move(env)
        self.assertTrue(env.is_legal(res1.action))
        env.step(res1.action)
        player.notify_move(res1.action)

        res2 = player.select_move(env)
        self.assertTrue(env.is_legal(res2.action))
        self.assertEqual(res2.simulations, 16)

    def test_batched_mcts_search(self) -> None:
        ev = _make_tiny_evaluator()
        batched = BatchedAlphaGoZeroMCTS(
            ev,
            c_puct=1.5,
            dirichlet_alpha=0.15,
            dirichlet_epsilon=0.25,
            seed=42,
        )
        envs = [RenjuEnv() for _ in range(4)]
        envs[1].step(112)
        envs[2].step(112)
        envs[2].step(113)
        roots = [ZeroMCTSNode(to_play=e.current_player) for e in envs]

        out_roots = batched.search_batch(envs, roots, num_simulations=12, add_dirichlet_noise=True)
        self.assertEqual(len(out_roots), 4)
        rng = np.random.default_rng(0)
        for env, root in zip(envs, out_roots):
            self.assertTrue(root.is_expanded)
            self.assertEqual(root.total_visits, 12)
            pi = root.get_policy_target()
            self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)
            action, _ = root.sample_action(0.0, rng)
            self.assertTrue(env.is_legal(action))

    def test_tactical_positions_use_search_visits(self) -> None:
        positions = []
        for moves in ("d8 c8 e8 a1 f8 c1 g8 e2", "c8 d8 a1 e8 c1 f8 e2 g8"):
            env = RenjuEnv()
            for move in moves.split():
                env.step(coord_to_action(move))
            positions.append(env)

        # 두 국면 모두 전술 정답은 h8이다. 가치가 중립이면 짧은 탐색은
        # 높은 사전확률을 준 a10에 집중하며, 정책 타깃은 그 방문 수를 반영한다.
        decoy = coord_to_action("a10")
        ev = _BiasedEvaluator(decoy_action=decoy, value=0.0)
        # 전술 규칙을 끈 순수 탐색 동작 검증 (규칙 사용 시는 test_tactics_* 참고)
        cfg = ZeroMCTSConfig(num_simulations=8, dirichlet_epsilon=0.0, seed=42, tactics=False)
        roots = [ZeroMCTSNode(to_play=env.current_player) for env in positions]
        batched = BatchedAlphaGoZeroMCTS(ev, seed=42, tactics=False)
        batched.search_batch(positions, roots, num_simulations=cfg.num_simulations)
        for env, root in zip(positions, roots):
            with self.subTest(moves=env.move_history):
                res = AlphaGoZeroMCTS(ev, cfg).search(env)
                self.assertEqual(res.simulations, cfg.num_simulations)
                self.assertEqual(root.total_visits, cfg.num_simulations)
                self.assertEqual(res.action, decoy)
                self.assertEqual(res.visit_distribution[decoy], 1.0)
                np.testing.assert_array_equal(res.visit_distribution, root.get_policy_target())

    def test_tactics_force_win_and_block(self) -> None:
        """전술 규칙 사용 시 미끼 사전확률과 무관하게 즉승/필수 방어 수를 둡니다."""
        positions = []
        for moves in ("d8 c8 e8 a1 f8 c1 g8 e2", "c8 d8 a1 e8 c1 f8 e2 g8"):
            env = RenjuEnv()
            for move in moves.split():
                env.step(coord_to_action(move))
            positions.append(env)
        h8 = coord_to_action("h8")
        ev = _BiasedEvaluator(decoy_action=coord_to_action("a10"), value=0.0)
        cfg = ZeroMCTSConfig(num_simulations=8, dirichlet_epsilon=0.0, seed=42)
        roots = [ZeroMCTSNode(to_play=env.current_player) for env in positions]
        BatchedAlphaGoZeroMCTS(ev, seed=42).search_batch(positions, roots, num_simulations=8)
        for env, root in zip(positions, roots):
            with self.subTest(moves=env.move_history):
                res = AlphaGoZeroMCTS(ev, cfg).search(env)
                self.assertEqual(res.action, h8)
                self.assertEqual(res.visit_distribution[h8], 1.0)
                np.testing.assert_array_equal(res.visit_distribution, root.get_policy_target())

    def test_tactics_vcf(self) -> None:
        """연속 4(VCF) 필승: 백 c8 d8 e8 + 백 f10 g10 h10 (각각 막힌 3) 에서 VCF 첫 수를 찾습니다."""
        env = RenjuEnv()
        # 흑은 서로 무관한 먼 곳, 백은 한쪽이 막힌 3 두 줄 (4-4 로 마무리되는 VCF)
        black = ["a1", "b8", "a3", "e10", "a5", "o1", "o3"]
        white = ["c8", "d8", "e8", "f10", "g10", "h10", "f7"]
        for b, w in zip(black, white):
            env.step(coord_to_action(b))
            env.step(coord_to_action(w))
        env.step(coord_to_action("o5"))
        code, moves = env.tactics(8, 1000)
        self.assertIn(code, (1, 4))
        ev = _BiasedEvaluator(decoy_action=coord_to_action("a10"), value=0.0)
        res = AlphaGoZeroMCTS(ev, ZeroMCTSConfig(num_simulations=16, seed=0)).search(env)
        self.assertEqual(res.action, moves[0])

    def test_batched_limited_tactics_disables_vcf_only(self) -> None:
        """전술 제한 게임은 루트에서 VCF 필승 수로 좁히지 않고, 일반 게임은 VCF 첫 수 하나로 좁힙니다."""
        env = RenjuEnv()
        black = ["a1", "b8", "a3", "e10", "a5", "o1", "o3"]
        white = ["c8", "d8", "e8", "f10", "g10", "h10", "f7"]
        for b, w in zip(black, white):
            env.step(coord_to_action(b))
            env.step(coord_to_action(w))
        env.step(coord_to_action("o5"))
        code, _ = env.tactics(14, 20000)
        self.assertEqual(code, 4)  # 백 VCF (즉승은 아님)
        self.assertEqual(env.tactics()[0], 0)  # 깊이 0: 즉승/방어/패배 판정만 → 해당 없음
        ev = _BiasedEvaluator(decoy_action=coord_to_action("a10"), value=0.0)
        envs = [env.clone(), env.clone()]
        roots = [ZeroMCTSNode(to_play=WHITE), ZeroMCTSNode(to_play=WHITE)]
        BatchedAlphaGoZeroMCTS(ev, seed=0).search_batch(
            envs, roots, num_simulations=8, limited_tactics=[False, True]
        )
        self.assertEqual(len(roots[0].legal_actions), 1)  # VCF 첫 수만
        self.assertGreater(len(roots[1].legal_actions), 100)  # 전체 합법수

        # 전술 제한이어도 상대 4는 반드시 막음 (흑 4: a1 a2 a3 a4 → a5)
        env2 = RenjuEnv()
        for b, w in zip(["a1", "a2", "a3", "a4"], ["h8", "h9", "j8", "k10"]):
            env2.step(coord_to_action(b))
            env2.step(coord_to_action(w))
        env2.step(coord_to_action("o15"))  # 흑 한 수 낭비 → 백 차례, 백은 흑 4(a5)를 막아야 함
        root2 = ZeroMCTSNode(to_play=WHITE)
        BatchedAlphaGoZeroMCTS(ev, seed=0).search_batch(
            [env2], [root2], num_simulations=8, limited_tactics=[True]
        )
        self.assertEqual(list(root2.legal_actions), [coord_to_action("a5")])

    def test_tactics_vct_soundness_small(self) -> None:
        """백 열린 3 두 줄(3-3)은 백에게 VCT 필승이며, 루트 탐색이 그 첫 수를 둡니다."""
        env = RenjuEnv()
        black = ["a1", "o1", "a15", "o15", "c13"]
        white = ["g8", "h8", "j10", "j9"]
        for i, b in enumerate(black):
            env.step(coord_to_action(b))
            if i < len(white):
                env.step(coord_to_action(white[i]))
        # 백 차례: j8 에 두면 가로(g8 h8 _ j8) + 세로(j8 j9 j10) 열린 3 두 개 (백은 3-3 금수 없음)
        code, moves = env.tactics(8, 1000, 4, 20000)
        self.assertEqual(code, 5)
        ev = _BiasedEvaluator(decoy_action=coord_to_action("o15"), value=0.0)
        res = AlphaGoZeroMCTS(ev, ZeroMCTSConfig(num_simulations=8, seed=0)).search(env)
        self.assertEqual(res.action, moves[0])

    def test_search_with_overline_and_multiple_threats(self) -> None:
        cfg = ZeroMCTSConfig(num_simulations=20, move_temperature=0.0, seed=1)
        # 백 차례에서 흑의 장목(6목) 연결 지점은 흑에게 즉승이 아니므로 강제 방어하지 않음
        env_overline = RenjuEnv()
        for r, c in [(7, 2), (7, 3), (7, 4), (7, 6), (7, 7)]:
            env_overline.board[r, c] = BLACK
        env_overline.current_player = WHITE
        decoy = coord_to_action("a1")
        ev_ov = _BiasedEvaluator(decoy_action=decoy, value=0.5)  # type: ignore[arg-type]
        res_ov = AlphaGoZeroMCTS(ev_ov, cfg).search(env_overline)
        self.assertEqual(res_ov.simulations, 20)
        self.assertEqual(res_ov.action, decoy)

        # 상대가 열린 4(즉승수 2개)일 때는 단일 방어수로 강제 종료하지 않고 정상 탐색
        env_open4 = RenjuEnv()
        for r, c in [(7, 4), (7, 5), (7, 6), (7, 7)]:
            env_open4.board[r, c] = WHITE
        env_open4.current_player = BLACK
        res_o4 = AlphaGoZeroMCTS(ev_ov, cfg).search(env_open4)
        self.assertEqual(res_o4.simulations, 20)


if __name__ == "__main__":
    unittest.main()
