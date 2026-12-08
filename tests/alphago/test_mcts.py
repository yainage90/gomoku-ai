"""AlphaGo 1 MCTS 엔진, 평가기, 플레이어 및 CLI 유틸리티 단위 테스트."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.alphago.features import StateEncoder
from src.alphago.mcts import (
    DEFAULT_MCTS_CONFIG_PATH,
    AlphaGoEvaluator,
    AlphaGoMCTS,
    MCTSConfig,
    MCTSNode,
    MCTSPlayer,
    terminal_value,
)
from src.alphago.train.roll_policy.model import RolloutPolicyNetwork
from src.alphago.train.sl_policy.model import PolicyNetwork
from src.alphago.train.value_network.model import ValueNetwork
from src.env.renju import BLACK, BOARD_SIZE, WHITE, RenjuEnv
from src.play import action_to_coord, coord_to_action, render_board


def _make_tiny_evaluator(mixing_lambda: float = 0.5) -> AlphaGoEvaluator:
    torch.manual_seed(0)
    enc = StateEncoder(history_len=4, include_forbidden=False)
    policy = PolicyNetwork(in_channels=enc.num_channels, channels=16, num_blocks=1)
    value = ValueNetwork(in_channels=enc.num_channels, channels=16, num_blocks=1, value_hidden_dim=16)
    rollout = RolloutPolicyNetwork(in_channels=enc.num_channels, channels=8, num_layers=1)
    return AlphaGoEvaluator(
        policy_net=policy,
        policy_encoder=enc,
        value_net=value,
        value_encoder=enc,
        rollout_net=rollout,
        rollout_encoder=enc,
        device="cpu",
        rollout_device="cpu",
        mixing_lambda=mixing_lambda,
        max_rollout_steps=30,
    )


class TestMCTSNodeAndConfig(unittest.TestCase):
    def test_config_loads_default_yaml(self) -> None:
        cfg = MCTSConfig.from_file(DEFAULT_MCTS_CONFIG_PATH)
        self.assertEqual(cfg.mixing_lambda, 0.5)
        self.assertGreater(cfg.num_simulations, 0)
        self.assertGreater(cfg.c_puct, 0.0)

    def test_node_puct_and_update(self) -> None:
        node = MCTSNode(to_play=BLACK)
        legal = np.zeros(225, dtype=np.bool_)
        legal[[10, 20, 30]] = True
        priors = np.zeros(225, dtype=np.float32)
        priors[10] = 0.1
        priors[20] = 0.7
        priors[30] = 0.2

        node.expand(legal, priors)
        self.assertTrue(node.is_expanded)

        # 초기 방문 전에는 사전확률이 가장 높은 20이 선택되어야 함
        local_idx, action = node.select_action_idx(c_puct=1.5)
        self.assertEqual(action, 20)

        # 나쁜 가치(-1.0)로 업데이트하면 다른 후보가 선택되어야 함
        node.update_edge(local_idx, -1.0)
        _, next_action = node.select_action_idx(c_puct=1.5)
        self.assertEqual(next_action, 30)


class TestAlphaGoMCTS(unittest.TestCase):
    def test_mixing_lambda_modes(self) -> None:
        env = RenjuEnv()
        env.step(112)  # h8

        for lam in (0.0, 0.5, 1.0):
            ev = _make_tiny_evaluator(mixing_lambda=lam)
            cfg = MCTSConfig(num_simulations=12, mixing_lambda=lam, seed=42)
            mcts = AlphaGoMCTS(ev, cfg)
            res = mcts.search(env)
            self.assertTrue(env.is_legal(res.action))
            self.assertEqual(res.simulations, 12)
            self.assertGreaterEqual(res.win_rate, 0.0)
            self.assertLessEqual(res.win_rate, 1.0)
            self.assertAlmostEqual(float(res.visit_distribution.sum()), 1.0, places=5)

    def test_finds_immediate_winning_move(self) -> None:
        """흑이 한 수로 즉시 5목 승리가 가능할 때 MCTS가 해당 수를 반드시 찾아야 함."""
        env = RenjuEnv()
        # 흑: (7,3), (7,4), (7,5), (7,6) / 백: (8,3), (8,4), (8,5), (8,6)은 4목이므로 다른 곳에 배치
        moves = [
            7 * 15 + 3, 0 * 15 + 0,
            7 * 15 + 4, 0 * 15 + 1,
            7 * 15 + 5, 0 * 15 + 2,
            7 * 15 + 6, 0 * 15 + 10,
        ]
        for m in moves:
            env.step(m)

        # 균일 사전확률 + 0 가치를 반환하는 순수 MCTS 평가기로 탐색 로직 자체를 검증
        class UniformZeroEvaluator(AlphaGoEvaluator):
            def predict_policy(self, env, legal_mask, encoded_state=None):
                p = np.zeros(225, dtype=np.float32)
                p[legal_mask] = 1.0 / float(np.count_nonzero(legal_mask))
                return p

            def evaluate_and_expand(self, env, legal_mask, rng, *, need_policy=True):
                if env.done:
                    return None, terminal_value(env)
                p = self.predict_policy(env, legal_mask) if need_policy else None
                return p, 0.0

        ev = _make_tiny_evaluator(mixing_lambda=0.0)
        ev.__class__ = UniformZeroEvaluator
        cfg = MCTSConfig(num_simulations=250, mixing_lambda=0.0, c_puct=1.0, seed=7)
        mcts = AlphaGoMCTS(ev, cfg)
        res = mcts.search(env)

        winning_moves = {7 * 15 + 2, 7 * 15 + 7}
        self.assertIn(res.action, winning_moves)
        self.assertGreater(res.q_value, 0.5)

    def test_tree_reuse_and_sync(self) -> None:
        env = RenjuEnv()
        ev = _make_tiny_evaluator(mixing_lambda=0.0)
        cfg = MCTSConfig(num_simulations=15, mixing_lambda=0.0, seed=1)
        player = MCTSPlayer(AlphaGoMCTS(ev, cfg))

        res1 = player.select_move(env)
        env.step(res1.action)
        player.notify_move(res1.action)

        # 루트가 자식 노드로 승격되어 기존 방문 기록이 유지되어야 함
        self.assertIsNotNone(player.mcts._root)
        self.assertEqual(player.mcts._root_history, env.move_history)

        res2 = player.select_move(env)
        self.assertTrue(env.is_legal(res2.action))

        # undo 후에도 자동으로 트리가 리셋되어 정상 탐색되어야 함
        env.undo()
        res3 = player.select_move(env)
        self.assertTrue(env.is_legal(res3.action))

    def test_from_checkpoint_roundtrip(self) -> None:
        enc = StateEncoder(history_len=4, include_forbidden=False)
        enc_cfg = {"history_len": 4, "include_forbidden": False}
        policy = PolicyNetwork(in_channels=enc.num_channels, channels=16, num_blocks=1)
        value = ValueNetwork(in_channels=enc.num_channels, channels=16, num_blocks=1, value_hidden_dim=16)
        rollout = RolloutPolicyNetwork(in_channels=enc.num_channels, channels=8, num_layers=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            p_path = tmp / "sl.pt"
            v_path = tmp / "val.pt"
            r_path = tmp / "roll.pt"
            torch.save({"model_config": policy.config, "encoder_config": enc_cfg, "model_state_dict": policy.state_dict()}, p_path)
            torch.save({"model_config": value.config, "encoder_config": enc_cfg, "model_state_dict": value.state_dict()}, v_path)
            torch.save({"model_config": rollout.config, "encoder_config": enc_cfg, "model_state_dict": rollout.state_dict()}, r_path)

            cfg = MCTSConfig(
                policy_checkpoint=p_path,
                value_checkpoint=v_path,
                rollout_checkpoint=r_path,
                num_simulations=8,
                mixing_lambda=0.5,
                device="cpu",
                rollout_device="cpu",
                seed=0,
            )
            player = MCTSPlayer.from_config(cfg)
            env = RenjuEnv()
            res = player.select_move(env)
            self.assertTrue(env.is_legal(res.action))
            self.assertEqual(res.simulations, 8)


class TestPlayCLIHelpers(unittest.TestCase):
    def test_coord_conversion(self) -> None:
        self.assertEqual(action_to_coord(112), "h8")
        self.assertEqual(coord_to_action("h8"), 112)
        self.assertEqual(coord_to_action("H8"), 112)
        self.assertEqual(coord_to_action("8h"), 112)
        self.assertEqual(coord_to_action("7,7"), 112)
        self.assertEqual(action_to_coord(0), "a1")
        self.assertEqual(coord_to_action("a1"), 0)
        self.assertEqual(action_to_coord(224), "o15")
        self.assertEqual(coord_to_action("o15"), 224)

        with self.assertRaises(ValueError):
            coord_to_action("z9")
        with self.assertRaises(ValueError):
            coord_to_action("a16")

    def test_render_board(self) -> None:
        env = RenjuEnv()
        env.step(112)
        board_str = render_board(env, show_forbidden=False, use_color=False)
        self.assertIn("a b c d e f g h i j k l m n o", board_str)
        self.assertIn("X", board_str)


if __name__ == "__main__":
    unittest.main()
