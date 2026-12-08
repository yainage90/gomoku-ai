"""AlphaGo Zero 상태 인코더, 8방향 대칭 변환, DualHeadResNet 단위 테스트."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.alphago_zero.features import (
    ZeroStateEncoder,
    apply_dihedral_policy,
    apply_dihedral_state,
    augment_batch,
)
from src.alphago_zero.model import DualHeadResNet
from src.env.renju import BLACK, BOARD_SIZE, NUM_CELLS, WHITE, RenjuEnv


class TestZeroFeaturesAndSymmetry(unittest.TestCase):
    def test_compact_encoder_planes(self) -> None:
        enc = ZeroStateEncoder(history_mode="compact", include_forbidden=False)
        self.assertEqual(enc.num_channels, 4)

        env = RenjuEnv()
        p0 = enc.encode_env(env)
        self.assertEqual(p0.shape, (4, BOARD_SIZE, BOARD_SIZE))
        np.testing.assert_array_equal(p0[0], 0.0)
        np.testing.assert_array_equal(p0[1], 0.0)
        np.testing.assert_array_equal(p0[2], 0.0)
        np.testing.assert_array_equal(p0[3], 1.0)  # 흑 차례

        env.step(7 * BOARD_SIZE + 7)  # 흑 h8
        p1 = enc.encode_env(env)
        # 이제 백 차례: planes[0]=백돌(없음), planes[1]=흑돌(h8), planes[2]=직전수(h8), planes[3]=0(백)
        self.assertEqual(p1[0].sum(), 0.0)
        self.assertEqual(p1[1, 7, 7], 1.0)
        self.assertEqual(p1[2, 7, 7], 1.0)
        self.assertEqual(p1[3].sum(), 0.0)

    def test_board_history_encoder_planes(self) -> None:
        enc = ZeroStateEncoder(history_mode="board_history", history_steps=4, include_forbidden=True)
        self.assertEqual(enc.num_channels, 2 * 4 + 1 + 1)

        env = RenjuEnv()
        env.step(7 * BOARD_SIZE + 7)  # 흑
        env.step(7 * BOARD_SIZE + 8)  # 백
        planes = enc.encode_env(env)
        self.assertEqual(planes.shape, (10, BOARD_SIZE, BOARD_SIZE))
        # t=0 (현재): 흑(7,7), 백(7,8)
        self.assertEqual(planes[0, 7, 7], 1.0)
        self.assertEqual(planes[1, 7, 8], 1.0)
        # t=1 (1수 전): 흑(7,7)만 있고 백(7,8)은 없음
        self.assertEqual(planes[2, 7, 7], 1.0)
        self.assertEqual(planes[3, 7, 8], 0.0)
        # t=2 (2수 전): 빈 보드
        self.assertEqual(planes[4].sum(), 0.0)
        self.assertEqual(planes[5].sum(), 0.0)
        # 흑 차례 평면
        np.testing.assert_array_equal(planes[8], 1.0)

    def test_forbidden_plane_filled_on_both_turns(self) -> None:
        """흑 3-3 금수점(7,7)이 백 차례와 흑 차례 모두 금수 채널에 표시되어야 함."""
        enc = ZeroStateEncoder(history_mode="compact", include_forbidden=True)
        self.assertEqual(enc.num_channels, 5)
        env = RenjuEnv()
        for r, c in [(7, 5), (0, 0), (7, 6), (0, 2), (5, 7), (0, 4), (6, 7)]:
            env.step(r * BOARD_SIZE + c)
        self.assertTrue(env.is_forbidden(7, 7))

        # 백 차례
        self.assertEqual(env.current_player, WHITE)
        planes_w = enc.encode_env(env)
        self.assertEqual(planes_w[-1, 7, 7], 1.0)

        # 흑 차례 (legal_mask 재사용 경로와 직접 계산 경로가 같아야 함)
        env.step(0 * BOARD_SIZE + 6)
        self.assertEqual(env.current_player, BLACK)
        planes_b = enc.encode_env(env)
        planes_b2 = enc.encode_env(env, legal_mask=env.get_legal_mask())
        self.assertEqual(planes_b[-1, 7, 7], 1.0)
        np.testing.assert_array_equal(planes_b, planes_b2)
        np.testing.assert_array_equal(planes_w[-1], planes_b[-1])
        # 돌이 있는 칸은 금수로 표시되지 않음
        self.assertEqual(planes_b[-1, 7, 5], 0.0)

    def test_dihedral_symmetry_state_and_policy_consistency(self) -> None:
        enc = ZeroStateEncoder(history_mode="compact")
        env = RenjuEnv()
        env.step(3 * BOARD_SIZE + 5)  # 흑 (3, 5)
        env.step(10 * BOARD_SIZE + 2)  # 백 (10, 2)
        state = enc.encode_env(env)

        target_rc = (4, 11)
        pi = np.zeros(NUM_CELLS, dtype=np.float32)
        pi[target_rc[0] * BOARD_SIZE + target_rc[1]] = 1.0

        # 8방향 변환 시 state의 돌 위치와 policy의 peak 위치가 기하학적으로 일치해야 함
        for sym_id in range(8):
            s_t = apply_dihedral_state(state, sym_id)
            p_t = apply_dihedral_policy(pi, sym_id)
            self.assertEqual(s_t.shape, state.shape)
            self.assertEqual(p_t.shape, (NUM_CELLS,))
            self.assertAlmostEqual(float(p_t.sum()), 1.0, places=6)

            # 단위 그리드 좌표 매핑으로 검증
            grid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
            grid[target_rc] = 1.0
            expected_grid = apply_dihedral_state(grid, sym_id)
            np.testing.assert_array_equal(p_t.reshape(BOARD_SIZE, BOARD_SIZE), expected_grid)

        rng = np.random.default_rng(0)
        bs, bp = augment_batch(
            np.repeat(state[None], 8, axis=0),
            np.repeat(pi[None], 8, axis=0),
            rng,
        )
        self.assertEqual(bs.shape, (8, 4, BOARD_SIZE, BOARD_SIZE))
        self.assertEqual(bp.shape, (8, NUM_CELLS))
        np.testing.assert_allclose(bp.sum(axis=-1), np.ones(8, dtype=np.float32), atol=1e-6)


class TestDualHeadResNet(unittest.TestCase):
    def test_forward_predict_and_checkpoint_roundtrip(self) -> None:
        torch.manual_seed(0)
        enc = ZeroStateEncoder(history_mode="compact")
        model = DualHeadResNet(
            in_channels=enc.num_channels,
            channels=16,
            num_blocks=2,
            value_hidden_dim=16,
        )
        x = torch.randn(3, enc.num_channels, BOARD_SIZE, BOARD_SIZE)
        logits, values = model(x)
        self.assertEqual(logits.shape, (3, NUM_CELLS))
        self.assertEqual(values.shape, (3,))
        self.assertTrue(bool((values >= -1.0).all() and (values <= 1.0).all()))

        mask = torch.ones(3, NUM_CELLS, dtype=torch.bool)
        mask[:, :10] = False
        probs, pred_vals = model.predict(x, legal_mask=mask)
        self.assertTrue(bool(torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5)))
        self.assertTrue(bool((probs[:, :10] == 0.0).all()))
        self.assertEqual(pred_vals.shape, (3,))

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "zero_test.pt"
            torch.save(
                {
                    "model_config": model.config,
                    "encoder_config": enc.config,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            loaded, ckpt = DualHeadResNet.from_checkpoint(ckpt_path, map_location="cpu")
            loaded.eval()
            model.eval()
            l1, v1 = model(x)
            l2, v2 = loaded(x)
            self.assertTrue(torch.allclose(l1, l2, atol=1e-6))
            self.assertTrue(torch.allclose(v1, v2, atol=1e-6))
            self.assertEqual(ckpt["encoder_config"]["history_mode"], "compact")


if __name__ == "__main__":
    unittest.main()
