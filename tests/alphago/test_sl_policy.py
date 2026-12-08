"""SL 정책 네트워크, 데이터셋, 학습 파이프라인 단위 테스트."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.alphago.train.sl_policy.dataset import SLPolicyDataset
from src.alphago.train.sl_policy.model import PolicyNetwork
from src.alphago.train.sl_policy.train import DEFAULT_CONFIG_PATH, TrainConfig, evaluate_checkpoint, train
from src.env.renju import BOARD_SIZE, NUM_CELLS


def _make_dummy_npz(path: Path) -> None:
    """테스트용 소규모 Ragged Array(.npz) 생성."""
    games = [
        [7 * 15 + 7, 7 * 15 + 8, 6 * 15 + 7, 6 * 15 + 8, 5 * 15 + 7, 5 * 15 + 8],
        [7 * 15 + 7, 8 * 15 + 8, 7 * 15 + 6, 8 * 15 + 7, 7 * 15 + 5],
        [7 * 15 + 7, 6 * 15 + 6, 8 * 15 + 7, 6 * 15 + 7, 9 * 15 + 7, 6 * 15 + 8, 10 * 15 + 7],
    ]
    offsets = np.zeros(len(games) + 1, dtype=np.int64)
    flat_moves: list[int] = []
    for i, g in enumerate(games):
        flat_moves.extend(g)
        offsets[i + 1] = len(flat_moves)

    np.savez_compressed(
        path,
        moves=np.asarray(flat_moves, dtype=np.uint8),
        offsets=offsets,
        results=np.asarray([1, -1, 1], dtype=np.int8),
        game_ids=np.asarray([1, 2, 3], dtype=np.int32),
        years=np.asarray([2025, 2025, 2026], dtype=np.int16),
        rated=np.asarray([1, 0, 1], dtype=np.uint8),
        rule_ids=np.asarray([1, 1, 1], dtype=np.uint8),
    )


class TestPolicyNetwork(unittest.TestCase):
    def test_forward_and_masked_probs(self) -> None:
        model = PolicyNetwork(in_channels=9, channels=32, num_blocks=2)
        x = torch.randn(4, 9, BOARD_SIZE, BOARD_SIZE)
        logits = model(x)
        self.assertEqual(logits.shape, (4, NUM_CELLS))

        legal_mask = torch.zeros(4, NUM_CELLS, dtype=torch.bool)
        legal_mask[:, [0, 112, 224]] = True
        probs = model.predict_probs(x, legal_mask=legal_mask)
        self.assertEqual(probs.shape, (4, NUM_CELLS))
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5))
        self.assertTrue(torch.all(probs[:, 1:112] == 0.0))


class TestSLPolicyDatasetAndTrain(unittest.TestCase):
    def test_config_from_file(self) -> None:
        default_cfg = TrainConfig.from_file(DEFAULT_CONFIG_PATH)
        self.assertEqual(default_cfg.channels, 128)
        self.assertEqual(default_cfg.num_blocks, 8)
        self.assertIsInstance(default_cfg.lr, float)
        self.assertEqual(default_cfg.data_dir, Path("dataset/processed"))

        with tempfile.TemporaryDirectory() as tmp:
            bad_cfg = Path(tmp) / "bad.yaml"
            bad_cfg.write_text("unknown_key: 123\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                TrainConfig.from_file(bad_cfg)

    def test_dataset_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "train.npz"
            _make_dummy_npz(npz_path)

            ds_all = SLPolicyDataset(npz_path)
            self.assertEqual(len(ds_all), 6 + 5 + 7)

            ds_rated = SLPolicyDataset(npz_path, rated_only=True, min_move_idx=2)
            # game 0: 6-2=4, game 2: 7-2=5
            self.assertEqual(len(ds_rated), 9)

            ds_limited = SLPolicyDataset(npz_path, max_samples=5)
            self.assertEqual(len(ds_limited), 5)
            state, target = ds_limited[0]
            self.assertEqual(state.shape, (9, BOARD_SIZE, BOARD_SIZE))
            self.assertEqual(state.dtype, torch.float32)
            self.assertEqual(target, 7 * 15 + 7)

    def test_train_and_eval_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_dir = tmp_dir / "data"
            out_dir = tmp_dir / "out"
            data_dir.mkdir()
            for split in ("train", "val", "test"):
                _make_dummy_npz(data_dir / f"{split}.npz")

            cfg = TrainConfig(
                data_dir=data_dir,
                output_dir=out_dir,
                channels=16,
                num_blocks=1,
                epochs=2,
                batch_size=8,
                num_workers=0,
                device="cpu",
                amp=False,
                log_interval=0,
            )
            result = train(cfg)

            self.assertTrue((out_dir / "best.pt").exists())
            self.assertTrue((out_dir / "last.pt").exists())
            self.assertTrue((out_dir / "history.json").exists())
            self.assertEqual(len(result["history"]), 2)
            self.assertIn("test", result)

            # 저장된 체크포인트 로드 및 평가
            model, ckpt = PolicyNetwork.from_checkpoint(out_dir / "best.pt")
            self.assertEqual(model.channels, 16)
            self.assertEqual(ckpt["encoder_config"]["history_len"], 4)

            eval_metrics = evaluate_checkpoint(
                out_dir / "best.pt",
                data_dir / "test.npz",
                batch_size=8,
                num_workers=0,
                device_str="cpu",
                use_amp=False,
            )
            self.assertEqual(eval_metrics["samples"], 18)


if __name__ == "__main__":
    unittest.main()
