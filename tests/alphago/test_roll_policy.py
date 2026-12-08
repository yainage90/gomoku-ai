"""Rollout 정책 네트워크 모델 및 학습 파이프라인 단위 테스트."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.alphago.train.roll_policy.model import RolloutPolicyNetwork
from src.alphago.train.roll_policy.train import RolloutTrainConfig, evaluate_checkpoint, train


class TestRolloutPolicyPipeline(unittest.TestCase):
    def _create_dummy_npz(self, path: Path) -> None:
        moves = np.array(
            [112, 113, 127, 128, 142, 143, 157, 158, 172]
            + [112, 97, 113, 98, 114, 99, 115, 100, 116],
            dtype=np.uint8,
        )
        offsets = np.array([0, 9, 18], dtype=np.int64)
        results = np.array([1, 1], dtype=np.int8)
        np.savez_compressed(path, moves=moves, offsets=offsets, results=results)

    def test_forward_and_masked_probs(self) -> None:
        model = RolloutPolicyNetwork(in_channels=9, channels=16, num_layers=2)
        x = torch.randn(3, 9, 15, 15)
        logits = model(x)
        self.assertEqual(logits.shape, (3, 225))

        mask = torch.zeros(3, 225, dtype=torch.bool)
        mask[:, :10] = True
        probs = model.predict_probs(x, legal_mask=mask)
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5))
        self.assertTrue(torch.all(probs[:, 10:] == 0.0))

    def test_config_from_file(self) -> None:
        cfg = RolloutTrainConfig.from_file(Path("src/alphago/train/roll_policy/config.yaml"))
        self.assertGreater(cfg.epochs, 0)

    def test_train_and_eval_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            data_dir = tmp / "processed"
            data_dir.mkdir()
            for split in ("train", "val", "test"):
                self._create_dummy_npz(data_dir / f"{split}.npz")

            out_dir = tmp / "roll_ckpt"
            cfg = RolloutTrainConfig(
                data_dir=data_dir,
                output_dir=out_dir,
                channels=16,
                num_layers=2,
                epochs=2,
                batch_size=8,
                num_workers=0,
                device="cpu",
                amp=False,
                log_interval=0,
            )
            res = train(cfg)
            self.assertTrue(Path(res["best_checkpoint"]).exists())
            self.assertTrue(Path(res["last_checkpoint"]).exists())
            self.assertIn("test", res)

            ev = evaluate_checkpoint(
                out_dir / "best.pt",
                data_dir / "test.npz",
                batch_size=8,
                num_workers=0,
                device_str="cpu",
                use_amp=False,
            )
            self.assertEqual(ev["samples"], 18)


if __name__ == "__main__":
    unittest.main()
