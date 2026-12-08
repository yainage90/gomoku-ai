import unittest

import torch

from src.common.lr_schedule import restore_cosine_scheduler

LR, MIN_LR = 1e-3, 1e-5


def _make(total: int):
    p = [torch.nn.Parameter(torch.zeros(1))]
    opt = torch.optim.AdamW(p, lr=LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total, eta_min=MIN_LR)
    return p, opt, sch


def _run(opt, sch, n: int) -> list[float]:
    lrs = []
    for _ in range(n):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    return lrs


def _resume(params, opt_state, sch_state, *, done: int, total: int, resume_lr=None):
    opt = torch.optim.AdamW(params, lr=LR)
    opt.load_state_dict(opt_state)
    sch, _ = restore_cosine_scheduler(
        opt, sch_state, steps_done=done, total_steps=total, min_lr=MIN_LR, resume_lr=resume_lr
    )
    return opt, sch


class RestoreCosineSchedulerTest(unittest.TestCase):
    def test_interrupted_resume_matches_uninterrupted(self):
        _, opt, sch = _make(10)
        full = _run(opt, sch, 10)

        params, opt, sch = _make(10)
        first = _run(opt, sch, 4)
        opt2, sch2 = _resume(params, opt.state_dict(), sch.state_dict(), done=4, total=10)
        rest = _run(opt2, sch2, 6)
        for a, b in zip(full, first + rest):
            self.assertAlmostEqual(a, b, places=12)

    def test_extension_after_finish_does_not_raise_lr(self):
        params, opt, sch = _make(15)
        _run(opt, sch, 15)
        opt2, sch2 = _resume(params, opt.state_dict(), sch.state_dict(), done=15, total=20)
        lrs = _run(opt2, sch2, 5)
        for lr in lrs:
            self.assertLessEqual(lr, MIN_LR * (1 + 1e-9))

    def test_resume_lr_replans_then_interruption_restores_exactly(self):
        params, opt, sch = _make(15)
        _run(opt, sch, 15)
        opt2, sch2 = _resume(params, opt.state_dict(), sch.state_dict(), done=15, total=20, resume_lr=2e-4)
        planned = _run(opt2, sch2, 5)
        self.assertAlmostEqual(planned[0], 2e-4)
        self.assertTrue(all(a > b for a, b in zip(planned, planned[1:])))
        self.assertAlmostEqual(opt2.param_groups[0]["lr"], MIN_LR)

        # 재계획한 구간 중간(17 epoch 완료)에 중단 후 재개해도 같은 곡선
        params, opt, sch = _make(15)
        _run(opt, sch, 15)
        opt3, sch3 = _resume(params, opt.state_dict(), sch.state_dict(), done=15, total=20, resume_lr=2e-4)
        part = _run(opt3, sch3, 2)
        opt4, sch4 = _resume(params, opt3.state_dict(), sch3.state_dict(), done=17, total=20)
        part += _run(opt4, sch4, 3)
        for a, b in zip(planned, part):
            self.assertAlmostEqual(a, b, places=12)

    def test_mid_run_epoch_change_replans_from_current_lr(self):
        params, opt, sch = _make(10)
        _run(opt, sch, 5)
        cur = opt.param_groups[0]["lr"]
        opt2, sch2 = _resume(params, opt.state_dict(), sch.state_dict(), done=5, total=15)
        lrs = _run(opt2, sch2, 10)
        self.assertAlmostEqual(lrs[0], cur)
        self.assertAlmostEqual(opt2.param_groups[0]["lr"], MIN_LR)


if __name__ == "__main__":
    unittest.main()
