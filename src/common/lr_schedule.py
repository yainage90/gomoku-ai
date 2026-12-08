"""체크포인트 재개 시 Cosine 학습률 스케줄 복원.

- 중단 후 재개 (총 epoch 동일): 저장된 optimizer/scheduler 상태를 그대로 복원해 lr이 정확히 이어집니다.
- 추가 학습 (총 epoch 증가/감소) 또는 `resume_lr` 지정: 저장된 스케줄의 종료 시점이 새 총 epoch와 다르면
  현재 lr(또는 `resume_lr`)에서 시작해 남은 epoch 동안 `min_lr`까지 감소하는 Cosine으로 다시 계획합니다.
  (그대로 복원하면 CosineAnnealingLR이 T_max 이후 lr을 다시 올립니다.)
"""

from __future__ import annotations

from typing import Any

import torch


def scheduler_plan_end(scheduler_state: dict[str, Any], steps_done: int) -> int:
    """저장된 스케줄이 `min_lr`에 도달하는 시점(누적 step 기준)을 계산합니다."""
    created_at = steps_done - int(scheduler_state["last_epoch"])
    return created_at + int(scheduler_state["T_max"])


def restore_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_state: dict[str, Any],
    *,
    steps_done: int,
    total_steps: int,
    min_lr: float,
    resume_lr: float | None = None,
) -> tuple[torch.optim.lr_scheduler.CosineAnnealingLR, str]:
    """optimizer 상태를 이미 불러온 뒤 호출합니다. (scheduler, 설명 메시지)를 반환합니다."""
    if resume_lr is None and scheduler_plan_end(scheduler_state, steps_done) == total_steps:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(int(scheduler_state["T_max"]), 1), eta_min=min_lr
        )
        scheduler.load_state_dict(scheduler_state)
        return scheduler, f"lr 스케줄 복원 (lr={optimizer.param_groups[0]['lr']:.2e})"

    start_lr = float(resume_lr) if resume_lr is not None else float(optimizer.param_groups[0]["lr"])
    remaining = max(total_steps - steps_done, 1)
    for pg in optimizer.param_groups:
        pg["lr"] = start_lr
        pg["initial_lr"] = start_lr
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=remaining, eta_min=min(min_lr, start_lr)
    )
    return scheduler, f"lr 스케줄 재계획: {start_lr:.2e} → {min(min_lr, start_lr):.2e} ({remaining} 단계)"
