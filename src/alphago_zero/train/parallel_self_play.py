"""멀티프로세스 자가 대국: 워커마다 모델 사본과 `SelfPlayPool`을 두어 CPU(MCTS/전술 탐색) 병목을 분산합니다.

단일 프로세스 자가 대국은 MCTS 트리 연산과 VCF/VCT 전술 탐색이 CPU 한 코어에 묶여 GPU가 대부분
놀고 있었습니다. 이 모듈은 `num_workers`개의 상주 워커 프로세스를 띄우고, 각 워커가 자신의
GPU 모델 사본으로 연속 자가 대국 풀을 돌립니다. 이터레이션마다 `num_games`판을 워커에 나눠
맡기고 결과를 합칩니다. 모델이 승격되면(버전 변경) 새 가중치를 워커에 전달합니다.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import time
from typing import Any

import numpy as np

from src.alphago_zero.train.self_play import SelfPlayResult


def _worker_main(
    worker_id: int,
    cmd_q: Any,
    res_q: Any,
    model_config: dict[str, Any],
    encoder_config: dict[str, Any],
    device: str,
    amp: bool,
    pool_kwargs: dict[str, Any],
    parent_pid: int,
) -> None:
    import torch

    from src.alphago_zero.features import ZeroStateEncoder
    from src.alphago_zero.mcts.evaluator import DualHeadEvaluator
    from src.alphago_zero.model import DualHeadResNet
    from src.alphago_zero.train.self_play import SelfPlayPool

    # 종료 시 메인이 큐를 읽지 않아도 피더 스레드 flush를 기다리며 멈추지 않도록 함
    res_q.cancel_join_thread()
    try:
        torch.set_num_threads(1)
        model = DualHeadResNet(**model_config)
        encoder = ZeroStateEncoder(**encoder_config)
        evaluator: DualHeadEvaluator | None = None
        pool = SelfPlayPool(**pool_kwargs)
        current_version: object = None
        res_q.put(("ready", worker_id, None))
    except Exception as exc:  # pragma: no cover - 초기화 실패 보고
        res_q.put(("error", worker_id, repr(exc)))
        return

    while True:
        try:
            cmd = cmd_q.get(timeout=5.0)
        except queue.Empty:
            if os.getppid() != parent_pid:  # 부모가 죽으면 고아로 남지 않도록 종료
                return
            continue
        if cmd[0] == "stop":
            return
        try:
            _, n_games, seed, version, state = cmd
            if state is not None:
                model.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
                if evaluator is None:
                    evaluator = DualHeadEvaluator(model, encoder, device=device, amp=amp)
                current_version = version
            if evaluator is None:
                raise RuntimeError("가중치를 받기 전에 자가 대국 요청을 받았습니다.")
            model.eval()
            with torch.inference_mode():
                result = pool.run(evaluator, n_games, seed=seed, model_version=current_version)
            res_q.put(("result", worker_id, result))
        except Exception as exc:
            import traceback

            res_q.put(("error", worker_id, traceback.format_exc() or repr(exc)))
            return


def _state_dict_numpy(model: Any) -> dict[str, np.ndarray]:
    return {k: v.detach().to("cpu").numpy().copy() for k, v in model.state_dict().items()}


def merge_self_play_results(results: list[SelfPlayResult], elapsed_sec: float) -> SelfPlayResult:
    """워커별 `SelfPlayResult`를 하나로 합칩니다 (`elapsed_sec`는 전체 벽시계 시간)."""
    num_games = sum(r.num_games for r in results)
    total_moves = sum(r.avg_moves * r.num_games for r in results)
    return SelfPlayResult(
        states=np.concatenate([r.states for r in results], axis=0),
        policies=np.concatenate([r.policies for r in results], axis=0),
        values=np.concatenate([r.values for r in results], axis=0),
        num_games=num_games,
        black_wins=sum(r.black_wins for r in results),
        white_wins=sum(r.white_wins for r in results),
        draws=sum(r.draws for r in results),
        resigned_games=sum(r.resigned_games for r in results),
        false_positive_resigns=sum(r.false_positive_resigns for r in results),
        total_positions=sum(r.total_positions for r in results),
        avg_moves=(total_moves / num_games) if num_games > 0 else 0.0,
        elapsed_sec=elapsed_sec,
        limited_games=sum(r.limited_games for r in results),
    )


class ParallelSelfPlay:
    """상주 워커 `num_workers`개로 자가 대국을 병렬 수행합니다 (`SelfPlayPool.run`과 같은 반환 형식)."""

    def __init__(
        self,
        *,
        num_workers: int,
        model_config: dict[str, Any],
        encoder_config: dict[str, Any],
        device: str,
        amp: bool,
        pool_kwargs: dict[str, Any],
        start_timeout: float = 600.0,
    ) -> None:
        if num_workers < 1:
            raise ValueError("num_workers는 1 이상이어야 합니다.")
        self.num_workers = int(num_workers)
        self._ctx = mp.get_context("spawn")  # CUDA는 fork 불가
        self._res_q = self._ctx.Queue()
        self._cmd_qs = [self._ctx.Queue() for _ in range(self.num_workers)]
        self._procs = []
        self._sent_version: list[object] = [object()] * self.num_workers
        for wid in range(self.num_workers):
            p = self._ctx.Process(
                target=_worker_main,
                args=(
                    wid,
                    self._cmd_qs[wid],
                    self._res_q,
                    dict(model_config),
                    dict(encoder_config),
                    str(device),
                    bool(amp),
                    dict(pool_kwargs),
                    os.getpid(),
                ),
                name=f"selfplay-worker-{wid}",
            )
            p.start()
            self._procs.append(p)
        ready = 0
        deadline = time.monotonic() + start_timeout
        while ready < self.num_workers:
            kind, wid, payload = self._get(deadline)
            if kind == "ready":
                ready += 1
            else:
                self.close()
                raise RuntimeError(f"자가 대국 워커 {wid} 시작 실패: {payload}")

    def _get(self, deadline: float | None) -> tuple[str, int, Any]:
        while True:
            try:
                return self._res_q.get(timeout=5.0)
            except queue.Empty:
                dead = [p.name for p in self._procs if not p.is_alive()]
                if dead:
                    self.close()
                    raise RuntimeError(f"자가 대국 워커가 비정상 종료되었습니다: {dead}")
                if deadline is not None and time.monotonic() > deadline:
                    self.close()
                    raise TimeoutError("자가 대국 워커 응답 시간 초과")

    def run(
        self,
        model: Any,
        num_games: int,
        *,
        seed: int,
        model_version: object,
    ) -> SelfPlayResult:
        """`num_games`판을 워커에 나눠 두고 합친 결과를 반환합니다. 버전이 바뀐 워커에만 가중치를 보냅니다."""
        start_t = time.perf_counter()
        base, rem = divmod(int(num_games), self.num_workers)
        state: dict[str, np.ndarray] | None = None
        jobs = 0
        for wid in range(self.num_workers):
            n = base + (1 if wid < rem else 0)
            if n <= 0:
                continue
            payload = None
            if self._sent_version[wid] != model_version:
                if state is None:
                    state = _state_dict_numpy(model)
                payload = state
                self._sent_version[wid] = model_version
            self._cmd_qs[wid].put(("run", n, int(seed) + 7919 * wid, model_version, payload))
            jobs += 1

        results: list[SelfPlayResult] = []
        while len(results) < jobs:
            kind, wid, payload = self._get(None)
            if kind == "result":
                results.append(payload)
            else:
                self.close()
                raise RuntimeError(f"자가 대국 워커 {wid} 오류:\n{payload}")
        return merge_self_play_results(results, time.perf_counter() - start_t)

    def close(self, timeout: float = 15.0) -> None:
        """워커를 종료합니다. 진행 중이던 결과는 버리며, `timeout` 안에 끝나지 않으면 강제 종료합니다."""
        if not self._procs:
            return
        for q in self._cmd_qs:
            try:
                q.put(("stop",))
            except Exception:
                pass
        deadline = time.monotonic() + timeout
        while any(p.is_alive() for p in self._procs) and time.monotonic() < deadline:
            try:  # 워커가 결과를 넣느라 막히지 않도록 큐를 비우며 대기
                self._res_q.get(timeout=0.2)
            except (queue.Empty, OSError, EOFError):
                pass
        for p in self._procs:
            if p.is_alive():
                p.terminate()
        for p in self._procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.kill()
                p.join(timeout=5.0)
        self._procs = []
        for q in [*self._cmd_qs, self._res_q]:
            q.cancel_join_thread()
            q.close()
