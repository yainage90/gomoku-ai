"""AlphaGo-1 엔진 두 개(MCTS 또는 정책 단독)의 대국 평가 스크립트.

빈 판에서 결정적(move_temperature=0) 대국을 두면 같은 판만 반복되므로,
코퍼스 test 기보의 앞 `--opening-moves`수를 오프닝으로 쓰고 오프닝마다 흑백을 바꿔 두 판씩 둡니다.
결과는 `matches/*.json`에 저장합니다.

사용 예시:
    # v2 MCTS vs v1 MCTS, 오프닝 10개 × 흑백 교대 = 20판
    uv run python -m src.alphago.eval.match \
        --a mcts:src/alphago/mcts/config_v2.yaml --a-name v2 \
        --b mcts:src/alphago/mcts/config.yaml --b-name v1 \
        --openings 10 --sims 240 --workers 4

    # v2 SL 정책 vs v1 SL 정책 (MCTS 없이), 100판
    uv run python -m src.alphago.eval.match \
        --a policy:checkpoints/alphago_v2/sl_policy/best.pt --a-name v2-sl \
        --b policy:checkpoints/alphago/sl_policy/best.pt --b-name v1-sl \
        --openings 50
"""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.alphago.data.corpus import canonical_key
from src.common.coords import action_to_coord
from src.common.player import BasePlayer, SearchResult
from src.env.renju import BLACK, WHITE, RenjuEnv

KST = timezone(timedelta(hours=9))


@dataclass
class EngineSpec:
    """`kind:path` 형식의 엔진 지정. kind는 `mcts`(MCTS 설정 yaml) 또는 `policy`(정책 체크포인트)."""

    kind: str
    path: Path
    name: str

    @classmethod
    def parse(cls, text: str, name: str) -> "EngineSpec":
        kind, sep, path = text.partition(":")
        if not sep or kind not in ("mcts", "policy"):
            raise argparse.ArgumentTypeError(f"엔진은 'mcts:<config.yaml>' 또는 'policy:<ckpt.pt>' 형식이어야 합니다: {text}")
        return cls(kind=kind, path=Path(path), name=name)


def build_player(spec: EngineSpec, *, sims: int | None, device: str, seed: int) -> BasePlayer:
    """엔진 지정에서 플레이어를 만듭니다. MCTS는 sims 외 설정을 yaml 그대로 씁니다."""
    from src.alphago.mcts import MCTSConfig, MCTSPlayer, PolicyPlayer

    if spec.kind == "policy":
        return PolicyPlayer(spec.path, device=device, temperature=0.0, seed=seed, name=spec.name)
    cfg = MCTSConfig.from_file(spec.path)
    if sims is not None:
        cfg.num_simulations = sims
        cfg.time_limit = None
    cfg.device = device
    cfg.seed = seed
    cfg.__post_init__()
    return MCTSPlayer.from_config(cfg, name=spec.name)


def engine_files(spec: EngineSpec) -> list[Path]:
    """기록용: 엔진이 쓰는 체크포인트 파일 목록."""
    if spec.kind == "policy":
        return [spec.path]
    from src.alphago.mcts import MCTSConfig

    cfg = MCTSConfig.from_file(spec.path)
    return [p for p in (cfg.policy_checkpoint, cfg.value_checkpoint, cfg.rollout_checkpoint) if p is not None]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_openings(npz_path: Path, num_openings: int, opening_moves: int, seed: int) -> list[list[int]]:
    """test 기보에서 대칭 중복 없는 앞 `opening_moves`수 오프닝을 뽑습니다 (오프닝 직후 판이 끝나지 않은 것만)."""
    with np.load(npz_path) as d:
        moves = d["moves"].astype(np.int64)
        offsets = d["offsets"]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(offsets) - 1)
    seen: set[bytes] = set()
    openings: list[list[int]] = []
    for g in order:
        start, end = int(offsets[g]), int(offsets[g + 1])
        if end - start <= opening_moves:
            continue
        opening = [int(m) for m in moves[start : start + opening_moves]]
        key = canonical_key(opening)
        if key in seen:
            continue
        env = RenjuEnv()
        try:
            for a in opening:
                env.step(a)
        except ValueError:
            continue
        if env.done:
            continue
        seen.add(key)
        openings.append(opening)
        if len(openings) >= num_openings:
            break
    if len(openings) < num_openings:
        raise ValueError(f"오프닝을 {num_openings}개 뽑지 못했습니다 ({len(openings)}개)")
    return openings


def play_game(black: BasePlayer, white: BasePlayer, opening: list[int]) -> dict[str, Any]:
    """오프닝을 둔 뒤 끝까지 대국하고 기록을 반환합니다."""
    env = RenjuEnv()
    black.reset()
    white.reset()
    for a in opening:
        env.step(a)
        black.notify_move(a)
        white.notify_move(a)
    sims: list[int] = []
    t0 = time.perf_counter()
    while not env.done:
        current = black if env.current_player == BLACK else white
        out = current.select_move(env)
        if isinstance(out, SearchResult):
            action = out.action
            sims.append(int(out.simulations))
        else:
            action = int(out)
        env.step(action)
        black.notify_move(action)
        white.notify_move(action)
    return {
        "winner_color": {BLACK: "black", WHITE: "white"}.get(env.winner, "draw"),
        "plies": len(env.move_history),
        "moves": [action_to_coord(a) for a in env.move_history],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "mean_simulations": float(np.mean(sims)) if sims else None,
    }


_WORKER: dict[str, Any] = {}


def _init_worker(spec_a: EngineSpec, spec_b: EngineSpec, sims: int | None, device: str, seed: int, threads: int) -> None:
    import torch

    torch.set_num_threads(threads)
    wseed = seed + os.getpid() % 10000
    _WORKER["a"] = build_player(spec_a, sims=sims, device=device, seed=wseed)
    _WORKER["b"] = build_player(spec_b, sims=sims, device=device, seed=wseed + 1)


def _run_task(task: tuple[int, int, list[int], bool]) -> dict[str, Any]:
    game_id, opening_id, opening, a_is_black = task
    a, b = _WORKER["a"], _WORKER["b"]
    black, white = (a, b) if a_is_black else (b, a)
    rec = play_game(black, white, opening)
    winner = rec.pop("winner_color")
    rec_out: dict[str, Any] = {
        "game_id": game_id,
        "opening_id": opening_id,
        "opening": [action_to_coord(m) for m in opening],
        "black": black.name,
        "white": white.name,
        "winner": {"black": black.name, "white": white.name}.get(winner, "draw"),
    }
    rec_out.update(rec)
    return rec_out


def summarize(games: list[dict[str, Any]], name_a: str, name_b: str) -> dict[str, Any]:
    n = len(games)
    wins_a = sum(g["winner"] == name_a for g in games)
    wins_b = sum(g["winner"] == name_b for g in games)
    draws = n - wins_a - wins_b
    score = (wins_a + 0.5 * draws) / n if n else 0.0
    # 정규근사 95% 구간 (판 수가 적으면 넓음)
    half = 1.96 * math.sqrt(max(score * (1 - score), 1e-9) / n) if n else 0.0
    a_black = [g for g in games if g["black"] == name_a]
    a_white = [g for g in games if g["white"] == name_a]
    return {
        "games": n,
        f"{name_a}_wins": wins_a,
        f"{name_b}_wins": wins_b,
        "draws": draws,
        f"{name_a}_score": round(score, 4),
        "score_95ci": [round(max(0.0, score - half), 4), round(min(1.0, score + half), 4)],
        f"{name_a}_wins_as_black": sum(g["winner"] == name_a for g in a_black),
        f"{name_a}_wins_as_white": sum(g["winner"] == name_a for g in a_white),
        "mean_plies": round(float(np.mean([g["plies"] for g in games])), 1) if n else 0.0,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AlphaGo-1 엔진 대국 평가 (흑백 교대, 코퍼스 오프닝)")
    p.add_argument("--a", required=True, help="엔진 A: mcts:<config.yaml> 또는 policy:<ckpt.pt>")
    p.add_argument("--b", required=True, help="엔진 B: mcts:<config.yaml> 또는 policy:<ckpt.pt>")
    p.add_argument("--a-name", default="A")
    p.add_argument("--b-name", default="B")
    p.add_argument("--openings", type=int, default=10, help="오프닝 개수 (판 수 = 2배)")
    p.add_argument("--opening-moves", type=int, default=4, help="오프닝으로 쓸 기보 앞 수")
    p.add_argument("--openings-from", type=Path, default=Path("dataset/corpus/test.npz"))
    p.add_argument("--sims", type=int, default=None, help="MCTS 수당 시뮬레이션 (양쪽 동일하게 덮어씀)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threads-per-worker", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=None, help="결과 json 경로 (기본: matches/<날짜>-<A>-vs-<B>-<N>g.json)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.a_name == args.b_name:
        raise SystemExit("--a-name과 --b-name은 달라야 합니다.")
    spec_a = EngineSpec.parse(args.a, args.a_name)
    spec_b = EngineSpec.parse(args.b, args.b_name)

    openings = sample_openings(args.openings_from, args.openings, args.opening_moves, args.seed)
    tasks: list[tuple[int, int, list[int], bool]] = []
    for oi, op in enumerate(openings):
        tasks.append((2 * oi, oi, op, True))
        tasks.append((2 * oi + 1, oi, op, False))

    init_args = (spec_a, spec_b, args.sims, args.device, args.seed, args.threads_per_worker)
    games: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    print(f"{args.a_name} vs {args.b_name}: {len(tasks)}판 (오프닝 {len(openings)}개 × 흑백), workers={args.workers}", flush=True)

    def report(rec: dict[str, Any]) -> None:
        games.append(rec)
        wins_a = sum(g["winner"] == args.a_name for g in games)
        print(
            f"[{len(games):3d}/{len(tasks)}] game {rec['game_id']:3d} 흑={rec['black']} 백={rec['white']} "
            f"승={rec['winner']} ({rec['plies']}수, {rec['elapsed_sec']:.0f}s) | {args.a_name} {wins_a}/{len(games)}",
            flush=True,
        )

    if args.workers <= 1:
        _init_worker(*init_args)
        for t in tasks:
            report(_run_task(t))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers, initializer=_init_worker, initargs=init_args) as pool:
            for rec in pool.imap_unordered(_run_task, tasks):
                report(rec)

    games.sort(key=lambda g: g["game_id"])
    summary = summarize(games, args.a_name, args.b_name)
    now = datetime.now(KST)
    result = {
        "date_kst": now.strftime("%Y-%m-%d %H:%M"),
        "rules": "15x15 Renju (src.env.renju.RenjuEnv)",
        "engines": {
            s.name: {
                "spec": f"{s.kind}:{s.path}",
                "checkpoints_sha256": {str(p): sha256_file(p) for p in engine_files(s)},
            }
            for s in (spec_a, spec_b)
        },
        "simulations_per_move": args.sims,
        "opening_moves": args.opening_moves,
        "openings_from": str(args.openings_from),
        "device": args.device,
        "seed": args.seed,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "games": games,
    }
    out = args.out or Path("matches") / f"{now:%Y-%m-%d}-{args.a_name}-vs-{args.b_name}-{len(games)}g.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
