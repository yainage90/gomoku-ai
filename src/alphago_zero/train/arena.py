"""AlphaGo Zero 아레나(Candidate vs Best 및 vs AlphaGo 1 Policy) 배치 대국 평가 모듈."""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from src.alphago_zero.mcts.evaluator import DualHeadEvaluator
from src.alphago_zero.mcts.node import ZeroMCTSNode
from src.alphago_zero.mcts.search import BatchedAlphaGoZeroMCTS
from src.common.coords import coord_to_action
from src.env.renju import BLACK, EMPTY, WHITE, RenjuEnv


@dataclass
class ArenaResult:
    """두 모델 간 맞대결 평가 결과."""

    wins: int
    losses: int
    draws: int
    candidate_black_wins: int
    candidate_white_wins: int
    total_games: int
    win_rate: float
    avg_moves: float
    elapsed_sec: float
    candidate_black_losses: int = 0
    candidate_black_draws: int = 0
    candidate_white_losses: int = 0
    candidate_white_draws: int = 0
    pair_scores: list[float] | None = None


def _advance_root(root: ZeroMCTSNode, action: int, next_player: int) -> ZeroMCTSNode:
    child = root.children.get(action)
    if child is not None and child.to_play == next_player:
        child.clear_dirichlet_noise()
        return child
    return ZeroMCTSNode(to_play=next_player)


def _generate_paired_openings(
    cand_mcts: BatchedAlphaGoZeroMCTS,
    best_mcts: BatchedAlphaGoZeroMCTS,
    *,
    num_pairs: int,
    batch_games: int,
    num_simulations: int,
    eval_temp_moves: int,
    eval_temperature: float,
    rng: np.random.Generator,
) -> list[list[int]]:
    """쌍대 평가(흑백 교대)를 위한 `num_pairs`개의 초반 오프닝 수순을 생성합니다."""
    openings: list[list[int]] = []
    for offset in range(0, num_pairs, batch_games):
        cur_batch = min(batch_games, num_pairs - offset)
        envs = [RenjuEnv() for _ in range(cur_batch)]
        cand_roots = [ZeroMCTSNode(to_play=BLACK) for _ in range(cur_batch)]
        best_roots = [ZeroMCTSNode(to_play=BLACK) for _ in range(cur_batch)]

        for ply in range(eval_temp_moves):
            use_cand = (ply % 2 == 0)
            active = [i for i, e in enumerate(envs) if not e.done and np.any(e.get_legal_mask())]
            if not active:
                break
            mcts = cand_mcts if use_cand else best_mcts
            roots = cand_roots if use_cand else best_roots
            mcts.search_batch(
                [envs[i] for i in active],
                [roots[i] for i in active],
                num_simulations=num_simulations,
                add_dirichlet_noise=False,
            )
            for i in active:
                act, _ = roots[i].sample_action(eval_temperature, rng)
                envs[i].step(act, check_legal=False)
                if not envs[i].done:
                    cand_roots[i] = _advance_root(cand_roots[i], act, envs[i].current_player)
                    best_roots[i] = _advance_root(best_roots[i], act, envs[i].current_player)

        for e in envs:
            openings.append(e.move_history.copy())
    return openings


def evaluate_models_batched(
    candidate_eval: DualHeadEvaluator,
    best_eval: DualHeadEvaluator,
    num_games: int = 40,
    *,
    batch_games: int = 40,
    num_simulations: int = 200,
    c_puct: float = 1.5,
    eval_temp_moves: int = 4,
    eval_temperature: float = 0.5,
    paired_openings: bool = True,
    seed: int | None = None,
) -> ArenaResult:
    """`candidate_eval` vs `best_eval`을 흑/백 절반씩 교대해 배치 MCTS로 평가합니다.

    `paired_openings=True`(기본값)이고 `eval_temp_moves > 0`이면 초반 수순을 1회 생성한 뒤
    동일 오프닝으로 흑·백을 교대해 2판씩 치러 오프닝 유불리 분산을 제거합니다.
    """
    start_t = time.perf_counter()
    rng = np.random.default_rng(seed)

    cand_mcts = BatchedAlphaGoZeroMCTS(
        evaluator=candidate_eval,
        c_puct=c_puct,
        dirichlet_epsilon=0.0,
        seed=int(rng.integers(0, 2**31 - 1)),
    )
    best_mcts = BatchedAlphaGoZeroMCTS(
        evaluator=best_eval,
        c_puct=c_puct,
        dirichlet_epsilon=0.0,
        seed=int(rng.integers(0, 2**31 - 1)),
    )

    # 흑/백 정확히 절반씩 배정
    cand_colors_all = [BLACK if i % 2 == 0 else WHITE for i in range(num_games)]
    game_openings: list[list[int]] = [[] for _ in range(num_games)]
    if paired_openings and eval_temp_moves > 0 and num_games >= 2:
        num_pairs = num_games // 2
        pair_openings = _generate_paired_openings(
            cand_mcts,
            best_mcts,
            num_pairs=num_pairs,
            batch_games=batch_games,
            num_simulations=num_simulations,
            eval_temp_moves=eval_temp_moves,
            eval_temperature=eval_temperature,
            rng=rng,
        )
        for k, op in enumerate(pair_openings):
            game_openings[2 * k] = op
            game_openings[2 * k + 1] = op

    wins = 0
    losses = 0
    draws = 0
    cand_black_wins = 0
    cand_black_losses = 0
    cand_black_draws = 0
    cand_white_wins = 0
    cand_white_losses = 0
    cand_white_draws = 0
    game_scores: list[float] = [0.0] * num_games
    total_moves = 0

    for offset in range(0, num_games, batch_games):
        chunk_colors = cand_colors_all[offset : offset + batch_games]
        chunk_openings = game_openings[offset : offset + batch_games]
        cur_batch = len(chunk_colors)

        envs = [RenjuEnv() for _ in range(cur_batch)]
        for gid, op in enumerate(chunk_openings):
            for act in op:
                envs[gid].step(act, check_legal=False)
        cand_roots = [ZeroMCTSNode(to_play=envs[gid].current_player) for gid in range(cur_batch)]
        best_roots = [ZeroMCTSNode(to_play=envs[gid].current_player) for gid in range(cur_batch)]
        active_ids = [gid for gid in range(cur_batch) if not envs[gid].done]

        while active_ids:
            cand_turn: list[int] = []
            best_turn: list[int] = []

            for gid in active_ids:
                env = envs[gid]
                if env.done:
                    continue
                if not np.any(env.get_legal_mask()):
                    env.done = True
                    env.winner = -env.current_player if env.current_player == BLACK else EMPTY
                    continue
                if env.current_player == chunk_colors[gid]:
                    cand_turn.append(gid)
                else:
                    best_turn.append(gid)

            if not cand_turn and not best_turn:
                break

            if cand_turn:
                cand_mcts.search_batch(
                    [envs[g] for g in cand_turn],
                    [cand_roots[g] for g in cand_turn],
                    num_simulations=num_simulations,
                    add_dirichlet_noise=False,
                )
            if best_turn:
                best_mcts.search_batch(
                    [envs[g] for g in best_turn],
                    [best_roots[g] for g in best_turn],
                    num_simulations=num_simulations,
                    add_dirichlet_noise=False,
                )

            next_active: list[int] = []
            for gid in cand_turn:
                env = envs[gid]
                temp = eval_temperature if len(env.move_history) < eval_temp_moves else 0.0
                action, _ = cand_roots[gid].sample_action(temp, rng)
                env.step(action, check_legal=False)
                if not env.done:
                    cand_roots[gid] = _advance_root(cand_roots[gid], action, env.current_player)
                    best_roots[gid] = _advance_root(best_roots[gid], action, env.current_player)
                    next_active.append(gid)

            for gid in best_turn:
                env = envs[gid]
                temp = eval_temperature if len(env.move_history) < eval_temp_moves else 0.0
                action, _ = best_roots[gid].sample_action(temp, rng)
                env.step(action, check_legal=False)
                if not env.done:
                    cand_roots[gid] = _advance_root(cand_roots[gid], action, env.current_player)
                    best_roots[gid] = _advance_root(best_roots[gid], action, env.current_player)
                    next_active.append(gid)

            active_ids = next_active

        for gid in range(cur_batch):
            env = envs[gid]
            cand_color = chunk_colors[gid]
            global_gid = offset + gid
            total_moves += len(env.move_history)
            if env.winner == EMPTY:
                draws += 1
                game_scores[global_gid] = 0.5
                if cand_color == BLACK:
                    cand_black_draws += 1
                else:
                    cand_white_draws += 1
            elif env.winner == cand_color:
                wins += 1
                game_scores[global_gid] = 1.0
                if cand_color == BLACK:
                    cand_black_wins += 1
                else:
                    cand_white_wins += 1
            else:
                losses += 1
                game_scores[global_gid] = 0.0
                if cand_color == BLACK:
                    cand_black_losses += 1
                else:
                    cand_white_losses += 1

    pair_scores: list[float] | None = None
    if paired_openings and eval_temp_moves > 0 and num_games >= 2:
        pair_scores = [
            game_scores[2 * k] + game_scores[2 * k + 1]
            for k in range(num_games // 2)
        ]

    elapsed = time.perf_counter() - start_t
    win_rate = (wins + 0.5 * draws) / num_games if num_games > 0 else 0.0
    return ArenaResult(
        wins=wins,
        losses=losses,
        draws=draws,
        candidate_black_wins=cand_black_wins,
        candidate_white_wins=cand_white_wins,
        total_games=num_games,
        win_rate=win_rate,
        avg_moves=(total_moves / num_games) if num_games > 0 else 0.0,
        elapsed_sec=elapsed,
        candidate_black_losses=cand_black_losses,
        candidate_black_draws=cand_black_draws,
        candidate_white_losses=cand_white_losses,
        candidate_white_draws=cand_white_draws,
        pair_scores=pair_scores,
    )


@torch.inference_mode()
def evaluate_vs_alphago_policy(
    zero_eval: DualHeadEvaluator,
    alphago_policy_ckpt: str | Path,
    num_games: int = 20,
    *,
    batch_games: int = 20,
    num_simulations: int = 100,
    c_puct: float = 1.5,
    eval_temp_moves: int = 4,
    eval_temperature: float = 0.5,
    seed: int | None = None,
) -> ArenaResult:
    """AlphaGo Zero MCTS를 기존 AlphaGo 1 PolicyNetwork(SL/RL) 체크포인트와 대국 비교합니다."""
    from src.alphago.features import StateEncoder
    from src.alphago.train.sl_policy.model import PolicyNetwork

    start_t = time.perf_counter()
    rng = np.random.default_rng(seed)

    ag_model, ag_ckpt = PolicyNetwork.from_checkpoint(
        alphago_policy_ckpt, map_location=zero_eval.device
    )
    ag_model.to(zero_eval.device).eval()
    enc_cfg = ag_ckpt.get("encoder_config") or {}
    ag_encoder = StateEncoder(
        history_len=int(enc_cfg.get("history_len", 4)),
        include_forbidden=bool(enc_cfg.get("include_forbidden", False)),
    )

    zero_mcts = BatchedAlphaGoZeroMCTS(
        evaluator=zero_eval,
        c_puct=c_puct,
        dirichlet_epsilon=0.0,
        seed=int(rng.integers(0, 2**31 - 1)),
    )

    zero_colors_all = [BLACK if i % 2 == 0 else WHITE for i in range(num_games)]
    wins = 0
    losses = 0
    draws = 0
    zero_black_wins = 0
    zero_white_wins = 0
    total_moves = 0

    for offset in range(0, num_games, batch_games):
        chunk_colors = zero_colors_all[offset : offset + batch_games]
        cur_batch = len(chunk_colors)
        envs = [RenjuEnv() for _ in range(cur_batch)]
        zero_roots = [ZeroMCTSNode(to_play=BLACK) for _ in range(cur_batch)]
        active_ids = list(range(cur_batch))

        while active_ids:
            zero_turn: list[int] = []
            ag_turn: list[int] = []

            for gid in active_ids:
                env = envs[gid]
                if env.done:
                    continue
                if not np.any(env.get_legal_mask()):
                    env.done = True
                    env.winner = -env.current_player if env.current_player == BLACK else EMPTY
                    continue
                if env.current_player == chunk_colors[gid]:
                    zero_turn.append(gid)
                else:
                    ag_turn.append(gid)

            if not zero_turn and not ag_turn:
                break

            if zero_turn:
                zero_mcts.search_batch(
                    [envs[g] for g in zero_turn],
                    [zero_roots[g] for g in zero_turn],
                    num_simulations=num_simulations,
                    add_dirichlet_noise=False,
                )

            next_active: list[int] = []
            for gid in zero_turn:
                env = envs[gid]
                temp = eval_temperature if len(env.move_history) < eval_temp_moves else 0.0
                action, _ = zero_roots[gid].sample_action(temp, rng)
                env.step(action, check_legal=False)
                if not env.done:
                    zero_roots[gid] = _advance_root(zero_roots[gid], action, env.current_player)
                    next_active.append(gid)

            if ag_turn:
                states_np = np.stack([ag_encoder.encode_env(envs[g]) for g in ag_turn], axis=0)
                masks_np = np.stack([envs[g].get_legal_mask() for g in ag_turn], axis=0)
                x = torch.from_numpy(states_np).to(zero_eval.device)
                m = torch.from_numpy(masks_np).to(zero_eval.device)
                probs = ag_model.predict_probs(x, legal_mask=m).cpu().numpy()

                for idx, gid in enumerate(ag_turn):
                    env = envs[gid]
                    p = probs[idx]
                    if len(env.move_history) < eval_temp_moves and eval_temperature > 1e-6:
                        logits = np.log(np.maximum(p, 1e-12)) / eval_temperature
                        logits[~masks_np[idx]] = -np.inf
                        logits -= np.max(logits)
                        w = np.exp(logits)
                        w[~masks_np[idx]] = 0.0
                        action = int(rng.choice(len(w), p=w / w.sum()))
                    else:
                        action = int(np.argmax(p))
                    env.step(action, check_legal=False)
                    if not env.done:
                        zero_roots[gid] = _advance_root(zero_roots[gid], action, env.current_player)
                        next_active.append(gid)

            active_ids = next_active

        for gid in range(cur_batch):
            env = envs[gid]
            zc = chunk_colors[gid]
            total_moves += len(env.move_history)
            if env.winner == EMPTY:
                draws += 1
            elif env.winner == zc:
                wins += 1
                if zc == BLACK:
                    zero_black_wins += 1
                else:
                    zero_white_wins += 1
            else:
                losses += 1

    elapsed = time.perf_counter() - start_t
    win_rate = (wins + 0.5 * draws) / num_games if num_games > 0 else 0.0
    return ArenaResult(
        wins=wins,
        losses=losses,
        draws=draws,
        candidate_black_wins=zero_black_wins,
        candidate_white_wins=zero_white_wins,
        total_games=num_games,
        win_rate=win_rate,
        avg_moves=(total_moves / num_games) if num_games > 0 else 0.0,
        elapsed_sec=elapsed,
    )


def evaluate_tactical_suite(
    evaluator: DualHeadEvaluator,
    *,
    num_simulations: int = 200,
    c_puct: float = 1.5,
    seed: int = 42,
) -> dict[str, Any]:
    """고정 전술 국면 세트(즉승/필수방어/4-3/활삼 방어)에 대한 정답률을 측정합니다."""
    cases: list[tuple[str, list[str], set[str]]] = [
        (
            "immediate_win",
            "d8 c8 e8 a1 f8 c1 g8 e2".split(),
            {"h8"},
        ),
        (
            "forced_block",
            "c8 d8 a1 e8 c1 f8 e2 g8".split(),
            {"h8"},
        ),
        (
            "black_four_three",
            "i8 a1 j8 c1 k8 e1 h6 g1 h7 i1".split(),
            {"h8", "l8"},
        ),
        (
            "block_open_three",
            "h7 a1 h8 c1 h9".split(),
            {"h6", "h10"},
        ),
    ]

    envs: list[RenjuEnv] = []
    expected_sets: list[set[int]] = []
    for _, moves, expected in cases:
        env = RenjuEnv()
        for m in moves:
            env.step(coord_to_action(m))
        envs.append(env)
        expected_sets.append({coord_to_action(m) for m in expected})

    mcts = BatchedAlphaGoZeroMCTS(
        evaluator=evaluator,
        c_puct=c_puct,
        dirichlet_epsilon=0.0,
        seed=seed,
    )
    roots = [ZeroMCTSNode(to_play=e.current_player) for e in envs]
    mcts.search_batch(envs, roots, num_simulations=num_simulations, add_dirichlet_noise=False)

    rng = np.random.default_rng(seed)
    passed = 0
    details: dict[str, bool] = {}
    for (name, _, _), root, exp in zip(cases, roots, expected_sets):
        action, _ = root.sample_action(0.0, rng)
        ok = action in exp
        details[name] = ok
        if ok:
            passed += 1

    total = len(cases)
    return {
        "accuracy": round(passed / total, 4) if total > 0 else 0.0,
        "passed": passed,
        "total": total,
        "cases": details,
    }
