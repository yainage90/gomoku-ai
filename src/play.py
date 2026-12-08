"""AlphaGo 1 / AlphaGo Zero MCTS 기반 15x15 렌주(오목) 대국 CLI.

사용 예시:
    # 사람(흑) vs AlphaGo 1 MCTS AI(백)
    uv run python -m src.play

    # 사람(흑) vs AlphaGo Zero MCTS AI(백)
    uv run python -m src.play --engine alphago-zero --sims 400

    # AlphaGo 1 vs AlphaGo Zero 대국 관전
    uv run python -m src.play --mode ai-vs-ai --engine alphago --opponent alphago-zero

    # AI(MCTS) vs AI(RL Policy 단독) 대국 관전
    uv run python -m src.play --mode ai-vs-ai --opponent policy --opponent-ckpt checkpoints/alphago/rl_policy/best.pt
"""

import argparse
import sys
from pathlib import Path

from src.alphago.mcts import (
    DEFAULT_MCTS_CONFIG_PATH,
    AlphaGoMCTS,
    MCTSConfig,
    MCTSPlayer,
    PolicyPlayer,
)
from src.alphago_zero.mcts import (
    DEFAULT_ZERO_MCTS_CONFIG_PATH,
    AlphaGoZeroMCTS,
    ZeroMCTSConfig,
    ZeroMCTSPlayer,
)
from src.common.coords import action_to_coord, coord_to_action, player_label
from src.common.player import BasePlayer, SearchPlayer, SearchResult
from src.env.renju import BLACK, BOARD_SIZE, EMPTY, WHITE, RenjuEnv


def render_board(
    env: RenjuEnv,
    *,
    show_forbidden: bool = False,
    use_color: bool = True,
) -> str:
    """현재 15x15 보드를 마지막 착수 강조와 함께 포맷팅합니다."""
    last_action = env.move_history[-1] if env.move_history else None
    last_rc = divmod(last_action, BOARD_SIZE) if last_action is not None else None

    forbidden_set: set[tuple[int, int]] = set()
    if show_forbidden and not env.done and env.current_player == BLACK:
        legal_mask = env.get_legal_mask()
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if env.board[r, c] == EMPTY and not legal_mask[r * BOARD_SIZE + c]:
                    forbidden_set.add((r, c))

    bold_yellow = "\033[1;33m" if use_color else ""
    cyan = "\033[36m" if use_color else ""
    red = "\033[31m" if use_color else ""
    dim = "\033[90m" if use_color else ""
    reset = "\033[0m" if use_color else ""

    header = "    " + " ".join(chr(ord("a") + c) for c in range(BOARD_SIZE))
    lines = [header]
    for r in range(BOARD_SIZE - 1, -1, -1):
        cells: list[str] = []
        for c in range(BOARD_SIZE):
            val = int(env.board[r, c])
            is_last = last_rc == (r, c)
            if val == BLACK:
                sym = f"{bold_yellow}X{reset}" if is_last else f"{cyan}X{reset}"
            elif val == WHITE:
                sym = f"{bold_yellow}O{reset}" if is_last else "O"
            elif (r, c) in forbidden_set:
                sym = f"{red}!{reset}"
            else:
                # 화점(천원 h8, 귀 4곳 d4/d12/l4/l12) 표시
                if (r, c) in {(7, 7), (3, 3), (3, 11), (11, 3), (11, 11)}:
                    sym = f"{dim}+{reset}"
                else:
                    sym = f"{dim}.{reset}"
            cells.append(sym)
        lines.append(f"{r + 1:2d}  " + " ".join(cells) + f"  {r + 1:2d}")
    lines.append(header)
    return "\n".join(lines)


def format_search_summary(result: SearchResult, player: int) -> str:
    """MCTS 탐색 결과 요약 문자열을 생성합니다."""
    coord = action_to_coord(result.action)
    speed = result.simulations / result.elapsed_sec if result.elapsed_sec > 0 else 0.0
    lines = [
        f"[{player_label(player)} AI] 착수: {coord} | "
        f"승률: {result.win_rate * 100:.1f}% (Q={result.q_value:+.3f}) | "
        f"시뮬레이션: {result.simulations}회 ({result.elapsed_sec:.2f}초, {speed:.1f} sims/s)"
    ]
    if result.top_moves:
        cand_strs = []
        for m in result.top_moves:
            c = action_to_coord(int(m["action"]))
            v = int(m["visits"])
            wr = 0.5 * (float(m["q_value"]) + 1.0) * 100.0
            p = float(m["prior"]) * 100.0
            cand_strs.append(f"{c}(N={v}, W={wr:.1f}%, P={p:.1f}%)")
        lines.append("  상위 후보: " + ", ".join(cand_strs))
    return "\n".join(lines)


def play_human_vs_ai(
    ai_player: SearchPlayer,
    *,
    human_color: int = BLACK,
    show_forbidden: bool = True,
    use_color: bool = True,
) -> None:
    """사람 vs AlphaGo MCTS AI 인터랙티브 대국 루프."""
    env = RenjuEnv()
    ai_player.reset()

    print("=" * 60)
    print(f"  15x15 렌주 ({ai_player.name} 대국)")
    print(f"  사람: {player_label(human_color)}  vs  AI: {player_label(-human_color)}")
    print("  명령어: 좌표(예: h8), undo(무르기), hint(추천수), quit(종료)")
    print("=" * 60)

    while not env.done:
        print()
        print(render_board(env, show_forbidden=show_forbidden, use_color=use_color))
        turn_num = len(env.move_history) + 1
        last_str = action_to_coord(env.move_history[-1]) if env.move_history else "-"
        print(f"수순: {turn_num}수째 | 차례: {player_label(env.current_player)} | 직전 수: {last_str}")

        if env.current_player == human_color:
            while True:
                try:
                    raw = input("착수 입력 (예: h8 / undo / hint / quit): ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\n대국을 종료합니다.")
                    return

                cmd = raw.lower()
                if cmd in {"quit", "q", "exit", "resign"}:
                    print(f"{player_label(human_color)} 기권. {player_label(-human_color)} 승리!")
                    return

                if cmd in {"undo", "u"}:
                    if len(env.move_history) < 2:
                        print("무를 수 있는 착수 기록이 부족합니다.")
                        continue
                    env.undo()
                    env.undo()
                    ai_player.reset()
                    print("최근 2수를 무르고 보드를 복원했습니다.")
                    break

                if cmd in {"hint", "h"}:
                    print("AI가 현재 국면을 분석 중입니다...")
                    hint_res = ai_player.select_move(env)
                    print(format_search_summary(hint_res, env.current_player))
                    continue

                try:
                    action = coord_to_action(raw)
                except ValueError as exc:
                    print(f"입력 오류: {exc}")
                    continue

                if not env.is_legal(action):
                    r, c = divmod(action, BOARD_SIZE)
                    if env.board[r, c] != EMPTY:
                        print(f"이미 돌이 놓인 자리입니다: {action_to_coord(action)}")
                    elif env.current_player == BLACK and env.is_forbidden(r, c):
                        print(f"흑 금수(3-3/4-4/장목) 자리에는 둘 수 없습니다: {action_to_coord(action)}")
                    else:
                        print(f"둘 수 없는 위치입니다: {action_to_coord(action)}")
                    continue

                env.step(action)
                ai_player.notify_move(action)
                break
        else:
            print(f"{player_label(env.current_player)} AI 탐색 중...")
            res = ai_player.select_move(env)
            print(format_search_summary(res, env.current_player))
            env.step(res.action)
            ai_player.notify_move(res.action)

    print()
    print(render_board(env, show_forbidden=False, use_color=use_color))
    if env.winner == EMPTY:
        print("대국 종료: 무승부!")
    else:
        winner_who = "사람" if env.winner == human_color else "AI"
        print(f"대국 종료: {player_label(env.winner)} ({winner_who}) 승리! (총 {len(env.move_history)}수)")


def play_ai_vs_ai(
    black_player: BasePlayer,
    white_player: BasePlayer,
    *,
    show_board_each_move: bool = True,
    use_color: bool = True,
) -> int:
    """AI vs AI 대국을 진행하고 승자(BLACK=1, WHITE=-1, EMPTY=0)를 반환합니다."""
    env = RenjuEnv()
    black_player.reset()
    white_player.reset()

    print("=" * 60)
    print(f"  AI vs AI 대국: 흑={black_player.name} vs 백={white_player.name}")
    print("=" * 60)

    while not env.done:
        current = black_player if env.current_player == BLACK else white_player
        turn_num = len(env.move_history) + 1

        move_out = current.select_move(env)
        if isinstance(move_out, SearchResult):
            action = move_out.action
            print(f"#{turn_num:3d} " + format_search_summary(move_out, env.current_player))
        else:
            action = int(move_out)
            print(f"#{turn_num:3d} [{player_label(env.current_player)} {current.name}] 착수: {action_to_coord(action)}")

        env.step(action)
        black_player.notify_move(action)
        white_player.notify_move(action)

        if show_board_each_move:
            print(render_board(env, show_forbidden=False, use_color=use_color))
            print()

    if not show_board_each_move:
        print(render_board(env, show_forbidden=False, use_color=use_color))
    print(f"대국 종료: {player_label(env.winner)} 승리! (총 {len(env.move_history)}수)")
    return env.winner


def _load_alphago_config(args: argparse.Namespace) -> MCTSConfig:
    cfg = MCTSConfig.from_file(args.config)
    overrides = {
        "num_simulations": args.sims,
        "time_limit": args.time_limit,
        "mixing_lambda": args.mixing_lambda,
        "c_puct": args.c_puct,
        "policy_checkpoint": args.policy_ckpt,
        "value_checkpoint": args.value_ckpt,
        "rollout_checkpoint": args.rollout_ckpt,
        "device": args.device,
        "rollout_device": args.rollout_device,
        "seed": args.seed,
    }
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    cfg.__post_init__()
    return cfg


def _load_zero_config(args: argparse.Namespace) -> ZeroMCTSConfig:
    cfg = ZeroMCTSConfig.from_file(args.zero_config)
    overrides = {
        "num_simulations": args.sims,
        "time_limit": args.time_limit,
        "c_puct": args.c_puct,
        "checkpoint": args.zero_ckpt,
        "device": args.device,
        "seed": args.seed,
    }
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    cfg.__post_init__()
    return cfg


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AlphaGo 1 / AlphaGo Zero 15x15 렌주 대국 CLI")
    parser.add_argument(
        "--engine",
        choices=["alphago", "alphago-zero"],
        default="alphago",
        help="주 AI 엔진 선택 (기본: alphago)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_MCTS_CONFIG_PATH,
        help="AlphaGo 1 MCTS YAML 설정 파일 경로",
    )
    parser.add_argument(
        "--zero-config",
        type=Path,
        default=DEFAULT_ZERO_MCTS_CONFIG_PATH,
        help="AlphaGo Zero MCTS YAML 설정 파일 경로",
    )
    parser.add_argument(
        "--zero-ckpt",
        type=Path,
        default=None,
        help="AlphaGo Zero Dual-Head 체크포인트 경로",
    )
    parser.add_argument(
        "--mode",
        choices=["human", "ai-vs-ai"],
        default="human",
        help="대국 모드 (human: 사람 vs AI, ai-vs-ai: AI vs AI)",
    )
    parser.add_argument(
        "--human-color",
        choices=["black", "white"],
        default="black",
        help="human 모드에서 사람의 돌 색 (기본: black)",
    )
    parser.add_argument("--sims", type=int, default=None, help="수당 MCTS 시뮬레이션 횟수")
    parser.add_argument("--time-limit", type=float, default=None, help="수당 탐색 제한 시간(초)")
    parser.add_argument("--lambda", dest="mixing_lambda", type=float, default=None, help="Value/Rollout 혼합 가중치 (0=Value만, 0.5=AlphaGo1 기본, 1=Rollout만)")
    parser.add_argument("--c-puct", type=float, default=None, help="PUCT 탐색 상수")
    parser.add_argument("--policy-ckpt", type=Path, default=None, help="AlphaGo 1 사전확률 Policy 체크포인트")
    parser.add_argument("--value-ckpt", type=Path, default=None, help="AlphaGo 1 Value Network 체크포인트")
    parser.add_argument("--rollout-ckpt", type=Path, default=None, help="AlphaGo 1 Rollout Policy 체크포인트")
    parser.add_argument("--device", type=str, default=None, help="추론 장치 (auto/cuda/cpu)")
    parser.add_argument("--rollout-device", type=str, default=None, help="롤아웃 추론 장치 (cpu/cuda/auto)")
    parser.add_argument("--seed", type=int, default=None, help="난수 시드")

    # AI vs AI 전용 옵션
    parser.add_argument(
        "--opponent",
        choices=["mcts", "policy", "alphago", "alphago-zero"],
        default="mcts",
        help="ai-vs-ai 모드에서 백(상대) 플레이어 유형 (mcts: 주 엔진과 동일 모델)",
    )
    parser.add_argument(
        "--opponent-ckpt",
        type=Path,
        default=Path("checkpoints/alphago/rl_policy/best.pt"),
        help="--opponent policy 사용 시 체크포인트 경로",
    )
    parser.add_argument("--quiet-board", action="store_true", help="ai-vs-ai에서 매 수 보드 출력 생략")
    parser.add_argument("--no-color", action="store_true", help="ANSI 컬러 출력 비활성화")
    parser.add_argument("--hide-forbidden", action="store_true", help="흑 차례 금수(!) 표시 숨기기")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    use_color = not args.no_color and sys.stdout.isatty()

    if args.engine == "alphago":
        ag_cfg = _load_alphago_config(args)
        print(
            f"AlphaGo 1 모델 로드 중... (policy={ag_cfg.policy_checkpoint}, "
            f"value={ag_cfg.value_checkpoint}, rollout={ag_cfg.rollout_checkpoint}, "
            f"lambda={ag_cfg.mixing_lambda}, sims={ag_cfg.num_simulations})"
        )
        ai_player: SearchPlayer = MCTSPlayer.from_config(ag_cfg, name="AlphaGo-MCTS")
        device_for_opp = ag_cfg.device
        seed_for_opp = ag_cfg.seed
    else:
        zero_cfg = _load_zero_config(args)
        print(
            f"AlphaGo Zero 모델 로드 중... (ckpt={zero_cfg.checkpoint}, "
            f"sims={zero_cfg.num_simulations}, c_puct={zero_cfg.c_puct})"
        )
        ai_player = ZeroMCTSPlayer.from_config(zero_cfg, name="AlphaGoZero-MCTS")
        device_for_opp = zero_cfg.device
        seed_for_opp = zero_cfg.seed

    if args.mode == "human":
        human_color = BLACK if args.human_color == "black" else WHITE
        play_human_vs_ai(
            ai_player,
            human_color=human_color,
            show_forbidden=not args.hide_forbidden,
            use_color=use_color,
        )
    else:
        if args.opponent == "mcts":
            if isinstance(ai_player, MCTSPlayer):
                white_player: BasePlayer = MCTSPlayer(
                    AlphaGoMCTS(evaluator=ai_player.mcts.evaluator, config=ai_player.mcts.config),
                    name="AlphaGo-MCTS-White",
                )
            elif isinstance(ai_player, ZeroMCTSPlayer):
                white_player = ZeroMCTSPlayer(
                    AlphaGoZeroMCTS(evaluator=ai_player.mcts.evaluator, config=ai_player.mcts.config),
                    name="AlphaGoZero-MCTS-White",
                )
            else:
                raise RuntimeError("지원하지 않는 주 AI 플레이어 유형입니다.")
        elif args.opponent == "alphago":
            opp_ag_cfg = _load_alphago_config(args)
            white_player = MCTSPlayer.from_config(opp_ag_cfg, name="AlphaGo-MCTS")
        elif args.opponent == "alphago-zero":
            opp_zero_cfg = _load_zero_config(args)
            white_player = ZeroMCTSPlayer.from_config(opp_zero_cfg, name="AlphaGoZero-MCTS")
        else:
            white_player = PolicyPlayer(
                args.opponent_ckpt,
                device=device_for_opp,
                temperature=0.0,
                seed=seed_for_opp,
                name=f"Policy({args.opponent_ckpt.parent.name})",
            )
        play_ai_vs_ai(
            ai_player,
            white_player,
            show_board_each_move=not args.quiet_board,
            use_color=use_color,
        )


if __name__ == "__main__":
    main()
