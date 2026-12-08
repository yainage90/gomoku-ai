"""RenjuNet XML(.rif) 데이터셋을 SL 학습용 압축 NumPy 분할 파일로 전처리합니다.

출력 포맷 (dataset/processed/{train,val,test}.npz):
    - moves:    uint8[total_moves]     1차원 착수 인덱스 (row * 15 + col, 0..224)
    - offsets:  int64[num_games + 1]   각 대국의 `moves` 시작/끝 인덱스
    - results:  int8[num_games]        흑 기준 승패: +1(흑승), -1(백승), 0(무승부)
    - game_ids: int32[num_games]       원본 RenjuNet 대국 ID
    - years:    int16[num_games]       대회 연도 (미상 시 0)
    - rated:    uint8[num_games]       공식 레이팅 대회 여부 (1: 공식, 0: 비공식)
    - rule_ids: uint8[num_games]       RenjuNet 세부 규칙 ID (모두 category=1 렌주)
"""

import argparse
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BOARD_SIZE = 15
NUM_CELLS = BOARD_SIZE * BOARD_SIZE

DEFAULT_INPUT_PATH = Path("dataset/renjunet/renjunet_v10_20261128.rif")
DEFAULT_OUTPUT_DIR = Path("dataset/processed")

RESULT_MAP: dict[str, int] = {
    "1": 1,
    "0": -1,
    "0.5": 0,
}


@dataclass(slots=True)
class GameRecord:
    game_id: int
    rule_id: int
    year: int
    rated: int
    result: int
    moves: list[int]


def coord_to_index(token: str) -> int:
    """RenjuNet 좌표 문자열(예: 'h8')을 0..224 인덱스(row * 15 + col)로 변환합니다."""
    if len(token) < 2 or len(token) > 3:
        raise ValueError(f"유효하지 않은 좌표 토큰입니다: {token!r}")
    col = ord(token[0].lower()) - ord("a")
    row = int(token[1:]) - 1
    if not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE):
        raise ValueError(f"보드 범위를 벗어난 좌표입니다: {token!r} -> ({row}, {col})")
    return row * BOARD_SIZE + col


def index_to_coord(idx: int) -> str:
    """0..224 인덱스를 RenjuNet 좌표 문자열(예: 'h8')로 되돌립니다."""
    row, col = divmod(idx, BOARD_SIZE)
    return f"{chr(ord('a') + col)}{row + 1}"


def parse_renjunet_xml(
    xml_path: Path,
    *,
    min_moves: int = 5,
    rated_only: bool = False,
) -> tuple[list[GameRecord], dict[str, int]]:
    """RenjuNet .rif XML을 스트리밍 파싱하여 유효한 15x15 렌주(category=1) 기보를 추출합니다."""
    renju_rule_ids: set[str] = set()
    tournament_year: dict[str, int] = {}
    tournament_rated: dict[str, int] = {}

    games: list[GameRecord] = []
    stats = {
        "total_xml_games": 0,
        "skipped_non_renju": 0,
        "skipped_empty_moves": 0,
        "skipped_too_short": 0,
        "skipped_unrated": 0,
        "skipped_invalid_result": 0,
        "skipped_invalid_or_duplicate_moves": 0,
        "kept_games": 0,
        "kept_positions": 0,
    }

    for _, elem in ET.iterparse(xml_path, events=("end",)):
        tag = elem.tag

        if tag == "rule":
            # category="1"인 렌주 룰 ID만 수집
            if elem.attrib.get("category") == "1":
                renju_rule_ids.add(elem.attrib["id"])
            elem.clear()

        elif tag == "tournament":
            tid = elem.attrib["id"]
            tournament_year[tid] = int(elem.attrib.get("year") or 0)
            tournament_rated[tid] = int(elem.attrib.get("rated") or 0)
            elem.clear()

        elif tag == "game":
            stats["total_xml_games"] += 1
            attrib = elem.attrib
            rule_id_str = attrib.get("rule", "")

            if rule_id_str not in renju_rule_ids:
                stats["skipped_non_renju"] += 1
                elem.clear()
                continue

            move_elem = elem.find("move")
            move_text = move_elem.text.strip() if (move_elem is not None and move_elem.text) else ""
            if not move_text:
                stats["skipped_empty_moves"] += 1
                elem.clear()
                continue

            tokens = move_text.split()
            if len(tokens) < min_moves:
                stats["skipped_too_short"] += 1
                elem.clear()
                continue

            tid = attrib.get("tournament", "")
            is_rated = tournament_rated.get(tid, 0)
            if rated_only and is_rated != 1:
                stats["skipped_unrated"] += 1
                elem.clear()
                continue

            bresult = attrib.get("bresult", "")
            if bresult not in RESULT_MAP:
                stats["skipped_invalid_result"] += 1
                elem.clear()
                continue

            try:
                move_indices = [coord_to_index(tok) for tok in tokens]
            except ValueError:
                stats["skipped_invalid_or_duplicate_moves"] += 1
                elem.clear()
                continue

            # 같은 좌표에 중복 착수가 기록된 오염 기보 제외
            if len(move_indices) != len(set(move_indices)):
                stats["skipped_invalid_or_duplicate_moves"] += 1
                elem.clear()
                continue

            games.append(
                GameRecord(
                    game_id=int(attrib["id"]),
                    rule_id=int(rule_id_str),
                    year=tournament_year.get(tid, 0),
                    rated=is_rated,
                    result=RESULT_MAP[bresult],
                    moves=move_indices,
                )
            )
            stats["kept_games"] += 1
            stats["kept_positions"] += len(move_indices)
            elem.clear()

    return games, stats


def save_split(path: Path, games: list[GameRecord]) -> dict[str, int]:
    """GameRecord 목록을 압축 Ragged Array(.npz) 포맷으로 저장합니다."""
    num_games = len(games)
    offsets = np.zeros(num_games + 1, dtype=np.int64)
    results = np.empty(num_games, dtype=np.int8)
    game_ids = np.empty(num_games, dtype=np.int32)
    years = np.empty(num_games, dtype=np.int16)
    rated = np.empty(num_games, dtype=np.uint8)
    rule_ids = np.empty(num_games, dtype=np.uint8)

    total_moves = sum(len(g.moves) for g in games)
    moves = np.empty(total_moves, dtype=np.uint8)

    cursor = 0
    for i, g in enumerate(games):
        length = len(g.moves)
        moves[cursor : cursor + length] = g.moves
        cursor += length
        offsets[i + 1] = cursor
        results[i] = g.result
        game_ids[i] = g.game_id
        years[i] = g.year
        rated[i] = g.rated
        rule_ids[i] = g.rule_id

    np.savez_compressed(
        path,
        moves=moves,
        offsets=offsets,
        results=results,
        game_ids=game_ids,
        years=years,
        rated=rated,
        rule_ids=rule_ids,
    )

    return {
        "num_games": num_games,
        "num_positions": total_moves,
        "black_wins": int(np.sum(results == 1)),
        "white_wins": int(np.sum(results == -1)),
        "draws": int(np.sum(results == 0)),
    }


def load_processed_split(path: str | Path) -> dict[str, np.ndarray]:
    """전처리된 .npz 분할 파일을 메모리로 불러옵니다."""
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def preprocess_renjunet(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    min_moves: int = 5,
    rated_only: bool = False,
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> dict:
    """RenjuNet 전체 전처리를 수행하고 train/val/test.npz 및 metadata.json을 저장합니다."""
    if not input_path.exists():
        raise FileNotFoundError(f"RenjuNet 파일을 찾을 수 없습니다: {input_path}")
    if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0 and val_ratio + test_ratio < 1.0):
        raise ValueError(f"잘못된 분할 비율입니다: val={val_ratio}, test={test_ratio}")

    games, filter_stats = parse_renjunet_xml(
        input_path,
        min_moves=min_moves,
        rated_only=rated_only,
    )

    # 같은 대국의 포지션이 train/val/test에 섞이지 않도록 게임 단위로 셔플
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(games))
    shuffled = [games[i] for i in perm]

    n = len(shuffled)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_val - n_test

    splits = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    split_stats = {}
    for split_name, split_games in splits.items():
        split_path = output_dir / f"{split_name}.npz"
        split_stats[split_name] = save_split(split_path, split_games)

    metadata = {
        "source": str(input_path),
        "board_size": BOARD_SIZE,
        "config": {
            "min_moves": min_moves,
            "rated_only": rated_only,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "seed": seed,
        },
        "filter_stats": filter_stats,
        "splits": split_stats,
    }

    meta_path = output_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="RenjuNet XML 데이터셋을 SL 학습용으로 전처리합니다.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH, help="RenjuNet .rif XML 파일 경로")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="dataset/ 아래 출력 디렉터리")
    parser.add_argument("--min-moves", type=int, default=5, help="유지할 대국의 최소 착수 수")
    parser.add_argument("--rated-only", action="store_true", help="공식 레이팅 대회 기보만 포함")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="검증(val) 분할 비율")
    parser.add_argument("--test-ratio", type=float, default=0.05, help="테스트(test) 분할 비율")
    parser.add_argument("--seed", type=int, default=42, help="게임 단위 셔플 랜덤 시드")
    args = parser.parse_args()

    metadata = preprocess_renjunet(
        input_path=args.input,
        output_dir=args.output_dir,
        min_moves=args.min_moves,
        rated_only=args.rated_only,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
