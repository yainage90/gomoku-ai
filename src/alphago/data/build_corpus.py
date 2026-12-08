"""RenjuNet + Gomocup Renju 기보를 렌주 규칙으로 재검증·중복 제거해 SL 초기화용 코퍼스를 만듭니다.

분할:
    - val / test: 기존 `dataset/processed/{val,test}.npz`와 같은 RenjuNet 대국 (AlphaGo-1 SL과 직접 비교)
    - test_gomocup: Gomocup 홀드아웃 연도 (기본 2026)
    - train: 나머지 전부. 평가 분할과 (대칭 포함) 같은 수순인 판은 제외

사용 예:
    uv run python -m src.alphago.data.build_corpus
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.alphago.data.corpus import CleanGame, RawGame, dedup_games, save_corpus, validate_renju_game
from src.alphago.data.preprocess import DEFAULT_INPUT_PATH, parse_renjunet_xml
from src.alphago.data.sources.gomocup import DEFAULT_ZIP_DIR, load_all_years

DEFAULT_OUTPUT_DIR = Path("dataset/corpus")
DEFAULT_PROCESSED_DIR = Path("dataset/processed")


def _load_renjunet(xml_path: Path) -> tuple[list[RawGame], dict]:
    records, stats = parse_renjunet_xml(xml_path, min_moves=5)
    raws = [
        RawGame(source="renjunet", moves=r.moves, result=r.result, year=r.year, game_id=r.game_id)
        for r in records
    ]
    return raws, stats


def _validate_all(raws: list[RawGame]) -> tuple[list[CleanGame], Counter]:
    out: list[CleanGame] = []
    status = Counter()
    for raw in raws:
        clean, st = validate_renju_game(raw)
        status[st] += 1
        if clean is not None:
            out.append(clean)
    return out, status


def build_corpus(
    renjunet_path: Path = DEFAULT_INPUT_PATH,
    gomocup_zip_dir: Path = DEFAULT_ZIP_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    gomocup_holdout_year: int = 2026,
    seed: int = 42,
) -> dict:
    meta: dict = {"sources": {}}

    rn_raw, rn_parse_stats = _load_renjunet(renjunet_path)
    rn_clean, rn_status = _validate_all(rn_raw)
    meta["sources"]["renjunet"] = {"parse": rn_parse_stats, "validate": dict(rn_status)}

    gc_raw, gc_years = load_all_years(gomocup_zip_dir)
    gc_clean, gc_status = _validate_all(gc_raw)
    meta["sources"]["gomocup"] = {
        "years": {str(k): v for k, v in gc_years.items()},
        "validate": dict(gc_status),
    }

    # 기존 RenjuNet val/test 대국 ID를 그대로 사용
    split_ids: dict[str, set[int]] = {}
    for split in ("val", "test"):
        with np.load(processed_dir / f"{split}.npz") as d:
            split_ids[split] = set(int(x) for x in d["game_ids"])

    eval_splits: dict[str, list[CleanGame]] = {
        "test": [g for g in rn_clean if g.game_id in split_ids["test"]],
        "val": [g for g in rn_clean if g.game_id in split_ids["val"]],
        "test_gomocup": [g for g in gc_clean if g.year == gomocup_holdout_year],
    }
    eval_rn_ids = split_ids["val"] | split_ids["test"]
    train_candidates = [g for g in rn_clean if g.game_id not in eval_rn_ids] + [
        g for g in gc_clean if g.year != gomocup_holdout_year
    ]

    # 평가 분할부터 키를 등록 → train에서 평가와 같은 수순 제거
    seen: set[bytes] = set()
    dedup_stats: dict[str, int] = {}
    final: dict[str, list[CleanGame]] = {}
    for name, games in eval_splits.items():
        final[name], dedup_stats[name] = dedup_games(games, seen)
    final["train"], dedup_stats["train"] = dedup_games(train_candidates, seen)
    meta["dedup_removed"] = dedup_stats

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(final["train"]))
    final["train"] = [final["train"][i] for i in order]

    output_dir.mkdir(parents=True, exist_ok=True)
    meta["splits"] = {}
    for name, games in final.items():
        stats = save_corpus(output_dir / f"{name}.npz", games)
        stats["by_source"] = dict(Counter(g.source for g in games))
        meta["splits"][name] = stats
    meta["config"] = {
        "renjunet_path": str(renjunet_path),
        "gomocup_zip_dir": str(gomocup_zip_dir),
        "gomocup_holdout_year": gomocup_holdout_year,
        "seed": seed,
    }
    (output_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="RenjuNet + Gomocup Renju SL 코퍼스 생성")
    parser.add_argument("--renjunet", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--gomocup-zip-dir", type=Path, default=DEFAULT_ZIP_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--gomocup-holdout-year", type=int, default=2026)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    meta = build_corpus(
        args.renjunet,
        args.gomocup_zip_dir,
        args.processed_dir,
        args.output_dir,
        gomocup_holdout_year=args.gomocup_holdout_year,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
