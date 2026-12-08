# Gomoku AI (15×15 Renju) — AlphaGo & AlphaGo Zero

15×15 렌주(흑 금수: 3-3, 4-4, 장목) 규칙 환경에서 **MCTS**, **AlphaGo (2016)**, **AlphaGo Zero (2017)** 논문을 공부하고, PyTorch + C 확장 기반으로 전체 학습·탐색·대국 파이프라인을 구현한 프로젝트입니다.

---

## 1. 핵심 이론 요약

### 1.1 MCTS (Monte Carlo Tree Search)
거대한 게임 트리를 전부 탐색하는 대신, **통계적 샘플링**으로 유망한 가지를 비대칭적으로 확장하며 최적 수를 찾는 탐색 알고리즘입니다.

1. **Selection (선택)**: 루트에서 시작해 탐색(Exploration)과 활용(Exploitation)의 균형을 맞추는 지표(UCB1 / PUCT)가 가장 큰 자식 노드를 따라 리프까지 내려갑니다.
2. **Expansion (확장)**: 리프 노드에서 합법적인 다음 수(자식 노드)를 트리에 추가합니다.
3. **Simulation / Evaluation (평가)**: 리프 노드의 승률을 추정합니다. 전통적 MCTS는 게임 끝까지 무작위/경량 정책으로 롤아웃(Rollout)을 수행합니다.
4. **Backpropagation (역전파)**: 얻은 평가값을 탐색 경로의 모든 부모 노드로 거슬러 올라가며 방문 횟수 $N$과 가치 합 $W$(평균 가치 $Q = W/N$)를 갱신합니다.

### 1.2 AlphaGo (Silver et al., Nature 2016)
인간 기보 지도학습과 강화학습으로 학습한 **서로 다른 4개의 신경망**을 MCTS에 결합해 바둑의 방대한 탐색 공간을 돌파했습니다.

- **SL Policy Network ($p_\sigma$)**: 인간 고수 기보를 지도학습하여 다음 착수를 예측. 탐색 시 넓은 후보 분포를 제공해 MCTS의 사전확률(Prior)로 사용.
- **Fast Rollout Policy ($p_\pi$)**: 정확도는 낮지만 매우 빠른 경량 모델로, 리프 노드에서 게임 끝까지 시뮬레이션 수행.
- **RL Policy Network ($p_\rho$)**: $p_\sigma$에서 시작해 과거 버전 풀(Opponent Pool)과의 자가대국을 통해 Policy Gradient로 승률을 극대화.
- **Value Network ($v_\theta$)**: $p_\rho$ 자가대국으로 생성한 독립 국면(판당 1국면 샘플링으로 과적합 방지)의 최종 승패 $z \in \{-1, +1\}$을 회귀 학습.
- **MCTS 결합 (APV-MCTS)**: PUCT 공식에 $p_\sigma$를 사전확률로 사용하고, 리프 노드 가치는 가치망과 롤아웃 결과를 혼합해 평가합니다.
  $$V(s_L) = (1 - \lambda)\, v_\theta(s_L) + \lambda\, z_L$$

### 1.3 AlphaGo Zero (Silver et al., Nature 2017)
인간 기보와 수작업 도메인 특징을 모두 제거하고, **순수 자가대국(Tabula Rasa)**만으로 AlphaGo를 압도한 구조입니다.

- **단일 Dual-Head ResNet**: 정책망과 가치망을 하나의 잔차 네트워크 $f_\theta(s) = (\mathbf{p}, v)$로 통합해 표현력을 공유.
- **Rollout 제거**: 고속 롤아웃 없이 리프 노드에서 $f_\theta(s_L)$의 단일 추론만으로 사전확률 $\mathbf{p}$와 가치 $v$를 동시에 획득.
- **MCTS를 정책 개선 연산자로 활용**: 자가대국 매 수마다 MCTS 방문 분포 $\pi$를 구해 착수하고, 신경망이 $(\pi, z)$를 예측하도록 반복 학습합니다.
  $$l = (z - v)^2 - \pi^\top \log \mathbf{p} + c\|\theta\|^2$$
- **탐색 다양성 및 평가**: 루트 노드에 Dirichlet 노이즈를 주입하고, 주기적으로 Arena 대국을 통해 일정 승률(55%) 이상인 모델만 최신 Best로 승격합니다.

---

## 2. 실전 기력 한계: 카카오 오목 1~2급 수준

실제 온라인 대국(카카오 오목 기준) 테스트 결과, 초급~하수 구간은 전승에 가깝게 압도하지만 **카카오 오목 1~2급(중수) 레벨에 진입하면 10판 중 2~3판가량 패배하는 명확한 한계**가 확인되었습니다.

이는 오목이라는 종목 자체의 한계가 아니라(Gomocup 최상위권 엔진들은 인간 렌주 챔피언을 압도합니다), **바둑과 다른 오목의 게임 구조적 특성**과 **현재 Python + MCTS 기반 구현체의 병목**이 맞물린 결과입니다.

### 2.1 바둑과 다른 오목의 구조적 이유 (MCTS + RL의 취약점)
1. **가치 함수의 '절벽(Sharpness)'과 전술적 사각지대 (Tactical Blindness)**
   - 바둑은 한 수 실수가 승률의 완만한 하락(예: 55% → 42%)으로 이어져 자식 노드의 **평균 승률($Q$)**을 백업하는 MCTS가 매우 효과적입니다.
   - 반면 오목은 유리해 보이는 국면에서도 **단 한 수의 미세한 빈틈**으로 상대에게 10수 안팎의 연속 공격(VCF/VCT)이 열리면 승률이 `+1`에서 `-1`로 즉시 추락합니다.
   - 평균값 기반 MCTS는 여러 무난한 응수들(`+0.6`) 사이에 숨어 있는 **단 하나의 치명적 반박 수순(`-1`)**이 평균에 희석되어 함정을 밟는 블런더가 발생하기 쉽습니다.
2. **하수 vs 중수(1~2급)의 차이: 직관에서 조합 수싸움(VCT)으로**
   - 초급은 단순 열린 3이나 4-3 정도만 노리므로 신경망의 패턴 직관과 얕은 VCF만으로 완벽히 제압됩니다.
   - 1~2급 중수부터는 **"4를 쳐서 빈 자리를 유도한 뒤 열린 3을 연결하는 5~10수짜리 VCT"**나 **렌주 흑 금수(3-3, 4-4) 유도 함정**을 의도적으로 설계합니다. CNN 기반 직관만으로는 멀리 떨어진 돌들의 깊은 조합 수순을 100% 읽어내기 어렵습니다.
3. **인간 특유의 정석·변칙 포석 (OOD 문제)**
   - 온라인 중수들이 반복 사용하는 특정 주형(화월, 포월 등)이나 함정 수순이 Self-Play 경험 분포 밖(Out-of-Distribution)에 놓일 경우 초반부터 Policy/Value 예측이 흔들립니다.

### 2.2 본 프로젝트 구현·설정상의 병목
- **탐색 예산 (`num_simulations: 400`)**: Python 기반 MCTS에서 400 시뮬레이션은 15×15 오목 기준 3~5수 수준의 얕은 수읽기에 그쳐, 인간 중수의 집중 수읽기(6~10수)에 밀리는 판이 나옵니다.
- **방어 필터 비활성화 및 얕은 VCT 깊이**: 기본 대국 설정([src/alphago_zero/mcts/config.yaml](src/alphago_zero/mcts/config.yaml))에서 `vct_root_depth: 4`, `defense_filter: false` 상태라 상대에게 깊은 VCT 필승을 허용하는 수를 사전에 완전히 거르지 못합니다.
- **Value Head 표현력 병목**: `DualHeadResNet`([src/alphago_zero/model.py](src/alphago_zero/model.py))이 Global Mean/Max Pooling으로 보드 전체의 공간 정보를 압축하는 구조라, 보드 곳곳의 3·4 위협 개수·위치·금수가 복합적으로 얽힌 국면의 정밀 형세 판단에 천장이 존재합니다.

### 2.3 최강 오목 엔진과의 패러다임 차이 및 프로젝트 마무리 이유
- 세계 최강 오목 엔진들(Rapfi, Yixin 등)은 MCTS+ResNet 대신 **C++/Rust 기반 Alpha-Beta(PVS) + 치환표(Zobrist) + 초고속 증분 신경망(NNUE, 초당 수십만~수백만 노드) + DF-PN 기반 20~40수 VCF/VCT 솔버** 구조를 사용합니다. (MCTS 기반으로 인간 챔피언을 압도하는 Katagomo 역시 대규모 분산 Self-Play와 C++/CUDA 초고속 탐색이 필수입니다.)
- 본 프로젝트의 목표는 보드게임 전용 C++/SIMD 엔진 최적화가 아니라 **강화학습 핵심 알고리즘을 공부한 후 실전 구현하며 이해하는 것**이므로, AlphaGo와 AlphaGo Zero 전체 파이프라인을 완성하고 온라인 1~2급 수준까지 끌어올린 시점에서 프로젝트를 마무리.

---

## 3. 구현 내용

### 3.1 공통 기반 (`src/env/`, `src/common/`, `src/web/`)
- **15×15 렌주 게임 환경** ([src/env/renju.py](src/env/renju.py), [src/env/_renju_fast.c](src/env/_renju_fast.c))
  - 흑 금수(장목, 4-4, 재귀 검증을 포함한 3-3) 및 흑 정확히 5목 우선 승리, 백 5목 이상 승리 규칙 구현.
  - C 공유 라이브러리(`_renju_fast.so`)를 자동 컴파일·로드하여 합법수 마스크 계산 및 VCF/VCT 전술 탐색을 가속.
- **기보 데이터셋 파이프라인** ([src/alphago/data/](src/alphago/data/))
  - **RenjuNet** (110,689국) + **Gomocup 2017~2026** (15,549국)을 통합·검증·중복 제거하여 코퍼스 구축 (Train 111,587국 / 약 433만 국면, Val 5,528국, Test RenjuNet 5,532국, Test Gomocup 2,978국).
  - 8방향 Dihedral(D4) 대칭 증강 ([src/common/symmetry.py](src/common/symmetry.py)) 적용.
- **대국 인터페이스 및 도구**
  - CLI 대국/관전 ([src/play.py](src/play.py)), 웹 UI 서버 및 외부 터널링 ([src/web/server.py](src/web/server.py)), 모델 간 자동 평가 ([src/alphago/eval/match.py](src/alphago/eval/match.py)), ONNX 변환 ([src/export_onnx.py](src/export_onnx.py)).

---

### 3.2 AlphaGo (2016) 구현 (`src/alphago/`)

논문의 4단계 학습 파이프라인과 APV-MCTS를 15×15 렌주에 맞게 구현했습니다. (RenjuNet 단독 v1 → RenjuNet+Gomocup 통합 코퍼스 & D4 증강 v2로 고도화)

- **상태 인코더 (`StateEncoder`)** ([src/alphago/features.py](src/alphago/features.py))
  - `float32[9, 15, 15]` (현재 차례 돌, 상대 돌, 빈칸, 흑 차례 여부, 상수 1 평면, 최근 4수 one-hot) + 선택적 흑 금수 채널.
- **1단계 — SL Policy Network** ([src/alphago/train/sl_policy/](src/alphago/train/sl_policy/))
  - 8-Block 128ch ResNet (`PolicyNetwork`), 코퍼스 + 랜덤 D4 증강으로 다음 수 분류 지도학습.
- **2단계 — Fast Rollout Policy** ([src/alphago/train/roll_policy/](src/alphago/train/roll_policy/))
  - 3-Layer 32ch 순수 합성곱 네트워크(`RolloutPolicyNetwork`, 약 21K 파라미터). 배치 1 기준 GPU 커널 오버헤드를 피하기 위해 CPU 추론에 최적화.
- **3단계 — RL Policy Network** ([src/alphago/train/rl_policy/](src/alphago/train/rl_policy/))
  - SL 체크포인트에서 초기화 후 과거 체크포인트 풀(최대 20개)을 상대로 자가대국 Policy Gradient 수행.
  - 색상별 baseline, SL 정책과의 KL 페널티(`kl_coef: 0.01`), 엔트로피 정규화, BatchNorm eval 고정으로 학습 안정화.
- **4단계 — Value Network** ([src/alphago/train/value_network/](src/alphago/train/value_network/))
  - RL Policy의 ResNet 백본 가중치를 전이한 뒤, SL 오프닝(최대 14수) + RL 자가대국 **10만 판**(`selfplay_v2_100k`)을 생성하여 판당 1국면씩 샘플링(과적합 방지) + D4 증강으로 승률 `[-1, 1]` 회귀 학습.
- **AlphaGo MCTS** ([src/alphago/mcts/](src/alphago/mcts/))
  - 논문에 따라 PUCT 사전확률로 분포가 넓은 SL Policy($p_\sigma$)를 사용하고, 리프 노드에서 Value Network 예측값과 Rollout 결과를 $\lambda = 0.5$로 혼합 평가.

---

### 3.3 AlphaGo Zero (2017) 구현 (`src/alphago_zero/`)

단일 Dual-Head ResNet과 Rollout 없는 MCTS 기반의 자가대국 강화학습 루프를 구현했습니다.

- **상태 인코더 (`ZeroStateEncoder`)** ([src/alphago_zero/features.py](src/alphago_zero/features.py))
  - `compact` 모드(내 돌, 상대 돌, 직전 수 one-hot, 흑 차례 여부 = 4ch)와 논문 원형 `board_history` 모드($2T+1$ ch) 지원.
  - `include_forbidden: true` 설정으로 현재 보드의 흑 금수 위치 채널을 흑·백 차례 모두에 제공(규칙에서 직접 계산되는 정보).
- **단일 Dual-Head ResNet (`DualHeadResNet`)** ([src/alphago_zero/model.py](src/alphago_zero/model.py))
  - 10-Block 128ch 공유 백본 + Policy Head(`3×3 Conv → 1×1 Conv → Flatten`) + Value Head(`1×1 Conv → Global Mean/Max Pooling → FC(256) → Tanh`).
- **배치 병렬 자가대국 & 학습 파이프라인** ([src/alphago_zero/train/](src/alphago_zero/train/))
  - **Batched Multi-Game MCTS** ([parallel_self_play.py](src/alphago_zero/train/parallel_self_play.py)): 멀티 워커(3 workers × 32 games)가 동시에 다수의 게임을 진행하며 GPU 배치 추론 효율을 극대화하고, C 확장([_puct_fast.c](src/alphago_zero/mcts/_puct_fast.c))으로 PUCT 노드 선택 가속.
  - **탐색 및 데이터 다양성**: 루트 Dirichlet 노이즈($\alpha=0.05, \epsilon=0.25$), 초반 온도 $\tau=1$ 샘플링, 50% 확률로 표준 렌주 26주형 오프닝 시작, 10만 국면 Replay Buffer + 랜덤 D4 대칭 증강.
  - **최적화 및 게이트키핑**: SGD(momentum 0.9, L2 `1e-4`, step LR decay), 매 20회차마다 200판 Arena 대국으로 승률 55% 이상 시 Best 모델 승격.
  - **SL-Init 변형 실험** ([sl_init.py](src/alphago_zero/train/sl_init.py), [config_slinit.yaml](src/alphago_zero/train/config_slinit.yaml)): 기보 지도학습으로 `DualHeadResNet`을 선행 초기화한 뒤 Self-Play 강화학습을 이어가는 파이프라인도 함께 구현.
- **AlphaGo Zero MCTS + 전술 규칙** ([src/alphago_zero/mcts/](src/alphago_zero/mcts/))
  - Rollout 없이 단일 forward `(P, v)`만으로 트리 확장 및 평가.
  - C 기반 전술 오버라이드(`tactical_override`): 즉승(5목), 상대 4 필수 방어, 패배 확정, 리프/루트 VCF(연속 4) 및 루트 VCT(4·열린 3) 필승 탐색 지원. (자가대국 시 25% 비율로 VCF/VCT를 꺼서 불리한 국면에서 버티는 수의 가치도 학습)
  - 대국 전용 `defense_filter` 옵션: AI가 선택한 수가 상대에게 VCF/VCT 필승을 허용할 경우 안전한 차선 수로 교체하는 방어 검증 로직 구현.

---

## 4. 프로젝트 구조

```text
gomoku-ai/
├── src/
│   ├── env/                    # 15x15 렌주 환경 + C 확장(_renju_fast.c)
│   ├── common/                 # 좌표, D4 대칭 증강, LR 스케줄, TensorBoard 유틸
│   ├── alphago/                # AlphaGo (2016)
│   │   ├── data/               # RenjuNet + Gomocup 코퍼스 빌드
│   │   ├── train/              # sl_policy, roll_policy, rl_policy, value_network
│   │   ├── mcts/               # APV-MCTS 탐색기 및 설정
│   │   └── eval/               # 모델 간 매치 평가
│   ├── alphago_zero/           # AlphaGo Zero (2017)
│   │   ├── model.py            # DualHeadResNet
│   │   ├── mcts/               # Rollout-free MCTS + C 확장(_puct_fast.c) + 전술 규칙
│   │   └── train/              # 병렬 Self-Play, Replay Buffer, Arena, SL-Init
│   ├── web/                    # 웹 대국 서버 및 UI
│   ├── play.py                 # CLI 대국 / 관전
│   └── export_onnx.py          # ONNX 모델 내보내기
└── tests/                      # 렌주 규칙, MCTS, 학습 파이프라인 단위 테스트
```

---

## 5. 실행 방법

`uv` 환경(Python 3.15+, PyTorch) 기준으로 실행합니다.

### CLI 대국
```bash
# 사람(흑) vs AlphaGo Zero MCTS(백)
uv run python -m src.play --engine alphago-zero --sims 400

# 사람(흑) vs AlphaGo MCTS(백)
uv run python -m src.play --engine alphago

# AlphaGo vs AlphaGo Zero 관전
uv run python -m src.play --mode ai-vs-ai --engine alphago --opponent alphago-zero
```

### 웹 대국 서버
```bash
# 로컬 실행
uv run python -m src.web.server --no-public --port 8080

# AlphaGo & AlphaGo Zero 모두 제공
uv run python -m src.web.server --no-public --models all
```

### 학습 실행 예시
```bash
# AlphaGo (v2 파이프라인 순차 실행)
uv run python -m src.alphago.train.sl_policy.train --config src/alphago/train/sl_policy/config_v2.yaml
uv run python -m src.alphago.train.roll_policy.train --config src/alphago/train/roll_policy/config_v2.yaml
uv run python -m src.alphago.train.rl_policy.train --config src/alphago/train/rl_policy/config_v2.yaml
uv run python -m src.alphago.train.value_network.train --config src/alphago/train/value_network/config_v2_sp100k.yaml

# AlphaGo Zero (순수 자가대국)
uv run python -m src.alphago_zero.train.train --config src/alphago_zero/train/config.yaml

# AlphaGo Zero (SL 초기화 후 자가대국)
uv run python -m src.alphago_zero.train.sl_init
uv run python -m src.alphago_zero.train.train --config src/alphago_zero/train/config_slinit.yaml --init-from checkpoints/alphago_zero_sl/best.pt
```
