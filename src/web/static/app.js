/**
 * 오목 AI 웹게임 프론트엔드 컨트롤러.
 * 도전자가 흑(선공) 또는 백(후공)을 선택한 뒤 게임을 시작합니다.
 */
(() => {
  const DEFAULT_DIFFICULTY = "normal";
  const MODEL_LABELS = {
    alphago: "AlphaGo 1",
    alphago_zero: "AlphaGo Zero",
  };
  const FORBIDDEN_REASON_MESSAGES = {
    double_three: "흑은 3x3 금지입니다.",
    double_four: "흑은 4x4 금지입니다.",
    overline: "흑은 6목 이상 금지입니다.",
  };

  const els = {
    canvas: document.getElementById("gomoku-canvas"),
    toast: document.getElementById("toast"),
    startOverlay: document.getElementById("start-overlay"),
    btnStartGame: document.getElementById("btn-start-game"),
    modelOptions: document.querySelectorAll(".model-option"),
    colorOptions: document.querySelectorAll(".color-option"),

    btnRules: document.getElementById("btn-rules"),

    cardAi: document.getElementById("card-ai"),
    cardHuman: document.getElementById("card-human"),
    aiName: document.getElementById("ai-name"),
    aiAvatar: document.getElementById("ai-avatar"),
    humanAvatar: document.getElementById("human-avatar"),
    aiRoleBadge: document.getElementById("ai-role-badge"),
    humanRoleBadge: document.getElementById("human-role-badge"),
    aiStatus: document.getElementById("ai-status"),
    humanStatus: document.getElementById("human-status"),
    gameTimer: document.getElementById("game-timer"),

    evalBarBlack: document.getElementById("eval-bar-black"),
    evalBlackPct: document.getElementById("eval-black-pct"),
    evalWhitePct: document.getElementById("eval-white-pct"),
    evalMeta: document.getElementById("eval-meta"),

    btnNewGame: document.getElementById("btn-new-game"),
    btnResign: document.getElementById("btn-resign"),

    resultModal: document.getElementById("result-modal"),
    resultStage: document.getElementById("result-stage"),
    resultTaunt: document.getElementById("result-taunt"),
    resultTitle: document.getElementById("result-title"),
    btnResultReview: document.getElementById("btn-result-review"),
    btnResultRematch: document.getElementById("btn-result-rematch"),

    rulesModal: document.getElementById("rules-modal"),
    btnRulesClose: document.getElementById("btn-rules-close"),
    btnRulesOk: document.getElementById("btn-rules-ok"),
  };

  const sound = new window.SoundEngine();
  sound.enabled = false;

  const renderer = new window.GomokuBoardRenderer(els.canvas, {
    onCellClick: (row, col) => handleBoardClick(row, col),
  });

  let state = null;
  let selectedModel = "alphago_zero";
  let selectedColor = "black";
  let gameStarted = false;
  let busy = false;
  let toastTimer = null;
  let elapsedSec = 0;
  let timerHandle = null;

  function formatTime(sec) {
    const m = String(Math.floor(sec / 60)).padStart(2, "0");
    const s = String(sec % 60).padStart(2, "0");
    return `${m}:${s}`;
  }

  function showToast(msg, isWarn = false) {
    els.toast.textContent = msg;
    els.toast.classList.toggle("warn", isWarn);
    els.toast.classList.add("visible");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      els.toast.classList.remove("visible");
    }, 2200);
  }

  function startTimer() {
    stopTimer();
    timerHandle = setInterval(() => {
      if (gameStarted && state && !state.done) {
        elapsedSec += 1;
        els.gameTimer.textContent = formatTime(elapsedSec);
      }
    }, 1000);
  }

  function stopTimer() {
    if (timerHandle) {
      clearInterval(timerHandle);
      timerHandle = null;
    }
  }

  function applyModelLabel(modelKey, fallbackLabel = null) {
    if (!els.aiName) return;
    els.aiName.textContent = fallbackLabel || MODEL_LABELS[modelKey] || "AlphaGo AI";
  }

  function applyColorBadges(humanColor) {
    const humanIsBlack = humanColor === "black";
    renderer.humanColor = humanColor;

    els.humanAvatar.className = `stone-avatar ${humanIsBlack ? "black-avatar" : "white-avatar"}`;
    els.aiAvatar.className = `stone-avatar ${humanIsBlack ? "white-avatar" : "black-avatar"}`;

    els.humanRoleBadge.className = `role-badge ${humanIsBlack ? "black-badge" : "white-badge"}`;
    els.humanRoleBadge.textContent = humanIsBlack ? "흑 · 선공" : "백 · 후공";

    els.aiRoleBadge.className = `role-badge ${humanIsBlack ? "white-badge" : "black-badge"}`;
    els.aiRoleBadge.textContent = humanIsBlack ? "백 · 후공" : "흑 · 선공";
  }

  function showStartOverlay() {
    gameStarted = false;
    stopTimer();
    renderer.interactive = false;
    renderer.hintCell = null;
    renderer.updateState({
      board: Array.from({ length: 15 }, () => Array(15).fill(0)),
      moves: [],
      last_move: null,
      forbidden: [],
      winning_line: [],
    });

    elapsedSec = 0;
    els.gameTimer.textContent = "00:00";
    els.evalBarBlack.style.width = "50%";
    els.evalBlackPct.textContent = "흑 50%";
    els.evalWhitePct.textContent = "백 50%";
    els.evalMeta.textContent = "0수";

    els.cardAi.classList.remove("active-turn");
    els.cardHuman.classList.remove("active-turn");
    els.aiStatus.classList.remove("thinking");
    els.aiStatus.textContent = "대기 중";
    els.humanStatus.classList.remove("accent");
    els.humanStatus.textContent = "돌을 선택하고 시작하세요";

    els.resultModal.classList.add("hidden");
    els.startOverlay.classList.remove("hidden");
    els.btnStartGame.disabled = false;
    els.btnStartGame.textContent = "게임 시작";
    applyModelLabel(selectedModel);
    applyColorBadges(selectedColor);
    syncButtons();
  }

  async function apiRequest(url, method = "GET", body = null) {
    const opts = {
      method,
      headers: { "Content-Type": "application/json" },
    };
    if (body !== null) {
      opts.body = JSON.stringify(body);
    }
    const res = await fetch(url, opts);
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "요청 처리에 실패했습니다.");
    }
    return data;
  }

  function setBusy(flag, aiThinkingText = "수읽기 중...") {
    busy = flag;
    renderer.interactive = !flag && gameStarted && state && !state.done;
    els.canvas.classList.toggle("busy", flag);

    if (flag) {
      els.cardHuman.classList.remove("active-turn");
      els.cardAi.classList.add("active-turn");
      els.humanStatus.textContent = "응수 대기 중";
      els.humanStatus.classList.remove("accent");
      els.aiStatus.textContent = aiThinkingText;
      els.aiStatus.classList.add("thinking");
    } else {
      els.aiStatus.classList.remove("thinking");
    }
    syncButtons();
  }

  function syncButtons() {
    const hasMoves = state && state.move_count > 0;
    const isDone = !gameStarted || !state || state.done;
    els.btnResign.disabled = busy || isDone || !hasMoves;
    els.btnNewGame.disabled = busy;
  }

  function syncUI(newState) {
    state = newState;
    applyModelLabel(state.model || selectedModel, state.model_label);
    applyColorBadges(state.human_color);
    renderer.updateState(state);
    renderer.interactive = !busy && gameStarted && !state.done;

    // 형세 판단 바 업데이트
    const blackPct = Math.round((state.black_win_rate ?? 0.5) * 100);
    const whitePct = 100 - blackPct;
    els.evalBarBlack.style.width = `${blackPct}%`;
    els.evalBlackPct.textContent = `흑 ${blackPct}%`;
    els.evalWhitePct.textContent = `백 ${whitePct}%`;

    if (state.last_ai_meta && state.last_ai_meta.simulations > 0) {
      els.evalMeta.textContent = `탐색 ${state.last_ai_meta.simulations}회 · ${state.last_ai_meta.elapsed_sec.toFixed(1)}초`;
    } else {
      els.evalMeta.textContent = `${state.move_count}수`;
    }

    // 턴 상태 카드 업데이트
    if (state.done) {
      els.cardAi.classList.remove("active-turn");
      els.cardHuman.classList.remove("active-turn");
      els.aiStatus.classList.remove("thinking");
      els.humanStatus.classList.remove("accent");
      if (state.winner === state.human_color) {
        els.humanStatus.textContent = "승리!";
        els.humanStatus.classList.add("accent");
        els.aiStatus.textContent = "패배";
      } else if (state.winner === state.ai_color) {
        els.humanStatus.textContent = state.win_reason === "resign" ? "기권" : "패배";
        els.aiStatus.textContent = "승리";
      } else {
        els.humanStatus.textContent = "무승부";
        els.aiStatus.textContent = "무승부";
      }
    } else {
      els.cardHuman.classList.add("active-turn");
      els.cardAi.classList.remove("active-turn");
      els.aiStatus.classList.remove("thinking");
      els.aiStatus.textContent = "대기 중";
      els.humanStatus.textContent = state.move_count === 0 ? "첫 수를 두어 시작하세요" : "내 차례입니다";
      els.humanStatus.classList.add("accent");
    }

    syncButtons();
  }

  function showResultModal() {
    if (!state || !state.done) return;
    const isWin = state.winner === state.human_color;
    const isDraw = state.winner === "draw";

    els.resultStage.className =
      "result-stage " + (isWin ? "is-win" : isDraw ? "is-draw" : "is-lose");

    if (isWin) {
      els.resultTaunt.classList.add("hidden");
      els.resultTitle.textContent = "YOU WIN!";
    } else if (isDraw) {
      els.resultTaunt.classList.add("hidden");
      els.resultTitle.textContent = "DRAW";
    } else {
      els.resultTaunt.classList.remove("hidden");
      els.resultTitle.textContent = "YOU LOSE~";
    }

    els.resultModal.classList.remove("hidden");
  }

  async function startGame() {
    if (busy) return;
    els.btnStartGame.disabled = true;
    els.btnStartGame.textContent =
      selectedColor === "white" ? "AI 첫 수 착수 중..." : "대국 준비 중...";

    try {
      let data;
      if (state && state.session_id) {
        data = await apiRequest(`/api/game/${state.session_id}/reset`, "POST", {
          difficulty: DEFAULT_DIFFICULTY,
          human_color: selectedColor,
          model: selectedModel,
        });
      } else {
        data = await apiRequest("/api/game", "POST", {
          difficulty: DEFAULT_DIFFICULTY,
          human_color: selectedColor,
          model: selectedModel,
        });
      }
      gameStarted = true;
      elapsedSec = 0;
      els.gameTimer.textContent = "00:00";
      els.startOverlay.classList.add("hidden");
      syncUI(data);
      if (data.last_move) {
        renderer.triggerStoneAnim(data.last_move.row, data.last_move.col, data.last_move.color);
      }
      startTimer();
    } catch (err) {
      els.btnStartGame.disabled = false;
      els.btnStartGame.textContent = "게임 시작";
      showToast(err.message, true);
    }
  }

  function handleBoardClick(row, col) {
    if (busy || !gameStarted || !state || state.done) return;
    if (state.board[row][col] !== 0) return;

    // 흑일 때만 렌주 규칙 위반 체크
    if (state.human_color === "black" && renderer.forbiddenSet.has(`${row},${col}`)) {
      const reason = renderer.forbiddenReasons.get(`${row},${col}`);
      const msg = FORBIDDEN_REASON_MESSAGES[reason] || "흑은 해당 자리에 둘 수 없습니다.";
      showToast(msg, true);
      return;
    }

    submitMove(row, col);
  }

  async function submitMove(row, col) {
    if (busy || !gameStarted || !state || state.done) return;
    renderer.hintCell = null;

    const humanVal = state.human_color === "black" ? 1 : -1;
    // 낙관적 렌더링: 도전자 돌 즉시 표시
    renderer.board[row][col] = humanVal;
    renderer.lastMove = { row, col, color: state.human_color };
    renderer.forbiddenSet.clear();
    renderer.forbiddenReasons.clear();
    renderer.triggerStoneAnim(row, col, state.human_color);

    setBusy(true, "수읽기 중...");

    try {
      const updated = await apiRequest(`/api/game/${state.session_id}/move`, "POST", {
        row,
        col,
      });

      setBusy(false);
      syncUI(updated);

      if (updated.ai_move) {
        renderer.triggerStoneAnim(updated.ai_move.row, updated.ai_move.col, updated.ai_move.color);
      }

      if (updated.done) {
        stopTimer();
        setTimeout(() => showResultModal(), 620);
      }
    } catch (err) {
      setBusy(false);
      if (state) renderer.updateState(state);
      showToast(err.message, true);
    }
  }

  // AI 모델 선택
  els.modelOptions.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (els.btnStartGame.disabled) return;
      selectedModel = btn.dataset.model;
      els.modelOptions.forEach((el) => {
        const active = el.dataset.model === selectedModel;
        el.classList.toggle("active", active);
        el.setAttribute("aria-checked", String(active));
      });
      applyModelLabel(selectedModel);
    });
  });

  // 돌 색상 선택
  els.colorOptions.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (els.btnStartGame.disabled) return;
      selectedColor = btn.dataset.color;
      els.colorOptions.forEach((el) => {
        const active = el.dataset.color === selectedColor;
        el.classList.toggle("active", active);
        el.setAttribute("aria-checked", String(active));
      });
      applyColorBadges(selectedColor);
    });
  });

  els.btnStartGame.addEventListener("click", () => startGame());

  els.btnNewGame.addEventListener("click", () => {
    if (busy) return;
    showStartOverlay();
  });

  els.btnResign.addEventListener("click", async () => {
    if (busy || !gameStarted || !state || state.done) return;
    try {
      const updated = await apiRequest(`/api/game/${state.session_id}/resign`, "POST");
      syncUI(updated);
      stopTimer();
      showResultModal();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // 모달 제어
  els.btnRules.addEventListener("click", () => els.rulesModal.classList.remove("hidden"));
  els.btnRulesClose.addEventListener("click", () => els.rulesModal.classList.add("hidden"));
  els.btnRulesOk.addEventListener("click", () => els.rulesModal.classList.add("hidden"));
  els.rulesModal.addEventListener("click", (e) => {
    if (e.target === els.rulesModal) els.rulesModal.classList.add("hidden");
  });

  els.resultModal.addEventListener("click", (e) => {
    if (e.target === els.resultModal) els.resultModal.classList.add("hidden");
  });
  els.btnResultReview.addEventListener("click", () => els.resultModal.classList.add("hidden"));
  els.btnResultRematch.addEventListener("click", () => showStartOverlay());

  // 서버가 제공하는 모델만 선택지로 노출 (1개뿐이면 모델 선택 영역 자체를 숨김)
  async function applyAvailableModels() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) return;
      const health = await res.json();
      const available = Array.isArray(health.models) ? health.models : null;
      if (!available || available.length === 0) return;
      els.modelOptions.forEach((btn) => {
        btn.hidden = !available.includes(btn.dataset.model);
      });
      if (!available.includes(selectedModel)) {
        selectedModel = health.model && available.includes(health.model) ? health.model : available[0];
        els.modelOptions.forEach((el) => {
          const active = el.dataset.model === selectedModel;
          el.classList.toggle("active", active);
          el.setAttribute("aria-checked", String(active));
        });
        applyModelLabel(selectedModel);
      }
      if (available.length === 1) {
        const picker = document.querySelector(".model-picker");
        if (picker) {
          picker.hidden = true;
          const heading = picker.previousElementSibling;
          if (heading && heading.classList.contains("start-heading")) heading.hidden = true;
        }
        const brandSub = document.querySelector(".brand-sub");
        if (brandSub) brandSub.textContent = `15×15 렌주 · ${MODEL_LABELS[available[0]] || available[0]}`;
      }
    } catch (_err) {
      // 헬스 체크 실패 시 기본 UI 유지
    }
  }

  // 초기 화면: 바둑판 중앙 돌 선택 + 게임 시작 오버레이 표시
  applyAvailableModels();
  showStartOverlay();
})();
