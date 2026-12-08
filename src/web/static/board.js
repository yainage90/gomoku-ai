/**
 * HTML5 Canvas 2D 기반 15x15 카야 나무 오목판 렌더러.
 * - 오프스크린 캔버스에 나무결 텍스처를 캐싱하여 60fps 고성능 렌더링
 * - 3D 입체 흑돌/백돌, 부드러운 착수 애니메이션 및 파동 효과
 * - 직전 착수 강조, 렌주 금수(✕), AI 힌트, 착수 확인 타겟, 승리 5목 하이라이트
 */
class GomokuBoardRenderer {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.boardSize = 15;
    this.onCellClick = callbacks.onCellClick || (() => {});
    this.onCellHover = callbacks.onCellHover || (() => {});

    // 렌더 상태
    this.board = Array.from({ length: 15 }, () => Array(15).fill(0));
    this.moves = [];
    this.lastMove = null;
    this.forbiddenSet = new Set();
    this.forbiddenReasons = new Map();
    this.winningLine = [];
    this.hoverCell = null;
    this.hintCell = null;
    this.humanColor = "black";
    this.interactive = false;

    // 표시 옵션
    this.showCoords = false;
    this.showNumbers = false;
    this.showForbidden = true;

    // 애니메이션 상태
    this.dropAnims = new Map(); // "r,c" -> { startTime, duration }
    this.ripples = [];          // { r, c, startTime, duration, color }
    this.winAnimStart = 0;

    // 지오메트리 & 오프스크린 나무결 캐시
    this.size = 600;
    this.dpr = window.devicePixelRatio || 1;
    this.padding = 36;
    this.cellSize = 36;
    this.woodCanvas = null;

    this._bindEvents();
    this.resize();
    this._startLoop();
  }

  _bindEvents() {
    window.addEventListener("resize", () => this.resize());

    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.interactive) {
        this.hoverCell = null;
        return;
      }
      const cell = this._pointToCell(e.clientX, e.clientY);
      this.hoverCell = cell;
      this.onCellHover(cell);
    });

    this.canvas.addEventListener("pointerleave", () => {
      this.hoverCell = null;
      this.onCellHover(null);
    });

    this.canvas.addEventListener("click", (e) => {
      if (!this.interactive) return;
      const cell = this._pointToCell(e.clientX, e.clientY);
      if (cell) {
        this.onCellClick(cell.row, cell.col);
      }
    });
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0) return;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    this.size = rect.width;
    this.canvas.width = Math.round(rect.width * this.dpr);
    this.canvas.height = Math.round(rect.height * this.dpr);

    this.padding = Math.max(20, this.size * 0.048);
    this.cellSize = (this.size - this.padding * 2) / (this.boardSize - 1);
    this._buildWoodTexture();
  }

  /** 오프스크린 캔버스에 따뜻한 카야 나무결 텍스처 생성 */
  _buildWoodTexture() {
    const off = document.createElement("canvas");
    off.width = this.canvas.width;
    off.height = this.canvas.height;
    const g = off.getContext("2d");
    g.scale(this.dpr, this.dpr);

    const s = this.size;

    // 베이스 카야 목재 그라데이션
    const base = g.createLinearGradient(0, 0, s, s);
    base.addColorStop(0, "#e7c384");
    base.addColorStop(0.45, "#deb36c");
    base.addColorStop(1, "#cfa056");
    g.fillStyle = base;
    g.fillRect(0, 0, s, s);

    // 부드러운 나뭇결 섬유선 (결정적 의사 난수 사용)
    let seed = 4219;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };

    for (let i = 0; i < 150; i++) {
      const yBase = rand() * s;
      const amp = 1.5 + rand() * 5;
      const freq = 0.004 + rand() * 0.009;
      const phase = rand() * Math.PI * 2;
      const dark = rand() > 0.4;
      g.strokeStyle = dark
        ? `rgba(122, 74, 24, ${0.025 + rand() * 0.045})`
        : `rgba(255, 240, 206, ${0.03 + rand() * 0.045})`;
      g.lineWidth = 0.8 + rand() * 2.2;
      g.beginPath();
      for (let x = 0; x <= s; x += 14) {
        const y = yBase + Math.sin(x * freq + phase) * amp;
        if (x === 0) g.moveTo(x, y);
        else g.lineTo(x, y);
      }
      g.stroke();
    }

    // 가장자리 미세한 비네팅으로 중앙 집중감 부여
    const vignette = g.createRadialGradient(s / 2, s / 2, s * 0.25, s / 2, s / 2, s * 0.74);
    vignette.addColorStop(0, "rgba(255, 244, 218, 0.07)");
    vignette.addColorStop(1, "rgba(92, 54, 16, 0.16)");
    g.fillStyle = vignette;
    g.fillRect(0, 0, s, s);

    this.woodCanvas = off;
  }

  /** 보드 (row, col) -> 캔버스 픽셀 (x, y). row=0이 하단(1), row=14가 상단(15). */
  _cellToPoint(row, col) {
    const visualRow = this.boardSize - 1 - row;
    return {
      x: this.padding + col * this.cellSize,
      y: this.padding + visualRow * this.cellSize,
    };
  }

  _pointToCell(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const col = Math.round((x - this.padding) / this.cellSize);
    const visualRow = Math.round((y - this.padding) / this.cellSize);
    const row = this.boardSize - 1 - visualRow;

    if (row < 0 || row >= this.boardSize || col < 0 || col >= this.boardSize) {
      return null;
    }
    const pt = this._cellToPoint(row, col);
    const dist = Math.hypot(x - pt.x, y - pt.y);
    if (dist > this.cellSize * 0.48) return null;
    return { row, col };
  }

  /** 착수 애니메이션 트리거 */
  triggerStoneAnim(row, col, color = "black") {
    const now = performance.now();
    this.dropAnims.set(`${row},${col}`, { startTime: now, duration: 155 });
    this.ripples.push({
      row,
      col,
      startTime: now,
      duration: 420,
      color: color === "black" ? "rgba(35, 24, 12, 0.35)" : "rgba(255, 248, 232, 0.55)",
    });
  }

  updateState(state) {
    this.board = state.board.map((r) => r.slice());
    this.moves = state.moves || [];
    this.lastMove = state.last_move || null;

    this.forbiddenSet = new Set();
    this.forbiddenReasons = new Map();
    if (state.forbidden) {
      for (const [r, c] of state.forbidden) {
        this.forbiddenSet.add(`${r},${c}`);
      }
    }
    if (state.forbidden_reasons) {
      for (const [key, reason] of Object.entries(state.forbidden_reasons)) {
        this.forbiddenSet.add(key);
        this.forbiddenReasons.set(key, reason);
      }
    }

    const prevWinLen = this.winningLine.length;
    this.winningLine = state.winning_line || [];
    if (this.winningLine.length > 0 && prevWinLen === 0) {
      this.winAnimStart = performance.now();
    }
  }

  _startLoop() {
    const tick = (now) => {
      this._render(now);
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  _render(now) {
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    // 1. 캐싱된 나무 배경
    if (this.woodCanvas) {
      ctx.drawImage(this.woodCanvas, 0, 0, this.size, this.size);
    }

    // 2. 격자선, 화점, 좌표
    this._drawGrid(ctx);
    if (this.showCoords) {
      this._drawCoordinates(ctx);
    }

    // 3. 파동 효과 (돌 아래)
    this._drawRipples(ctx, now);

    // 4. 금수 표시 (흑 차례)
    if (this.showForbidden && this.forbiddenSet.size > 0) {
      this._drawForbiddenMarkers(ctx);
    }

    // 5. AI 힌트 강조
    if (this.hintCell) {
      this._drawHintMarker(ctx, this.hintCell.row, this.hintCell.col, now);
    }

    // 6. 호버 고스트 돌 (금수 자리 포함 빈 칸 모두 옅게 표시)
    if (this.interactive && this.hoverCell) {
      const { row, col } = this.hoverCell;
      if (this.board[row][col] === 0) {
        this._drawGhostStone(ctx, row, col);
      }
    }

    // 7. 보드 위의 모든 흑/백돌
    const plyMap = new Map();
    if (this.showNumbers) {
      for (const m of this.moves) {
        plyMap.set(`${m.row},${m.col}`, m.ply);
      }
    }

    for (let r = 0; r < this.boardSize; r++) {
      for (let c = 0; c < this.boardSize; c++) {
        const val = this.board[r][c];
        if (val === 0) continue;
        const key = `${r},${c}`;
        let scale = 1.0;
        const anim = this.dropAnims.get(key);
        if (anim) {
          const t = (now - anim.startTime) / anim.duration;
          if (t >= 1) {
            this.dropAnims.delete(key);
          } else {
            // 부드러운 탄성 착수감 (1.16 -> 1.0)
            const ease = 1 - Math.pow(1 - t, 3);
            scale = 1.16 - 0.16 * ease;
          }
        }
        const isLast = this.lastMove && this.lastMove.row === r && this.lastMove.col === c;
        this._drawStone(ctx, r, c, val === 1, scale, isLast, plyMap.get(key), now);
      }
    }

    // 8. 승리 5목 연결 빛줄기
    if (this.winningLine.length >= 2) {
      this._drawWinningLine(ctx, now);
    }

    ctx.restore();
  }

  _drawGrid(ctx) {
    const start = this.padding;
    const end = this.padding + (this.boardSize - 1) * this.cellSize;

    ctx.strokeStyle = "rgba(42, 26, 12, 0.72)";
    ctx.lineWidth = 1;

    for (let i = 0; i < this.boardSize; i++) {
      const pos = Math.round(start + i * this.cellSize) + 0.5;
      ctx.beginPath();
      ctx.moveTo(start, pos);
      ctx.lineTo(end, pos);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(pos, start);
      ctx.lineTo(pos, end);
      ctx.stroke();
    }

    // 외곽선 강조
    ctx.strokeStyle = "rgba(38, 22, 9, 0.88)";
    ctx.lineWidth = 1.8;
    ctx.strokeRect(start, start, end - start, end - start);

    // 화점 5개 (천원 H8 + 귀 4곳)
    const stars = [
      [3, 3],
      [3, 11],
      [7, 7],
      [11, 3],
      [11, 11],
    ];
    ctx.fillStyle = "rgba(38, 22, 9, 0.88)";
    const r = Math.max(2.6, this.cellSize * 0.095);
    for (const [sr, sc] of stars) {
      const pt = this._cellToPoint(sr, sc);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  _drawCoordinates(ctx) {
    const fontSize = Math.max(9.5, Math.min(12, this.padding * 0.34));
    ctx.font = `600 ${fontSize}px "Pretendard Variable", Inter, sans-serif`;
    ctx.fillStyle = "rgba(62, 38, 16, 0.72)";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    const offset = this.padding * 0.52;
    const end = this.padding + (this.boardSize - 1) * this.cellSize;

    for (let i = 0; i < this.boardSize; i++) {
      const colLabel = String.fromCharCode(65 + i);
      const x = this.padding + i * this.cellSize;
      ctx.fillText(colLabel, x, end + offset);
      ctx.fillText(colLabel, x, this.padding - offset);

      const rowLabel = String(i + 1);
      const y = this.padding + (this.boardSize - 1 - i) * this.cellSize;
      ctx.fillText(rowLabel, this.padding - offset, y);
      ctx.fillText(rowLabel, end + offset, y);
    }
  }

  _drawRipples(ctx, now) {
    for (let i = this.ripples.length - 1; i >= 0; i--) {
      const rp = this.ripples[i];
      const t = (now - rp.startTime) / rp.duration;
      if (t >= 1) {
        this.ripples.splice(i, 1);
        continue;
      }
      const pt = this._cellToPoint(rp.row, rp.col);
      const radius = this.cellSize * (0.42 + 0.48 * t);
      ctx.save();
      ctx.strokeStyle = rp.color;
      ctx.globalAlpha = 1 - t;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }

  _drawForbiddenMarkers(ctx) {
    const size = this.cellSize * 0.22;
    ctx.save();
    ctx.strokeStyle = "rgba(196, 46, 42, 0.82)";
    ctx.lineWidth = Math.max(1.8, this.cellSize * 0.065);
    ctx.lineCap = "round";

    for (const key of this.forbiddenSet) {
      const [r, c] = key.split(",").map(Number);
      if (this.board[r][c] !== 0) continue;
      const pt = this._cellToPoint(r, c);
      ctx.beginPath();
      ctx.moveTo(pt.x - size, pt.y - size);
      ctx.lineTo(pt.x + size, pt.y + size);
      ctx.moveTo(pt.x + size, pt.y - size);
      ctx.lineTo(pt.x - size, pt.y + size);
      ctx.stroke();
    }
    ctx.restore();
  }

  _drawGhostStone(ctx, row, col) {
    const pt = this._cellToPoint(row, col);
    const radius = this.cellSize * 0.44;
    const isBlack = this.humanColor === "black";
    ctx.save();
    ctx.globalAlpha = isBlack ? 0.42 : 0.62;
    const grad = ctx.createRadialGradient(
      pt.x - radius * 0.3,
      pt.y - radius * 0.3,
      radius * 0.1,
      pt.x,
      pt.y,
      radius
    );
    if (isBlack) {
      grad.addColorStop(0, "#4c4f57");
      grad.addColorStop(1, "#0d0e11");
    } else {
      grad.addColorStop(0, "#ffffff");
      grad.addColorStop(1, "#cfc6b6");
    }
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  _drawHintMarker(ctx, row, col, now) {
    const pt = this._cellToPoint(row, col);
    const pulse = 0.5 + 0.5 * Math.sin(now * 0.007);
    const radius = this.cellSize * (0.34 + 0.07 * pulse);

    ctx.save();
    ctx.fillStyle = "rgba(56, 198, 174, 0.24)";
    ctx.strokeStyle = "rgba(42, 180, 158, 0.95)";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "rgba(28, 130, 114, 0.95)";
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, this.cellSize * 0.1, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  _drawStone(ctx, row, col, isBlack, scale, isLast, plyNumber, now) {
    const pt = this._cellToPoint(row, col);
    const radius = this.cellSize * 0.455 * scale;

    ctx.save();

    // 입체 그림자
    ctx.beginPath();
    ctx.arc(pt.x + radius * 0.11, pt.y + radius * 0.14, radius * 0.99, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(24, 14, 5, 0.36)";
    ctx.fill();

    // 돌 본체 그라데이션
    const grad = ctx.createRadialGradient(
      pt.x - radius * 0.32,
      pt.y - radius * 0.34,
      radius * 0.08,
      pt.x,
      pt.y,
      radius
    );

    if (isBlack) {
      grad.addColorStop(0, "#5c606a");
      grad.addColorStop(0.28, "#26282e");
      grad.addColorStop(0.75, "#111216");
      grad.addColorStop(1, "#050507");
    } else {
      grad.addColorStop(0, "#ffffff");
      grad.addColorStop(0.58, "#f3ede2");
      grad.addColorStop(0.86, "#d7cec0");
      grad.addColorStop(1, "#b4aa9a");
    }

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = grad;
    ctx.fill();

    // 미세한 테두리 광택
    ctx.strokeStyle = isBlack ? "rgba(255, 255, 255, 0.06)" : "rgba(90, 76, 58, 0.22)";
    ctx.lineWidth = 0.8;
    ctx.stroke();

    // 수순 번호 표시
    if (this.showNumbers && plyNumber != null) {
      const fontSize = Math.max(9, radius * 0.78);
      ctx.font = `700 ${fontSize}px "Pretendard Variable", Inter, sans-serif`;
      ctx.fillStyle = isLast
        ? (isBlack ? "#f5c16c" : "#c74337")
        : (isBlack ? "rgba(240, 235, 226, 0.82)" : "rgba(38, 34, 30, 0.82)");
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(plyNumber), pt.x, pt.y + 0.5);
    } else if (isLast) {
      // 직전 착수 강조 마커 (펄스 링 + 중심점)
      const pulse = 0.5 + 0.5 * Math.sin(now * 0.006);
      const markerColor = isBlack ? "#f2be72" : "#d94a3d";
      ctx.fillStyle = markerColor;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, radius * 0.22, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = markerColor;
      ctx.globalAlpha = 0.55 + 0.35 * pulse;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, radius * (0.42 + 0.08 * pulse), 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.restore();
  }

  _drawWinningLine(ctx, now) {
    const first = this._cellToPoint(this.winningLine[0][0], this.winningLine[0][1]);
    const last = this._cellToPoint(
      this.winningLine[this.winningLine.length - 1][0],
      this.winningLine[this.winningLine.length - 1][1]
    );
    const progress = Math.min(1, (now - this.winAnimStart) / 420);
    const ease = 1 - Math.pow(1 - progress, 3);

    const curX = first.x + (last.x - first.x) * ease;
    const curY = first.y + (last.y - first.y) * ease;

    ctx.save();
    ctx.lineCap = "round";

    // 외곽 골드 글로우
    ctx.strokeStyle = "rgba(245, 189, 86, 0.45)";
    ctx.lineWidth = this.cellSize * 0.28;
    ctx.beginPath();
    ctx.moveTo(first.x, first.y);
    ctx.lineTo(curX, curY);
    ctx.stroke();

    // 중심 선
    ctx.strokeStyle = "#ffe29a";
    ctx.lineWidth = this.cellSize * 0.11;
    ctx.beginPath();
    ctx.moveTo(first.x, first.y);
    ctx.lineTo(curX, curY);
    ctx.stroke();

    // 승리 돌마다 은은한 골드 링
    ctx.strokeStyle = "rgba(255, 224, 140, 0.9)";
    ctx.lineWidth = 2.2;
    for (const [r, c] of this.winningLine) {
      const pt = this._cellToPoint(r, c);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, this.cellSize * 0.47, 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.restore();
  }
}

window.GomokuBoardRenderer = GomokuBoardRenderer;
