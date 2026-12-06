(() => {
  const GOOGOL_EXP = 333;
  const LOG10_2 = Math.log10(2);

  // Classic 2048 tile colors for exponents 1..12, then rich cosmic spectrum up to Googol (2^333)!
  const CLASSIC_STYLES = {
    0:  { bg: "#cdc1b4", fg: "#776e65" },
    1:  { bg: "#eee4da", fg: "#776e65" }, // 2
    2:  { bg: "#ede0c8", fg: "#776e65" }, // 4
    3:  { bg: "#f2b179", fg: "#f9f6f2" }, // 8
    4:  { bg: "#f59563", fg: "#f9f6f2" }, // 16
    5:  { bg: "#f67c5f", fg: "#f9f6f2" }, // 32
    6:  { bg: "#f65e3b", fg: "#f9f6f2" }, // 64
    7:  { bg: "#edcf72", fg: "#f9f6f2" }, // 128
    8:  { bg: "#edcc61", fg: "#f9f6f2" }, // 256
    9:  { bg: "#edc850", fg: "#f9f6f2" }, // 512
    10: { bg: "#edc53f", fg: "#f9f6f2" }, // 1024
    11: { bg: "#edc22e", fg: "#f9f6f2", glow: "0 0 18px rgba(243,215,116,0.65)" }, // 2048
    12: { bg: "#3c3a32", fg: "#f9f6f2", glow: "0 0 16px rgba(60,58,50,0.45)" }, // 4096
  };

  function tileStyle(exp) {
    if (exp <= 12) return CLASSIC_STYLES[exp] || CLASSIC_STYLES[0];
    if (exp >= GOOGOL_EXP) {
      return {
        bg: "linear-gradient(135deg, #ff0080, #7928ca, #ffb703)",
        fg: "#ffffff",
        glow: "0 0 22px rgba(255, 0, 128, 0.7)",
      };
    }
    // Smooth procedural palette across 13..332
    const hue = (260 + (exp - 13) * 17) % 360;
    const sat = 68;
    const light = exp > 60 ? 34 : 40;
    return {
      bg: `hsl(${hue}, ${sat}%, ${light}%)`,
      fg: "#ffffff",
      glow: exp >= 20 ? `0 0 10px hsla(${hue}, 80%, 50%, 0.45)` : "",
    };
  }

  function formatTileExp(exp) {
    if (exp <= 0) return "";
    if (exp <= 16) return String(1 << exp);
    if (exp === GOOGOL_EXP) return "1.7e100";
    const log10 = exp * LOG10_2;
    const p10 = Math.floor(log10);
    const mant = Math.pow(10, log10 - p10);
    if (p10 < 15) {
      const val = Math.pow(2, exp);
      if (val < 1e6) return `${Math.floor(val / 1000)}K`;
      if (val < 1e9) return `${(val / 1e6).toFixed(1)}M`;
      if (val < 1e12) return `${(val / 1e9).toFixed(1)}B`;
      return `${(val / 1e12).toFixed(1)}T`;
    }
    return `${mant.toFixed(1)}e${p10}`;
  }

  function lenClass(txt) {
    if (txt.length >= 7) return "len-7";
    if (txt.length === 6) return "len-6";
    if (txt.length === 5) return "len-5";
    if (txt.length === 4) return "len-4";
    return "";
  }

  // DOM references
  const connBadge = document.getElementById("conn-badge");
  const heroScoreEl = document.getElementById("hero-score");
  const bestScoreEl = document.getElementById("best-score");
  const bestTileEl = document.getElementById("best-tile");
  const googolExpText = document.getElementById("googol-exp-text");
  const googolPctText = document.getElementById("googol-pct-text");
  const googolBar = document.getElementById("googol-bar");
  const statSps = document.getElementById("stat-sps");
  const statEpisodes = document.getElementById("stat-episodes");
  const statRlSteps = document.getElementById("stat-rl-steps");
  const statLoss = document.getElementById("stat-loss");
  const statEps = document.getElementById("stat-eps");
  const statGoogols = document.getElementById("stat-googols");
  const spotlightLabel = document.getElementById("spotlight-label");
  const btnAutoBest = document.getElementById("btn-auto-best");
  const heroBoardEl = document.getElementById("hero-board");
  const statusMsgEl = document.getElementById("status-msg");
  const humanHintEl = document.getElementById("human-hint");
  const btnPause = document.getElementById("btn-pause");
  const btnTrain = document.getElementById("btn-train");
  const highestListEl = document.getElementById("highest-list");
  const parallelGridEl = document.getElementById("parallel-grid");
  const arenaCountLabel = document.getElementById("arena-count-label");
  const envPills = document.getElementById("env-pills");

  const chartExpCanvas = document.getElementById("chart-exp");
  const chartLossCanvas = document.getElementById("chart-loss");

  // Build hero board 16 tiles once
  const heroTiles = [];
  for (let i = 0; i < 16; i++) {
    const t = document.createElement("div");
    t.className = "tile";
    const valSpan = document.createElement("span");
    const subSpan = document.createElement("span");
    subSpan.className = "exp-sub";
    t.appendChild(valSpan);
    t.appendChild(subSpan);
    heroBoardEl.appendChild(t);
    heroTiles.push({ el: t, valSpan, subSpan });
  }

  // Parallel arena DOM cache
  let arenaCards = [];

  function ensureArenaCards(count) {
    if (arenaCards.length === count) return;
    parallelGridEl.innerHTML = "";
    arenaCards = [];
    for (let i = 0; i < count; i++) {
      const card = document.createElement("div");
      card.className = "arena-card";
      card.addEventListener("click", () => sendCmd({ type: "select_env", value: i }));

      const meta = document.createElement("div");
      meta.className = "arena-meta";
      const badge = document.createElement("span");
      badge.className = "arena-badge";
      badge.textContent = `#${i}`;
      const maxSpan = document.createElement("span");
      maxSpan.className = "arena-max";
      meta.appendChild(badge);
      meta.appendChild(maxSpan);

      const miniBoard = document.createElement("div");
      miniBoard.className = "board mini-board";
      const cells = [];
      for (let c = 0; c < 16; c++) {
        const cell = document.createElement("div");
        cell.className = "tile";
        miniBoard.appendChild(cell);
        cells.push(cell);
      }

      const sub = document.createElement("div");
      sub.className = "arena-sub";
      const scoreSpan = document.createElement("span");
      const epSpan = document.createElement("span");
      sub.appendChild(scoreSpan);
      sub.appendChild(epSpan);

      card.appendChild(meta);
      card.appendChild(miniBoard);
      card.appendChild(sub);
      parallelGridEl.appendChild(card);

      arenaCards.push({ card, maxSpan, cells, scoreSpan, epSpan });
    }
    arenaCountLabel.textContent = String(count);
  }

  function renderHeroBoard(board) {
    for (let i = 0; i < 16; i++) {
      const exp = board[i];
      const { el, valSpan, subSpan } = heroTiles[i];
      const txt = formatTileExp(exp);
      const st = tileStyle(exp);
      el.className = `tile ${lenClass(txt)}`;
      el.style.background = st.bg;
      el.style.color = st.fg;
      el.style.boxShadow = st.glow || "none";
      valSpan.textContent = txt;
      subSpan.textContent = exp >= 13 ? `2^${exp}` : "";
    }
  }

  function renderArenaCard(cardObj, arena, isSelected) {
    cardObj.card.className = isSelected ? "arena-card selected" : "arena-card";
    cardObj.maxSpan.textContent = arena.max_exp > 0 ? `${arena.max_label} (2^${arena.max_exp})` : "0";
    cardObj.scoreSpan.textContent = `Score: ${arena.score_fmt}`;
    cardObj.epSpan.textContent = `Ep ${arena.episode}`;

    const board = arena.board;
    for (let i = 0; i < 16; i++) {
      const exp = board[i];
      const cell = cardObj.cells[i];
      const txt = formatTileExp(exp);
      const st = tileStyle(exp);
      cell.className = `tile ${lenClass(txt)}`;
      cell.style.background = st.bg;
      cell.style.color = st.fg;
      cell.textContent = txt;
    }
  }

  function drawLineChart(canvas, history, seriesDefs) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const padL = 42, padR = 12, padT = 12, padB = 22;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    // Grid lines
    ctx.strokeStyle = "#ebe3d6";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g++) {
      const y = padT + (plotH * g) / 4;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(W - padR, y);
      ctx.stroke();
    }

    if (!history || history.length < 2) {
      ctx.fillStyle = "#9c8f82";
      ctx.font = "12px sans-serif";
      ctx.fillText("Collecting live training telemetry…", padL + 10, padT + plotH / 2);
      return;
    }

    seriesDefs.forEach((s, idx) => {
      const vals = history.map((pt) => Number(pt[s.key] || 0));
      let minV = s.fixedMin !== undefined ? s.fixedMin : Math.min(...vals);
      let maxV = Math.max(...vals);
      if (maxV - minV < 1e-6) maxV = minV + 1;

      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      vals.forEach((v, i) => {
        const x = padL + (i / (vals.length - 1)) * plotW;
        const y = padT + plotH - ((v - minV) / (maxV - minV)) * plotH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Axis labels for first series on left, second on right
      ctx.fillStyle = s.color;
      ctx.font = "bold 10px sans-serif";
      if (idx === 0) {
        ctx.fillText(maxV.toFixed(s.dec || 0), 4, padT + 8);
        ctx.fillText(minV.toFixed(s.dec || 0), 4, padT + plotH);
      } else {
        const txt = maxV.toFixed(s.dec || 0);
        ctx.fillText(txt, W - padR - ctx.measureText(txt).width, padT + 8);
      }
    });

    // Bottom episode range
    ctx.fillStyle = "#8d8176";
    ctx.font = "10px sans-serif";
    const firstEp = history[0].episodes || 0;
    const lastEp = history[history.length - 1].episodes || 0;
    ctx.fillText(`Ep ${firstEp}`, padL, H - 6);
    const endTxt = `Ep ${lastEp}`;
    ctx.fillText(endTxt, W - padR - ctx.measureText(endTxt).width, H - 6);
  }

  function syncRadios(name, val) {
    document.querySelectorAll(`input[name="${name}"]`).forEach((el) => {
      el.checked = el.value === val;
    });
  }

  let currentMode = "rl_ntuple";

  function applyState(state) {
    const cfg = state.config;
    const st = state.stats;
    const ag = state.agent;
    const spot = state.spotlight;

    currentMode = cfg.mode;

    heroScoreEl.textContent = spot.score_fmt;
    bestScoreEl.textContent = st.best_score_fmt;
    bestTileEl.textContent = st.best_exp > 0 ? `${st.best_tile_label}` : "0";

    googolExpText.textContent = `2^${st.best_exp} / 2^${GOOGOL_EXP}`;
    googolPctText.textContent = `${st.googol_progress_pct.toFixed(2)}%`;
    googolBar.style.width = `${Math.max(1.5, st.googol_progress_pct)}%`;

    statSps.textContent = Number(st.steps_per_sec).toLocaleString();
    statEpisodes.textContent = Number(st.total_episodes).toLocaleString();
    statRlSteps.textContent = Number(ag.total_steps || 0).toLocaleString();
    statLoss.textContent = ag.loss !== undefined ? String(ag.loss) : "0";
    statEps.textContent = ag.epsilon !== undefined ? String(ag.epsilon) : "0";
    statGoogols.textContent = String(st.googol_hits);

    spotlightLabel.textContent = `Arena #${spot.id} · Ep ${spot.episode} · Max 2^${spot.max_exp} (${spot.max_label || 0}) · Spawn Floor 2^${spot.floor}`;
    btnAutoBest.classList.toggle("active", cfg.auto_best);

    renderHeroBoard(spot.board);
    statusMsgEl.textContent = st.status_message;
    humanHintEl.classList.toggle("hidden", cfg.mode !== "human");

    btnPause.textContent = cfg.paused ? "Resume" : "Pause";
    const isRL = cfg.mode === "rl_ntuple" || cfg.mode === "rl_torch_dqn";
    btnTrain.disabled = !isRL;
    btnTrain.style.opacity = isRL ? "1" : "0.5";
    btnTrain.textContent = cfg.train_enabled ? "Learn: ON" : "Learn: OFF";
    btnTrain.classList.toggle("active", isRL && cfg.train_enabled);

    syncRadios("mode", cfg.mode);
    syncRadios("speed", cfg.speed);
    syncRadios("gen_mode", cfg.gen_mode);
    syncRadios("prog_mode", cfg.prog_mode);

    envPills.querySelectorAll("button").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.envs) === cfg.num_envs);
    });

    // Highest numbers histogram
    if (st.highest_numbers && st.highest_numbers.length > 0) {
      highestListEl.innerHTML = st.highest_numbers
        .map(
          (r) =>
            `<div class="highest-row"><span class="highest-tile-key">${r.label}:</span><span class="highest-tile-val">${r.count} (${r.pct.toFixed(1)}%)</span></div>`
        )
        .join("");
    } else {
      highestListEl.innerHTML = `<div class="empty-hint">Waiting for completed episodes…</div>`;
    }

    // Parallel arenas grid
    ensureArenaCards(state.arenas.length);
    for (let i = 0; i < state.arenas.length; i++) {
      renderArenaCard(arenaCards[i], state.arenas[i], i === cfg.spotlight_idx);
    }

    // Live charts
    drawLineChart(chartExpCanvas, state.chart, [
      { key: "avg_exp", color: "#e67e22", fixedMin: 0, dec: 1 },
      { key: "peak_exp", color: "#6f42c1", fixedMin: 0, dec: 0 },
    ]);
    drawLineChart(chartLossCanvas, state.chart, [
      { key: "loss", color: "#c0392b", fixedMin: 0, dec: 2 },
      { key: "avg_ret", color: "#27ae60", fixedMin: 0, dec: 0 },
    ]);
  }

  // WebSocket management with auto-reconnect
  let ws = null;
  function sendCmd(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(obj));
    }
  }

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onopen = () => {
      connBadge.textContent = "Live";
      connBadge.className = "conn-badge ok";
    };
    ws.onmessage = (evt) => {
      try {
        applyState(JSON.parse(evt.data));
      } catch (e) {
        console.error(e);
      }
    };
    ws.onclose = () => {
      connBadge.textContent = "Reconnecting…";
      connBadge.className = "conn-badge err";
      setTimeout(connectWS, 1000);
    };
    ws.onerror = () => ws.close();
  }

  // Control event listeners
  btnPause.addEventListener("click", () => sendCmd({ type: "toggle_pause" }));
  btnTrain.addEventListener("click", () => sendCmd({ type: "toggle_train" }));
  btnAutoBest.addEventListener("click", () => sendCmd({ type: "select_env", value: "auto" }));

  document.querySelectorAll('input[name="mode"]').forEach((el) =>
    el.addEventListener("change", () => sendCmd({ type: "set_mode", value: el.value }))
  );
  document.querySelectorAll('input[name="speed"]').forEach((el) =>
    el.addEventListener("change", () => sendCmd({ type: "set_speed", value: el.value }))
  );
  document.querySelectorAll('input[name="gen_mode"]').forEach((el) =>
    el.addEventListener("change", () => sendCmd({ type: "set_gen_mode", value: el.value }))
  );
  document.querySelectorAll('input[name="prog_mode"]').forEach((el) =>
    el.addEventListener("change", () => sendCmd({ type: "set_prog_mode", value: el.value }))
  );

  envPills.querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", () => sendCmd({ type: "set_num_envs", value: Number(b.dataset.envs) }))
  );

  document.getElementById("btn-save").addEventListener("click", () => sendCmd({ type: "save_model" }));
  document.getElementById("btn-load").addEventListener("click", () => sendCmd({ type: "load_model" }));
  document.getElementById("btn-reset-model").addEventListener("click", () => sendCmd({ type: "reset_model" }));
  document.getElementById("btn-reset-boards").addEventListener("click", () => sendCmd({ type: "reset_boards" }));
  document.getElementById("btn-clear-stats").addEventListener("click", () => sendCmd({ type: "clear_stats" }));

  // Keyboard support for Play Myself mode (0=UP, 1=RIGHT, 2=DOWN, 3=LEFT)
  const KEY_TO_MOVE = {
    ArrowUp: 0, w: 0, W: 0,
    ArrowRight: 1, d: 1, D: 1,
    ArrowDown: 2, s: 2, S: 2,
    ArrowLeft: 3, a: 3, A: 3,
  };
  window.addEventListener("keydown", (e) => {
    if (currentMode !== "human") return;
    if (e.key in KEY_TO_MOVE) {
      e.preventDefault();
      sendCmd({ type: "human_move", move: KEY_TO_MOVE[e.key] });
    }
  });

  connectWS();
})();
