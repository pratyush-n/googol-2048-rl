(() => {
  const GOOGOL_EXP = 333;
  const LOG10_2 = Math.log10(2);

  const CLASSIC_STYLES = {
    0:  { bg: "#cdc1b4", fg: "#776e65" },
    1:  { bg: "#eee4da", fg: "#776e65" },
    2:  { bg: "#ede0c8", fg: "#776e65" },
    3:  { bg: "#f2b179", fg: "#f9f6f2" },
    4:  { bg: "#f59563", fg: "#f9f6f2" },
    5:  { bg: "#f67c5f", fg: "#f9f6f2" },
    6:  { bg: "#f65e3b", fg: "#f9f6f2" },
    7:  { bg: "#edcf72", fg: "#f9f6f2" },
    8:  { bg: "#edcc61", fg: "#f9f6f2" },
    9:  { bg: "#edc850", fg: "#f9f6f2" },
    10: { bg: "#edc53f", fg: "#f9f6f2" },
    11: { bg: "#edc22e", fg: "#f9f6f2", glow: "0 0 18px rgba(243,215,116,0.65)" },
    12: { bg: "#3c3a32", fg: "#f9f6f2", glow: "0 0 16px rgba(60,58,50,0.45)" },
  };

  // Precomputed fast lookup cache for Canvas tile colors & formatted labels (exponents 0..400)
  const BG_CACHE = new Array(405);
  const FG_CACHE = new Array(405);
  const TXT_CACHE = new Array(405);

  function formatTileExp(exp) {
    if (exp <= 0) return "";
    if (exp < 405 && TXT_CACHE[exp] !== undefined) return TXT_CACHE[exp];
    let s;
    if (exp <= 16) s = String(1 << exp);
    else if (exp === GOOGOL_EXP) s = "1.7e100";
    else {
      const log10 = exp * LOG10_2;
      const p10 = Math.floor(log10);
      const mant = Math.pow(10, log10 - p10);
      if (p10 < 15) {
        const val = Math.pow(2, exp);
        if (val < 1e6) s = `${Math.floor(val / 1000)}K`;
        else if (val < 1e9) s = `${(val / 1e6).toFixed(1)}M`;
        else if (val < 1e12) s = `${(val / 1e9).toFixed(1)}B`;
        else s = `${(val / 1e12).toFixed(1)}T`;
      } else {
        s = `${mant.toFixed(1)}e${p10}`;
      }
    }
    if (exp < 405) TXT_CACHE[exp] = s;
    return s;
  }

  for (let e = 0; e < 405; e++) {
    if (e <= 12) {
      BG_CACHE[e] = CLASSIC_STYLES[e].bg;
      FG_CACHE[e] = CLASSIC_STYLES[e].fg;
    } else if (e >= GOOGOL_EXP) {
      BG_CACHE[e] = "#d61f85";
      FG_CACHE[e] = "#ffffff";
    } else {
      const hue = (260 + (e - 13) * 17) % 360;
      const light = e > 60 ? 34 : 40;
      BG_CACHE[e] = `hsl(${hue}, 68%, ${light}%)`;
      FG_CACHE[e] = "#ffffff";
    }
    TXT_CACHE[e] = formatTileExp(e);
  }

  function heroStyle(exp) {
    if (exp <= 12) return CLASSIC_STYLES[exp] || CLASSIC_STYLES[0];
    if (exp >= GOOGOL_EXP) {
      return {
        bg: "linear-gradient(135deg, #ff0080, #7928ca, #ffb703)",
        fg: "#ffffff",
        glow: "0 0 22px rgba(255, 0, 128, 0.7)",
      };
    }
    const hue = (260 + (exp - 13) * 17) % 360;
    return {
      bg: `hsl(${hue}, 68%, ${exp > 60 ? 34 : 40}%)`,
      fg: "#ffffff",
      glow: exp >= 20 ? `0 0 10px hsla(${hue}, 80%, 50%, 0.45)` : "",
    };
  }

  function lenClass(txt) {
    if (txt.length >= 7) return "len-7";
    if (txt.length === 6) return "len-6";
    if (txt.length === 5) return "len-5";
    if (txt.length === 4) return "len-4";
    return "";
  }

  // DOM refs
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
  const milestonesRow = document.getElementById("milestones-row");
  const spotlightLabel = document.getElementById("spotlight-label");
  const btnAutoBest = document.getElementById("btn-auto-best");
  const heroBoardEl = document.getElementById("hero-board");
  const statusMsgEl = document.getElementById("status-msg");
  const humanHintEl = document.getElementById("human-hint");
  const top5ListEl = document.getElementById("top5-list");
  const btnPause = document.getElementById("btn-pause");
  const btnTrain = document.getElementById("btn-train");
  const btnTurbo = document.getElementById("btn-turbo");
  const btnLookahead = document.getElementById("btn-lookahead");
  const highestListEl = document.getElementById("highest-list");
  const arenaCountLabel = document.getElementById("arena-count-label");
  const envPills = document.getElementById("env-pills");

  const chartExpCanvas = document.getElementById("chart-exp");
  const chartLossCanvas = document.getElementById("chart-loss");
  const wallCanvas = document.getElementById("arena-wall");
  const wallCtx = wallCanvas.getContext("2d");

  // Hero 16 DOM tiles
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

  function renderHeroBoard(board) {
    for (let i = 0; i < 16; i++) {
      const exp = board[i];
      const { el, valSpan, subSpan } = heroTiles[i];
      const txt = formatTileExp(exp);
      const st = heroStyle(exp);
      el.className = `tile ${lenClass(txt)}`;
      el.style.background = st.bg;
      el.style.color = st.fg;
      el.style.boxShadow = st.glow || "none";
      valSpan.textContent = txt;
      subSpan.textContent = exp >= 13 ? `2^${exp}` : "";
    }
  }

  // Ultra-fast HiDPI Canvas renderer for 16..256 parallel arenas (< 3ms per frame!)
  let wallLayout = { cols: 8, cardW: 130, cardH: 150, gap: 8, count: 0 };

  function renderArenaWall(arenas, spotlightIdx) {
    const count = arenas.length;
    const containerW = wallCanvas.parentElement.clientWidth - 20;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    // Choose crisp card size based on arena count & screen width
    const minCardW = count >= 128 ? 118 : count >= 64 ? 132 : 155;
    const gap = 8;
    const cols = Math.max(2, Math.floor((containerW + gap) / (minCardW + gap)));
    const rows = Math.ceil(count / cols);
    const cardW = (containerW - gap * (cols - 1)) / cols;
    const headerH = 18;
    const footerH = 15;
    const boardPad = 4;
    const boardSize = cardW - 10;
    const cardH = Math.ceil(headerH + boardSize + footerH + 10);
    const totalH = rows * cardH + (rows - 1) * gap;

    wallLayout = { cols, cardW, cardH, gap, count };

    const targetW = Math.floor(containerW * dpr);
    const targetH = Math.floor(totalH * dpr);
    if (wallCanvas.width !== targetW || wallCanvas.height !== targetH) {
      wallCanvas.width = targetW;
      wallCanvas.height = targetH;
      wallCanvas.style.height = `${totalH}px`;
    }

    wallCtx.save();
    wallCtx.scale(dpr, dpr);
    wallCtx.clearRect(0, 0, containerW, totalH);

    const tileGap = 3;
    const tileSize = (boardSize - boardPad * 2 - tileGap * 3) / 4;
    const showText = tileSize >= 17;

    wallCtx.textAlign = "center";
    wallCtx.textBaseline = "middle";

    for (let idx = 0; idx < count; idx++) {
      const a = arenas[idx];
      const r = Math.floor(idx / cols);
      const c = idx % cols;
      const x = c * (cardW + gap);
      const y = r * (cardH + gap);
      const isSpot = idx === spotlightIdx;

      // Card background & border
      wallCtx.fillStyle = isSpot ? "#f5efff" : "#faf6ee";
      wallCtx.fillRect(x, y, cardW, cardH);
      wallCtx.strokeStyle = isSpot ? "#6f42c1" : "#dfd6c8";
      wallCtx.lineWidth = isSpot ? 2.2 : 1;
      wallCtx.strokeRect(x + 0.5, y + 0.5, cardW - 1, cardH - 1);

      // Header: #id on left, max tile on right
      wallCtx.fillStyle = "#5c534a";
      wallCtx.font = "bold 10px sans-serif";
      wallCtx.textAlign = "left";
      wallCtx.fillText(`#${a.id}`, x + 5, y + 11);

      wallCtx.fillStyle = a.m >= 12 ? "#6f42c1" : "#8f7a66";
      wallCtx.textAlign = "right";
      const maxTxt = a.m > 0 ? `${formatTileExp(a.m)}` : "0";
      wallCtx.fillText(maxTxt, x + cardW - 5, y + 11);

      // 4x4 board container
      const bx = x + 5;
      const by = y + headerH + 2;
      wallCtx.fillStyle = "#bbada0";
      wallCtx.fillRect(bx, by, boardSize, boardSize);

      // 16 tiles
      const b = a.b;
      wallCtx.textAlign = "center";
      for (let t = 0; t < 16; t++) {
        const exp = b[t];
        const tr = t >> 2;
        const tc = t & 3;
        const tx = bx + boardPad + tc * (tileSize + tileGap);
        const ty = by + boardPad + tr * (tileSize + tileGap);

        wallCtx.fillStyle = exp < 405 ? BG_CACHE[exp] : "#d61f85";
        wallCtx.fillRect(tx, ty, tileSize, tileSize);

        if (exp > 0 && showText) {
          const txt = exp < 405 ? TXT_CACHE[exp] : formatTileExp(exp);
          wallCtx.fillStyle = exp < 405 ? FG_CACHE[exp] : "#ffffff";
          const fSize = txt.length >= 5 ? 7 : txt.length === 4 ? 8 : 9.5;
          wallCtx.font = `800 ${fSize}px sans-serif`;
          wallCtx.fillText(txt, tx + tileSize / 2, ty + tileSize / 2 + 0.5);
        }
      }

      // Footer: score & episode
      const fy = by + boardSize + 10;
      wallCtx.fillStyle = "#85796e";
      wallCtx.font = "600 9.5px sans-serif";
      wallCtx.textAlign = "left";
      wallCtx.fillText(a.s, x + 5, fy);
      wallCtx.textAlign = "right";
      wallCtx.fillText(`E${a.e}`, x + cardW - 5, fy);
    }

    wallCtx.restore();
  }

  wallCanvas.addEventListener("click", (evt) => {
    const rect = wallCanvas.getBoundingClientRect();
    const mx = evt.clientX - rect.left;
    const my = evt.clientY - rect.top;
    const { cols, cardW, cardH, gap, count } = wallLayout;
    const c = Math.floor(mx / (cardW + gap));
    const r = Math.floor(my / (cardH + gap));
    if (c < 0 || c >= cols || r < 0) return;
    const idx = r * cols + c;
    if (idx >= 0 && idx < count) {
      sendCmd({ type: "select_env", value: idx });
    }
  });

  function drawLineChart(canvas, history, seriesDefs) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const padL = 42, padR = 12, padT = 12, padB = 22;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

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

    // Light up unlocked Googol milestones
    milestonesRow.querySelectorAll(".ms").forEach((el) => {
      el.classList.toggle("hit", st.best_exp >= Number(el.dataset.exp));
    });

    spotlightLabel.textContent = `Arena #${spot.id} · Ep ${spot.episode} · Max 2^${spot.max_exp} (${spot.max_label || 0}) · Floor 2^${spot.floor}`;
    btnAutoBest.classList.toggle("active", cfg.auto_best);

    renderHeroBoard(spot.board);
    statusMsgEl.textContent = st.status_message;
    humanHintEl.classList.toggle("hidden", cfg.mode !== "human");

    // Top-5 live leaderboard chips
    if (state.top5) {
      top5ListEl.innerHTML = state.top5
        .map(
          (t) =>
            `<button class="top5-chip ${t.id === cfg.spotlight_idx ? "selected" : ""}" data-id="${t.id}">#${t.id} · ${t.max_label || 0} (2^${t.max_exp}) · ${t.score_fmt}</button>`
        )
        .join("");
    }

    btnPause.textContent = cfg.paused ? "Resume" : "Pause";
    const isRL = cfg.mode === "rl_ntuple" || cfg.mode === "rl_torch_dqn";
    btnTrain.disabled = !isRL;
    btnTrain.style.opacity = isRL ? "1" : "0.5";
    btnTrain.textContent = cfg.train_enabled ? "Learn: ON" : "Learn: OFF";
    btnTrain.classList.toggle("active", isRL && cfg.train_enabled);

    const boosting = cfg.turbo_remaining > 0;
    btnTurbo.classList.toggle("boosting", boosting);
    btnTurbo.textContent = boosting
      ? `⚡ Boosting (${(cfg.turbo_remaining / 1000).toFixed(0)}k left)`
      : "⚡ Turbo +1M Steps";

    btnLookahead.textContent = cfg.lookahead >= 2 ? "Lookahead: 2-Ply ★" : "Lookahead: 1-Ply";
    btnLookahead.classList.toggle("active", cfg.lookahead >= 2);

    syncRadios("mode", cfg.mode);
    syncRadios("speed", cfg.speed);
    syncRadios("gen_mode", cfg.gen_mode);
    syncRadios("prog_mode", cfg.prog_mode);

    envPills.querySelectorAll("button").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.envs) === cfg.num_envs);
    });
    arenaCountLabel.textContent = String(state.arenas.length);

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

    // Render 16..256 parallel arenas on HiDPI Canvas
    renderArenaWall(state.arenas, cfg.spotlight_idx);

    // Live charts
    drawLineChart(chartExpCanvas, state.chart, [
      { key: "avg_exp", color: "#e67e22", fixedMin: 0, dec: 1 },
      { key: "peak_exp", color: "#6f42c1", fixedMin: 0, dec: 0 },
    ]);
    drawLineChart(chartLossCanvas, state.chart, [
      { key: "loss", color: "#c0392b", fixedMin: 0, dec: 1 },
      { key: "avg_ret", color: "#27ae60", fixedMin: 0, dec: 0 },
    ]);
  }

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

  // Event listeners
  btnPause.addEventListener("click", () => sendCmd({ type: "toggle_pause" }));
  btnTrain.addEventListener("click", () => sendCmd({ type: "toggle_train" }));
  btnTurbo.addEventListener("click", () => sendCmd({ type: "turbo_boost", steps: 1000000 }));
  btnLookahead.addEventListener("click", () => sendCmd({ type: "toggle_lookahead" }));
  btnAutoBest.addEventListener("click", () => sendCmd({ type: "select_env", value: "auto" }));

  top5ListEl.addEventListener("click", (evt) => {
    const btn = evt.target.closest(".top5-chip");
    if (btn) sendCmd({ type: "select_env", value: Number(btn.dataset.id) });
  });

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
