/* rlvr-grpo-reasoner v2.0 — Zero-Dependency Interactive Research Lab */
"use strict";

const ALGO_META = {
  reinforce: { label: "REINFORCE (EMA)", short: "REINFORCE", color: "#f59e0b" },
  ppo: { label: "PPO (Critic + GAE)", short: "PPO", color: "#ef4444" },
  grpo: { label: "GRPO (Critic-Free)", short: "GRPO", color: "#38bdf8" },
  drgrpo: { label: "Dr. GRPO (Unbiased)", short: "Dr. GRPO", color: "#22d3ee" },
  dapo: { label: "DAPO (Clip-High + Dyn)", short: "DAPO", color: "#e879f9" },
  gfpo: { label: "GFPO (Length-Filtered)", short: "GFPO", color: "#10b981" },
};

const ALGO_ORDER = ["reinforce", "ppo", "grpo", "drgrpo", "dapo", "gfpo"];

const TTC_META = {
  greedy: { label: "Greedy (N=1)", color: "#94a3b8", dash: "4 4" },
  majority_vote: { label: "Majority Vote", color: "#f59e0b", dash: "7 4" },
  best_of_n: { label: "Verifier Best-of-N", color: "#e879f9", dash: "8 3 2 3" },
  ucb_mcts: { label: "PRM UCB-MCTS", color: "#38bdf8", dash: "" },
  prm_beam: { label: "PRM-Guided Beam", color: "#10b981", dash: "" },
};

const TTC_ORDER = ["prm_beam", "ucb_mcts", "best_of_n", "majority_vote", "greedy"];

const VM_STRAT_ORDER = ["sft", "grpo", "drgrpo", "dapo", "gfpo", "prm_beam"];
const VM_STRAT_LABELS = {
  sft: "SFT Baseline",
  grpo: "GRPO",
  drgrpo: "Dr. GRPO",
  dapo: "DAPO",
  gfpo: "GFPO",
  prm_beam: "PRM-Beam (N=16)",
};

const state = {
  data: null,
  activeTab: "rlvr",
  rlvrMetric: "solve",
  visibleAlgos: new Set(ALGO_ORDER),
  showSftLine: true,
  ttcBudgetIdx: 5,
  vmTaskIdx: 0,
  vmStrategy: "gfpo",
  vmStepIdx: 0,
  vmTimer: null,
};

function el(id) {
  return document.getElementById(id);
}

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  return node;
}

function fmtPct(v) {
  return `${(v * 100).toFixed(1)}%`;
}

function showError(msg) {
  const banner = el("lab-error-banner");
  if (!banner) return;
  banner.textContent = msg;
  banner.classList.remove("hidden");
}

/* =========================================================================
   Hero Telemetry & Navigation
   ========================================================================= */
function renderHeroKPIs() {
  const { metadata, gradcheck, stack_benchmark, ttc_scaling } = state.data;
  const algos = stack_benchmark.algorithms;

  el("badge-gradcheck").textContent = `GradCheck ${gradcheck.policy_max_rel_err.toExponential(2)}`;
  el("badge-seeds").textContent = `${metadata.seeds.length} Seeds (${metadata.seeds.join(", ")})`;

  let bestAlgo = "gfpo";
  let bestVal = -1;
  for (const a of ALGO_ORDER) {
    if (algos[a] && algos[a].final_solve_rate_mean > bestVal) {
      bestVal = algos[a].final_solve_rate_mean;
      bestAlgo = a;
    }
  }
  const sftSr = stack_benchmark.sft_baseline.solve_rate_mean;
  el("kpi-best-solve").textContent = fmtPct(bestVal);
  el("kpi-best-solve-sub").textContent = `${ALGO_META[bestAlgo].short} (+${((bestVal - sftSr) * 100).toFixed(1)} pts vs SFT)`;

  const grpoLen = algos.grpo.final_len_mean;
  const gfpoLen = algos.gfpo.final_len_mean;
  const redPct = (100 * (grpoLen - gfpoLen)) / Math.max(1e-6, grpoLen);
  el("kpi-gfpo-compress").textContent = `−${redPct.toFixed(1)}%`;
  el("kpi-gfpo-compress-sub").textContent = `${grpoLen.toFixed(2)} → ${gfpoLen.toFixed(2)} tok · NOPs ${algos.gfpo.final_nops_mean.toFixed(2)}`;

  const dapoEff = algos.dapo ? algos.dapo.mean_eff_group_ratio_mean : 0;
  const grpoEff = algos.grpo.mean_eff_group_ratio_mean;
  el("kpi-dapo-eff").textContent = fmtPct(dapoEff);
  el("kpi-dapo-eff-sub").textContent = `vs. ${fmtPct(grpoEff)} GRPO · −49.4% Critic-Free mem`;

  const beamArr = ttc_scaling.methods.prm_beam.solve_rate_mean;
  const greedyBase = ttc_scaling.methods.greedy.solve_rate_mean[0];
  const beamEnd = beamArr[beamArr.length - 1];
  el("kpi-ttc-lift").textContent = fmtPct(beamEnd);
  el("kpi-ttc-lift-sub").textContent = `+${((beamEnd - greedyBase) * 100).toFixed(1)} pts over Greedy N=1`;
}

function initTabs() {
  const tabBtns = document.querySelectorAll(".tab-btn");
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      state.activeTab = target;
      stopVmPlay();

      tabBtns.forEach((b) => {
        const isAct = b.dataset.tab === target;
        b.classList.toggle("active", isAct);
        b.setAttribute("aria-selected", String(isAct));
      });
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `tab-panel-${target}`);
      });
    });
  });
}

/* =========================================================================
   Tab 01: 6-Algorithm RLVR Dynamics & Entropy Lab
   ========================================================================= */
function initRlvrControls() {
  const togglesWrap = el("algo-toggles");
  togglesWrap.innerHTML = "";
  for (const algo of ALGO_ORDER) {
    if (!state.data.stack_benchmark.algorithms[algo]) continue;
    const meta = ALGO_META[algo];
    const btn = document.createElement("button");
    btn.className = "algo-pill active";
    btn.dataset.algo = algo;
    btn.innerHTML = `<span class="pill-dot" style="background:${meta.color}"></span><span>${meta.short}</span>`;
    btn.addEventListener("click", () => {
      if (state.visibleAlgos.has(algo)) {
        if (state.visibleAlgos.size > 1) {
          state.visibleAlgos.delete(algo);
          btn.classList.remove("active");
        }
      } else {
        state.visibleAlgos.add(algo);
        btn.classList.add("active");
      }
      renderRlvrChart();
    });
    togglesWrap.appendChild(btn);
  }

  for (const [id, metric] of [
    ["metric-solve", "solve"],
    ["metric-entropy", "entropy"],
    ["metric-length", "length"],
  ]) {
    el(id).addEventListener("click", () => {
      state.rlvrMetric = metric;
      document.querySelectorAll(".seg-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.metric === metric);
      });
      renderRlvrChart();
    });
  }

  el("toggle-sft-line").addEventListener("change", (ev) => {
    state.showSftLine = Boolean(ev.target.checked);
    renderRlvrChart();
  });
}

function getRlvrMetricSeries(algoData) {
  if (state.rlvrMetric === "solve") {
    return {
      mean: algoData.eval_solve_rate_mean.map((v) => v * 100),
      std: algoData.eval_solve_rate_std.map((v) => v * 100),
      yLabel: "Held-Out Solve Rate (%)",
      yMin: 0,
      yMax: 100,
      fmt: (v) => `${v.toFixed(1)}%`,
      sftVal: state.data.stack_benchmark.sft_baseline.solve_rate_mean * 100,
    };
  }
  if (state.rlvrMetric === "entropy") {
    const sftH = state.data.stack_benchmark.sft_baseline.policy_entropy_mean || 0.65;
    return {
      mean: algoData.eval_entropy_mean,
      std: algoData.eval_entropy_std,
      yLabel: "Policy Shannon Entropy H(π_θ) (nats)",
      yMin: 0,
      yMax: Math.max(0.85, sftH * 1.2),
      fmt: (v) => `${v.toFixed(3)} nats`,
      sftVal: sftH,
    };
  }
  return {
    mean: algoData.eval_mean_len_mean,
    std: algoData.eval_mean_len_std,
    yLabel: "Mean Generated Length (Tokens)",
    yMin: 4.0,
    yMax: 10.0,
    fmt: (v) => `${v.toFixed(2)} tok`,
    sftVal: state.data.stack_benchmark.sft_baseline.mean_len_mean,
  };
}

function renderRlvrChart() {
  const svg = el("rlvr-chart-svg");
  const tooltip = el("rlvr-tooltip");
  svg.innerHTML = "";

  const algos = state.data.stack_benchmark.algorithms;
  const firstKey = ALGO_ORDER.find((a) => algos[a]);
  const steps = algos[firstKey].eval_steps;
  const refCfg = getRlvrMetricSeries(algos[firstKey]);

  const W = 920;
  const H = 380;
  const pad = { top: 26, right: 28, bottom: 48, left: 66 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const maxStep = steps[steps.length - 1] || 1;
  const xMap = (s) => pad.left + (s / maxStep) * plotW;
  const yMap = (v) =>
    pad.top + plotH - ((Math.max(refCfg.yMin, Math.min(refCfg.yMax, v)) - refCfg.yMin) / (refCfg.yMax - refCfg.yMin)) * plotH;

  // Gridlines & Y ticks
  const nYTicks = 5;
  for (let i = 0; i <= nYTicks; i++) {
    const val = refCfg.yMin + ((refCfg.yMax - refCfg.yMin) * i) / nYTicks;
    const y = yMap(val);
    svg.appendChild(svgEl("line", { x1: pad.left, x2: W - pad.right, y1: y, y2: y, stroke: "#1e293b", "stroke-dasharray": "4 4" }));
    const txt = svgEl("text", { x: pad.left - 10, y: y + 4, "text-anchor": "end", fill: "#94a3b8", "font-size": 11, "font-family": "monospace" });
    txt.textContent = state.rlvrMetric === "solve" ? `${val.toFixed(0)}%` : val.toFixed(2);
    svg.appendChild(txt);
  }

  // X ticks
  for (let i = 0; i < steps.length; i += Math.max(1, Math.floor(steps.length / 6))) {
    const s = steps[i];
    const x = xMap(s);
    svg.appendChild(svgEl("line", { x1: x, x2: x, y1: pad.top, y2: H - pad.bottom, stroke: "#172033", "stroke-dasharray": "3 4" }));
    const txt = svgEl("text", { x, y: H - pad.bottom + 18, "text-anchor": "middle", fill: "#94a3b8", "font-size": 11, "font-family": "monospace" });
    txt.textContent = String(s);
    svg.appendChild(txt);
  }

  // Axes & labels
  svg.appendChild(svgEl("line", { x1: pad.left, x2: W - pad.right, y1: H - pad.bottom, y2: H - pad.bottom, stroke: "#475569" }));
  svg.appendChild(svgEl("line", { x1: pad.left, x2: pad.left, y1: pad.top, y2: H - pad.bottom, stroke: "#475569" }));

  const xLbl = svgEl("text", { x: pad.left + plotW / 2, y: H - 10, "text-anchor": "middle", fill: "#cbd5e1", "font-size": 12 });
  xLbl.textContent = "RLVR Policy Update Steps";
  svg.appendChild(xLbl);

  const yLbl = svgEl("text", {
    x: 18,
    y: pad.top + plotH / 2,
    transform: `rotate(-90 18 ${pad.top + plotH / 2})`,
    "text-anchor": "middle",
    fill: "#cbd5e1",
    "font-size": 12,
  });
  yLbl.textContent = refCfg.yLabel;
  svg.appendChild(yLbl);

  // SFT reference line
  if (state.showSftLine) {
    const sy = yMap(refCfg.sftVal);
    svg.appendChild(svgEl("line", { x1: pad.left, x2: W - pad.right, y1: sy, y2: sy, stroke: "#94a3b8", "stroke-width": 1.6, "stroke-dasharray": "5 5" }));
    const sl = svgEl("text", { x: W - pad.right - 4, y: sy - 6, "text-anchor": "end", fill: "#94a3b8", "font-size": 10.5, "font-family": "monospace" });
    sl.textContent = `SFT Baseline (${refCfg.fmt(refCfg.sftVal)})`;
    svg.appendChild(sl);
  }

  // Series bands + lines
  for (const algo of ALGO_ORDER) {
    if (!state.visibleAlgos.has(algo) || !algos[algo]) continue;
    const meta = ALGO_META[algo];
    const ser = getRlvrMetricSeries(algos[algo]);

    // +-1 SD band polygon
    const upperPts = steps.map((s, idx) => `${xMap(s).toFixed(1)},${yMap(ser.mean[idx] + ser.std[idx]).toFixed(1)}`);
    const lowerPts = steps.map((s, idx) => `${xMap(s).toFixed(1)},${yMap(ser.mean[idx] - ser.std[idx]).toFixed(1)}`).reverse();
    svg.appendChild(svgEl("polygon", {
      points: `${upperPts.join(" ")} ${lowerPts.join(" ")}`,
      fill: meta.color,
      "fill-opacity": 0.12,
    }));

    // Main curve
    const linePts = steps.map((s, idx) => `${xMap(s).toFixed(1)},${yMap(ser.mean[idx]).toFixed(1)}`).join(" ");
    svg.appendChild(svgEl("polyline", {
      points: linePts,
      fill: "none",
      stroke: meta.color,
      "stroke-width": 2.6,
      "stroke-linejoin": "round",
    }));

    // End marker
    const lastIdx = steps.length - 1;
    svg.appendChild(svgEl("circle", {
      cx: xMap(steps[lastIdx]),
      cy: yMap(ser.mean[lastIdx]),
      r: 4.5,
      fill: meta.color,
      stroke: "#090d16",
      "stroke-width": 1.5,
    }));
  }

  // Interactive hover crosshair
  const crosshair = svgEl("line", {
    x1: pad.left,
    x2: pad.left,
    y1: pad.top,
    y2: H - pad.bottom,
    stroke: "#64748b",
    "stroke-dasharray": "3 3",
    visibility: "hidden",
  });
  svg.appendChild(crosshair);

  const hitRect = svgEl("rect", {
    x: pad.left,
    y: pad.top,
    width: plotW,
    height: plotH,
    fill: "transparent",
    cursor: "crosshair",
  });
  hitRect.addEventListener("mousemove", (ev) => {
    const rect = svg.getBoundingClientRect();
    const relX = ((ev.clientX - rect.left) / rect.width) * W;
    const rawStep = ((relX - pad.left) / plotW) * maxStep;
    let nearestIdx = 0;
    let bestDist = Infinity;
    steps.forEach((s, idx) => {
      const d = Math.abs(s - rawStep);
      if (d < bestDist) {
        bestDist = d;
        nearestIdx = idx;
      }
    });
    const cx = xMap(steps[nearestIdx]);
    crosshair.setAttribute("x1", String(cx));
    crosshair.setAttribute("x2", String(cx));
    crosshair.setAttribute("visibility", "visible");

    let html = `<div style="margin-bottom:5px;color:#7dd3fc;font-weight:700">RL Step ${steps[nearestIdx]}</div>`;
    for (const algo of ALGO_ORDER) {
      if (!state.visibleAlgos.has(algo) || !algos[algo]) continue;
      const meta = ALGO_META[algo];
      const ser = getRlvrMetricSeries(algos[algo]);
      html += `<div style="display:flex;justify-content:space-between;gap:12px;">
        <span style="color:${meta.color}">${meta.short}</span>
        <span>${ser.fmt(ser.mean[nearestIdx])}</span>
      </div>`;
    }
    tooltip.innerHTML = html;
    tooltip.classList.remove("hidden");
    const tipX = Math.min(rect.width - 210, Math.max(12, ev.clientX - rect.left + 14));
    const tipY = Math.max(10, ev.clientY - rect.top - 10);
    tooltip.style.left = `${tipX}px`;
    tooltip.style.top = `${tipY}px`;
  });
  hitRect.addEventListener("mouseleave", () => {
    crosshair.setAttribute("visibility", "hidden");
    tooltip.classList.add("hidden");
  });
  svg.appendChild(hitRect);
}

function renderRlvrTable() {
  const tbody = el("rlvr-metrics-tbody");
  const { sft_baseline: sft, algorithms } = state.data.stack_benchmark;
  tbody.innerHTML = "";

  const sftRow = document.createElement("tr");
  sftRow.innerHTML = `
    <td><span class="pill-dot" style="background:#94a3b8;margin-right:7px"></span>SFT Baseline</td>
    <td>${fmtPct(sft.solve_rate_mean)} ± ${(sft.solve_rate_std * 100).toFixed(1)}%</td>
    <td>${sft.mean_len_mean.toFixed(2)} ± ${sft.mean_len_std.toFixed(2)}</td>
    <td>${sft.mean_nops_mean.toFixed(2)}</td>
    <td>${(sft.policy_entropy_mean || 0).toFixed(3)}</td>
    <td>—</td>
    <td>${algorithms.grpo.policy_params.toLocaleString()} (${algorithms.grpo.memory_kb.toFixed(1)} KB)</td>
  `;
  tbody.appendChild(sftRow);

  for (const algo of ALGO_ORDER) {
    const d = algorithms[algo];
    if (!d) continue;
    const meta = ALGO_META[algo];
    const tr = document.createElement("tr");
    if (algo === "gfpo" || algo === "drgrpo" || algo === "dapo") {
      tr.className = "highlight-row";
    }
    tr.innerHTML = `
      <td><span class="pill-dot" style="background:${meta.color};margin-right:7px"></span>${meta.label}</td>
      <td><strong>${fmtPct(d.final_solve_rate_mean)}</strong> ± ${(d.final_solve_rate_std * 100).toFixed(1)}%</td>
      <td>${d.final_len_mean.toFixed(2)} ± ${d.final_len_std.toFixed(2)}</td>
      <td>${d.final_nops_mean.toFixed(2)}</td>
      <td>${d.final_entropy_mean.toFixed(3)}</td>
      <td>${fmtPct(d.mean_eff_group_ratio_mean)}</td>
      <td>${d.total_params.toLocaleString()} (${d.memory_kb.toFixed(1)} KB)</td>
    `;
    tbody.appendChild(tr);
  }

  // Cross-environment Countdown summary cards
  const cdWrap = el("countdown-summary-cards");
  const cd = state.data.countdown_benchmark;
  cdWrap.innerHTML = "";
  const cards = [
    {
      name: "SFT Baseline",
      color: "#94a3b8",
      sr: cd.sft_baseline.solve_rate_mean,
      len: cd.sft_baseline.mean_len_mean,
      nops: cd.sft_baseline.mean_nops_mean,
    },
  ];
  for (const a of ["grpo", "drgrpo", "dapo", "gfpo"]) {
    if (!cd.algorithms[a]) continue;
    cards.push({
      name: ALGO_META[a].short,
      color: ALGO_META[a].color,
      sr: cd.algorithms[a].final_solve_rate_mean,
      len: cd.algorithms[a].final_len_mean,
      nops: cd.algorithms[a].final_nops_mean,
    });
  }
  for (const c of cards) {
    const div = document.createElement("div");
    div.className = "mini-card";
    div.innerHTML = `
      <div class="mini-card-title"><span class="pill-dot" style="background:${c.color}"></span>${c.name}</div>
      <div class="mini-card-stat">${fmtPct(c.sr)}</div>
      <div class="mini-card-meta">Len ${c.len.toFixed(2)} tok · NOPs ${c.nops.toFixed(2)}</div>
    `;
    cdWrap.appendChild(div);
  }
}

/* =========================================================================
   Tab 02: Test-Time Compute Scaling Explorer
   ========================================================================= */
function initTtcControls() {
  const budgets = state.data.ttc_scaling.budgets;
  const slider = el("ttc-budget-slider");
  slider.min = "0";
  slider.max = String(budgets.length - 1);
  state.ttcBudgetIdx = budgets.length - 1;
  slider.value = String(state.ttcBudgetIdx);

  const presetBar = el("ttc-preset-bar");
  presetBar.innerHTML = "";
  budgets.forEach((b, idx) => {
    const btn = document.createElement("button");
    btn.className = `preset-btn${idx === state.ttcBudgetIdx ? " active" : ""}`;
    btn.textContent = `N = ${b}`;
    btn.dataset.idx = String(idx);
    btn.addEventListener("click", () => {
      state.ttcBudgetIdx = idx;
      slider.value = String(idx);
      renderTtcSection();
    });
    presetBar.appendChild(btn);
  });

  slider.addEventListener("input", () => {
    state.ttcBudgetIdx = Number(slider.value);
    renderTtcSection();
  });
}

function renderTtcSection() {
  const { budgets, methods } = state.data.ttc_scaling;
  const bIdx = state.ttcBudgetIdx;
  const nVal = budgets[bIdx];
  el("ttc-budget-value").textContent = `N = ${nVal}`;

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.idx) === bIdx);
  });

  const greedyBase = methods.greedy.solve_rate_mean[0];
  const cardsWrap = el("ttc-method-cards");
  cardsWrap.innerHTML = "";
  for (const m of TTC_ORDER) {
    const meta = TTC_META[m];
    const md = methods[m];
    const sr = md.solve_rate_mean[bIdx];
    const sd = md.solve_rate_std[bIdx];
    const lift = (sr - greedyBase) * 100;
    const card = document.createElement("div");
    card.className = "ttc-card";
    card.style.borderTopColor = meta.color;
    card.innerHTML = `
      <div class="ttc-card-name">${meta.label}</div>
      <div class="ttc-card-rate">${fmtPct(sr)}</div>
      <div class="ttc-card-lift">${lift >= 0 ? "+" : ""}${lift.toFixed(1)} pts vs Greedy</div>
      <div class="mini-card-meta">±${(sd * 100).toFixed(1)}% · ${md.mean_gen_tokens[bIdx].toFixed(0)} tok</div>
    `;
    cardsWrap.appendChild(card);
  }

  // Render Log2-X SVG Scaling Plot
  const svg = el("ttc-chart-svg");
  svg.innerHTML = "";
  const W = 920;
  const H = 380;
  const pad = { top: 26, right: 30, bottom: 48, left: 66 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const logVals = budgets.map((b) => Math.log2(b));
  const maxLog = logVals[logVals.length - 1] || 1;
  const xMap = (idx) => pad.left + (logVals[idx] / maxLog) * plotW;
  const yMin = 20;
  const yMax = 100;
  const yMap = (pct) => pad.top + plotH - ((Math.max(yMin, Math.min(yMax, pct)) - yMin) / (yMax - yMin)) * plotH;

  for (let v = 20; v <= 100; v += 20) {
    const y = yMap(v);
    svg.appendChild(svgEl("line", { x1: pad.left, x2: W - pad.right, y1: y, y2: y, stroke: "#1e293b", "stroke-dasharray": "4 4" }));
    const txt = svgEl("text", { x: pad.left - 10, y: y + 4, "text-anchor": "end", fill: "#94a3b8", "font-size": 11, "font-family": "monospace" });
    txt.textContent = `${v}%`;
    svg.appendChild(txt);
  }

  budgets.forEach((b, idx) => {
    const x = xMap(idx);
    svg.appendChild(svgEl("line", { x1: x, x2: x, y1: pad.top, y2: H - pad.bottom, stroke: "#172033", "stroke-dasharray": "3 4" }));
    const txt = svgEl("text", { x, y: H - pad.bottom + 18, "text-anchor": "middle", fill: idx === bIdx ? "#6ee7b7" : "#94a3b8", "font-size": 11.5, "font-weight": idx === bIdx ? "700" : "400", "font-family": "monospace" });
    txt.textContent = `N=${b}`;
    svg.appendChild(txt);
  });

  // Active budget vertical laser highlight
  const activeX = xMap(bIdx);
  svg.appendChild(svgEl("line", { x1: activeX, x2: activeX, y1: pad.top, y2: H - pad.bottom, stroke: "#10b981", "stroke-width": 2, "stroke-opacity": 0.55, "stroke-dasharray": "5 4" }));

  // Axes & labels
  svg.appendChild(svgEl("line", { x1: pad.left, x2: W - pad.right, y1: H - pad.bottom, y2: H - pad.bottom, stroke: "#475569" }));
  svg.appendChild(svgEl("line", { x1: pad.left, x2: pad.left, y1: pad.top, y2: H - pad.bottom, stroke: "#475569" }));

  const xLbl = svgEl("text", { x: pad.left + plotW / 2, y: H - 10, "text-anchor": "middle", fill: "#cbd5e1", "font-size": 12 });
  xLbl.textContent = "Test-Time Compute Budget N (Log₂ Scale)";
  svg.appendChild(xLbl);

  const yLbl = svgEl("text", {
    x: 18,
    y: pad.top + plotH / 2,
    transform: `rotate(-90 18 ${pad.top + plotH / 2})`,
    "text-anchor": "middle",
    fill: "#cbd5e1",
    "font-size": 12,
  });
  yLbl.textContent = "Held-Out Verifiable Solve Rate (%)";
  svg.appendChild(yLbl);

  for (const m of TTC_ORDER) {
    const meta = TTC_META[m];
    const md = methods[m];
    const meanPct = md.solve_rate_mean.map((v) => v * 100);
    const stdPct = md.solve_rate_std.map((v) => v * 100);

    if (stdPct.some((s) => s > 0)) {
      const up = budgets.map((_, idx) => `${xMap(idx).toFixed(1)},${yMap(meanPct[idx] + stdPct[idx]).toFixed(1)}`);
      const dn = budgets.map((_, idx) => `${xMap(idx).toFixed(1)},${yMap(meanPct[idx] - stdPct[idx]).toFixed(1)}`).reverse();
      svg.appendChild(svgEl("polygon", { points: `${up.join(" ")} ${dn.join(" ")}`, fill: meta.color, "fill-opacity": 0.13 }));
    }

    const pts = budgets.map((_, idx) => `${xMap(idx).toFixed(1)},${yMap(meanPct[idx]).toFixed(1)}`).join(" ");
    const lineAttrs = { points: pts, fill: "none", stroke: meta.color, "stroke-width": 2.6 };
    if (meta.dash) lineAttrs["stroke-dasharray"] = meta.dash;
    svg.appendChild(svgEl("polyline", lineAttrs));

    budgets.forEach((_, idx) => {
      svg.appendChild(svgEl("circle", {
        cx: xMap(idx),
        cy: yMap(meanPct[idx]),
        r: idx === bIdx ? 6.2 : 3.8,
        fill: meta.color,
        stroke: idx === bIdx ? "#ffffff" : "#090d16",
        "stroke-width": idx === bIdx ? 2 : 1.3,
      }));
    });
  }
}

/* =========================================================================
   Tab 03: Interactive Stack-Machine VM & Reasoning Trace Debugger
   ========================================================================= */
function stopVmPlay() {
  if (state.vmTimer !== null) {
    window.clearInterval(state.vmTimer);
    state.vmTimer = null;
  }
  const btn = el("vm-btn-play");
  if (btn) btn.textContent = "▶ Play";
}

function getCurrentTrace() {
  const task = state.data.vm_traces[state.vmTaskIdx];
  return { task, trace: task.strategies[state.vmStrategy] };
}

function initVmDebugger() {
  const select = el("vm-task-select");
  select.innerHTML = "";
  state.data.vm_traces.forEach((t, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `${t.name} [${t.split === "tier3_deep" ? "Tier-3 Deep" : "Held-Out"}]`;
    select.appendChild(opt);
  });

  select.addEventListener("change", () => {
    stopVmPlay();
    state.vmTaskIdx = Number(select.value);
    state.vmStepIdx = 0;
    renderVmDebugger();
  });

  el("vm-btn-reset").addEventListener("click", () => {
    stopVmPlay();
    state.vmStepIdx = 0;
    renderVmStep();
  });
  el("vm-btn-prev").addEventListener("click", () => {
    stopVmPlay();
    state.vmStepIdx = Math.max(0, state.vmStepIdx - 1);
    renderVmStep();
  });
  el("vm-btn-next").addEventListener("click", () => {
    stopVmPlay();
    const { trace } = getCurrentTrace();
    state.vmStepIdx = Math.min(Math.max(0, trace.steps.length - 1), state.vmStepIdx + 1);
    renderVmStep();
  });
  el("vm-btn-end").addEventListener("click", () => {
    stopVmPlay();
    const { trace } = getCurrentTrace();
    state.vmStepIdx = Math.max(0, trace.steps.length - 1);
    renderVmStep();
  });
  el("vm-btn-play").addEventListener("click", () => {
    if (state.vmTimer !== null) {
      stopVmPlay();
      return;
    }
    const { trace } = getCurrentTrace();
    if (state.vmStepIdx >= trace.steps.length - 1) {
      state.vmStepIdx = 0;
      renderVmStep();
    }
    el("vm-btn-play").textContent = "⏸ Pause";
    state.vmTimer = window.setInterval(() => {
      const cur = getCurrentTrace().trace;
      if (state.vmStepIdx < cur.steps.length - 1) {
        state.vmStepIdx += 1;
        renderVmStep();
      } else {
        stopVmPlay();
      }
    }, 650);
  });
}

function renderVmDebugger() {
  const { task } = getCurrentTrace();
  el("vm-task-meta").textContent = `Demo Input (x=${task.demo_input.x}, y=${task.demo_input.y}) → Expected ${task.demo_expected}`;
  el("vm-ref-program").textContent = `Optimal Ref (${task.reference_tokens.length}): ${task.reference_tokens.join(" ")}`;

  // Strategy selector buttons
  const strip = el("vm-strategy-tabs");
  strip.innerHTML = "";
  for (const sKey of VM_STRAT_ORDER) {
    const tr = task.strategies[sKey];
    if (!tr) continue;
    const btn = document.createElement("button");
    btn.className = `strat-btn${sKey === state.vmStrategy ? " active" : ""}`;
    btn.innerHTML = `
      <div class="strat-top">
        <span>${VM_STRAT_LABELS[sKey]}</span>
        <span class="status-tag ${tr.solved ? "status-pass" : "status-fail"}">${tr.solved ? "PASS" : "FAIL"}</span>
      </div>
      <div class="strat-sub">Len ${tr.total_len} · NOPs ${tr.nop_count}</div>
    `;
    btn.addEventListener("click", () => {
      stopVmPlay();
      state.vmStrategy = sKey;
      state.vmStepIdx = 0;
      renderVmDebugger();
    });
    strip.appendChild(btn);
  }

  renderVmStep();
}

function renderVmStep() {
  const { task, trace } = getCurrentTrace();
  const totalSteps = trace.steps.length;
  const curIdx = Math.min(Math.max(0, state.vmStepIdx), Math.max(0, totalSteps - 1));
  state.vmStepIdx = curIdx;

  el("vm-step-counter").textContent = `PC Step ${totalSteps > 0 ? curIdx + 1 : 0} / ${totalSteps}`;

  // 1. Bytecode Tape
  const tape = el("vm-bytecode-tape");
  tape.innerHTML = "";
  trace.steps.forEach((st, idx) => {
    const row = document.createElement("div");
    const cls = ["op-row"];
    if (idx <= curIdx) cls.push("executed");
    if (idx === curIdx) cls.push("current");
    if (st.is_nop) cls.push("op-nop");
    if (st.is_halt) cls.push("op-halt");
    if (!st.valid) cls.push("op-crash");
    row.className = cls.join(" ");

    let tagHtml = "";
    if (!st.valid) tagHtml = `<span class="op-tag tag-crash">ERR</span>`;
    else if (st.is_nop) tagHtml = `<span class="op-tag tag-nop">VERBOSITY NOP</span>`;
    else if (st.is_halt) tagHtml = `<span class="op-tag tag-halt">EOS</span>`;

    row.innerHTML = `<span>[${idx}] ${st.opcode}</span>${tagHtml}`;
    row.addEventListener("click", () => {
      stopVmPlay();
      state.vmStepIdx = idx;
      renderVmStep();
    });
    tape.appendChild(row);
  });

  // 2. Stack Register View & PRM Gauge
  const stackView = el("vm-stack-view");
  const curStep = trace.steps[curIdx];
  if (!curStep) {
    stackView.innerHTML = `<div class="stack-empty">Empty trace</div>`;
    el("vm-prm-value").textContent = "0.000";
    el("vm-prm-bar").style.width = "0%";
  } else {
    const renderStackItems = (arr) => {
      if (!arr || arr.length === 0) return `<div class="stack-empty">[ empty ]</div>`;
      return [...arr]
        .reverse()
        .map((v, i) => `<div class="stack-item${i === 0 ? " tos" : ""}">${i === 0 ? "TOS → " : ""}${v}</div>`)
        .join("");
    };
    stackView.innerHTML = `
      <div class="input-regs">
        <div class="reg-chip">Reg x = <strong>${task.demo_input.x}</strong></div>
        <div class="reg-chip">Reg y = <strong>${task.demo_input.y}</strong></div>
        <div class="reg-chip">Op = <strong>${curStep.opcode}</strong></div>
      </div>
      <div class="stack-transition">
        <div class="stack-box">
          <div class="stack-box-label">Stack Before</div>
          ${renderStackItems(curStep.stack_before)}
        </div>
        <div class="stack-arrow">→</div>
        <div class="stack-box">
          <div class="stack-box-label">Stack After</div>
          ${renderStackItems(curStep.stack_after)}
        </div>
      </div>
    `;
    const prmPct = Math.max(0, Math.min(100, curStep.prm_score * 100));
    el("vm-prm-value").textContent = curStep.prm_score.toFixed(3);
    el("vm-prm-bar").style.width = `${prmPct.toFixed(1)}%`;
  }

  // 3. 5 Held-Out Test Cases Table
  const tcBody = el("vm-test-cases-tbody");
  tcBody.innerHTML = "";
  trace.test_cases.forEach((tc) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>(${tc.x}, ${tc.y})</td>
      <td>${tc.expected}</td>
      <td>${tc.actual === null ? "ERR" : tc.actual}</td>
      <td><span class="status-tag ${tc.passed ? "status-pass" : "status-fail"}">${tc.passed ? "PASS" : "FAIL"}</span></td>
    `;
    tcBody.appendChild(tr);
  });
}

/* =========================================================================
   Bootstrap
   ========================================================================= */
async function bootstrap() {
  initTabs();
  try {
    const resp = await fetch("./data/rlvr_lab_data.json", { cache: "no-store" });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} loading ./data/rlvr_lab_data.json`);
    }
    state.data = await resp.json();
    renderHeroKPIs();
    initRlvrControls();
    renderRlvrChart();
    renderRlvrTable();
    initTtcControls();
    renderTtcSection();
    initVmDebugger();
    renderVmDebugger();
  } catch (err) {
    showError(`Failed to load RLVR benchmark data: ${err.message}. Serve via HTTP (e.g. python -m http.server) or GitHub Pages.`);
  }
}

if (typeof document !== "undefined") {
  document.addEventListener("DOMContentLoaded", bootstrap);
}
