/* 工件三分类复判台前端：无外部依赖，500ms 轮询 /api/state 全量渲染动态区。 */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const ROUTE_ORDER = ["c1", "c2", "c3"];
const STATE_LABEL = {
  queued: "排队等待名额",
  running: "推理中（占用名额）",
  done: "推理完成",
  error: "推理故障退出",
  cancelled: "已取消 · 未派发",
};

let META = null;          // /api/meta
let clockOffset = 0;      // 浏览器时钟 - 服务器时钟（秒）
let lastState = null;
let configInputsTouched = false;

/* ---------------------------------------------------------- 时间格式化 */

function pad(n, len = 2) { return String(n).padStart(len, "0"); }

function fmtClock(ts, withMs = true) {
  if (ts === null || ts === undefined) return "—";
  const d = new Date(ts * 1000);
  const base = `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  return withMs ? `${base}.${pad(d.getMilliseconds(), 3)}` : base;
}

function fmtDuration(ms) {
  if (ms === null || ms === undefined) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

function serverNow() { return Date.now() / 1000 - clockOffset; }

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

/* ---------------------------------------------------------- 初始化表单 */

function buildFeatureForm() {
  const wrap = $("#feature-form");
  wrap.innerHTML = META.features.map((f, i) => `
    <div class="field">
      <label for="feat-${i}">${esc(f.name)} <span class="unit">(${esc(f.unit)})</span></label>
      <input id="feat-${i}" data-index="${i}" type="number"
             min="${f.min}" max="${f.max}" step="${f.step}" value="${f.default}">
    </div>`).join("");

  const presetRow = $("#preset-row");
  presetRow.innerHTML = Object.keys(META.presets).map((key) => `
    <button type="button" class="preset-btn" data-preset="${key}"
      title="${esc(META.preset_labels[key] || key)}">${esc(META.preset_labels[key] || key).split("（")[0]}</button>
  `).join("");
  $$(".preset-btn", presetRow).forEach((btn) => {
    btn.addEventListener("click", () => fillFeatures(META.presets[btn.dataset.preset]));
  });
}

function fillFeatures(values) {
  values.forEach((v, i) => { const el = $(`#feat-${i}`); if (el) el.value = v; });
}

function readFeatures() {
  return META.features.map((_, i) => {
    const el = $(`#feat-${i}`);
    const v = parseFloat(el.value);
    if (!Number.isFinite(v)) throw new Error(`第 ${i + 1} 项特征不是有效数字`);
    return v;
  });
}

function buildRouteConfig(state) {
  const wrap = $("#route-config");
  wrap.innerHTML = ROUTE_ORDER.map((rid) => {
    const m = state.routes[rid].meta;
    const cfg = state.routes[rid].config;
    return `
    <div class="route-row" data-route="${rid}">
      <div class="route-row-head">
        <span class="route-row-name">${esc(m.name)}</span>
      </div>
      <div class="route-row-tag">${esc(m.tag)}</div>
      <div class="route-controls">
        <label>推理延时（秒）
          <input id="delay-${rid}" type="number" min="0" max="120" step="0.05" value="${cfg.delay_sec}">
        </label>
        <label>故障注入
          <select id="fault-${rid}">
            <option value="none"${cfg.fault === "none" ? " selected" : ""}>正常推理</option>
            <option value="error"${cfg.fault === "error" ? " selected" : ""}>模拟故障</option>
          </select>
        </label>
      </div>
    </div>`;
  }).join("");
  $$("#route-config input, #route-config select").forEach((el) => {
    el.addEventListener("input", () => { configInputsTouched = true; });
    el.addEventListener("change", () => { configInputsTouched = true; });
  });
}

function readRouteConfig() {
  const out = {};
  ROUTE_ORDER.forEach((rid) => {
    const delay = parseFloat($(`#delay-${rid}`).value);
    if (!Number.isFinite(delay) || delay < 0 || delay > 120) {
      throw new Error(`${rid.toUpperCase()} 延时需在 0~120 秒之间`);
    }
    out[rid] = { delay_sec: delay, fault: $(`#fault-${rid}`).value };
  });
  return out;
}

function syncConfigInputs(state) {
  if (configInputsTouched) return; // 用户正在手改，不用轮询值覆盖
  ROUTE_ORDER.forEach((rid) => {
    const cfg = state.routes[rid].config;
    const dEl = $(`#delay-${rid}`);
    const fEl = $(`#fault-${rid}`);
    if (dEl && document.activeElement !== dEl) dEl.value = cfg.delay_sec;
    if (fEl && document.activeElement !== fEl) fEl.value = cfg.fault;
  });
}

function buildModels(state) {
  $("#models").innerHTML = ROUTE_ORDER.map((rid) => {
    const m = state.routes[rid].model;
    return `
    <details>
      <summary>${esc(m.name)} · bias=${m.bias}</summary>
      <div class="model-body">
        <div class="formula">${esc(m.formula)}</div>
        <table class="weight-table">
          <thead><tr><th>特征</th><th>w</th><th>scale</th></tr></thead>
          <tbody>
            ${m.weights.map((w) => `<tr><td>${esc(w.name)}</td><td>${w.w.toFixed(2)}</td><td>${w.scale}</td></tr>`).join("")}
          </tbody>
        </table>
      </div>
    </details>`;
  }).join("");
}

/* ---------------------------------------------------------- API 动作 */

async function api(path, payload) {
  const opts = payload === undefined
    ? { method: "GET" }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) };
  const resp = await fetch(path, opts);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
  return data;
}

function showMsg(text, kind = "") {
  const el = $("#submit-msg");
  el.textContent = text;
  el.className = `form-msg ${kind}`;
}

async function submitCurrent() {
  const btn = $("#btn-submit");
  try {
    const features = readFeatures();
    const deadline = parseFloat($("#deadline").value);
    if (!Number.isFinite(deadline) || deadline < 0.2 || deadline > 3600) {
      throw new Error("判定时限需在 0.2~3600 秒之间");
    }
    btn.disabled = true;
    showMsg("正在提交…", "");
    const job = await api("/api/jobs", { features, deadline_sec: deadline });
    showMsg(`已收件 ${job.id}，时限 ${deadline}s，三路任务已入全局队列`, "ok");
    await refresh();
    return job;
  } catch (err) {
    showMsg("提交失败：" + err.message, "error");
    return null;
  } finally {
    btn.disabled = false;
  }
}

async function applyConfig() {
  try {
    const routes = readRouteConfig();
    await api("/api/routes/config", { routes });
    configInputsTouched = false;
    showMsg("路线设置已应用", "ok");
    await refresh();
  } catch (err) {
    showMsg("设置失败：" + err.message, "error");
  }
}

async function setScenarioConfig(routes) {
  await api("/api/routes/config", { routes });
  configInputsTouched = false;
  await refresh();
  ROUTE_ORDER.forEach((rid) => {
    $(`#delay-${rid}`).value = routes[rid].delay_sec;
    $(`#fault-${rid}`).value = routes[rid].fault;
  });
}

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const SCENARIOS = {
  // 两票判件：全部低延时，清晰合格样三路一致
  async two() {
    await setScenarioConfig({
      c1: { delay_sec: 0.1, fault: "none" },
      c2: { delay_sec: 0.1, fault: "none" },
      c3: { delay_sec: 0.1, fault: "none" },
    });
    fillFeatures(META.presets.clear_pass);
    $("#deadline").value = 5;
    await submitCurrent();
  },
  // 两件争用：两路名额被第一件的三路任务占住，第二件排队
  async contend() {
    const cfg = { c1: { delay_sec: 1.5, fault: "none" }, c2: { delay_sec: 1.5, fault: "none" },
                  c3: { delay_sec: 1.5, fault: "none" } };
    await setScenarioConfig(cfg);
    fillFeatures(META.presets.clear_pass);
    $("#deadline").value = 10;
    await submitCurrent();
    await wait(150);
    await submitCurrent();
  },
  // 超时未退出：C1/C2 快但分歧，C3 延时 4s；时限 1s 到期转人工，C3 仍占名额
  async timeout() {
    await setScenarioConfig({
      c1: { delay_sec: 0.15, fault: "none" },
      c2: { delay_sec: 0.15, fault: "none" },
      c3: { delay_sec: 4.0, fault: "none" },
    });
    fillFeatures(META.presets.split);
    $("#deadline").value = 1;
    await submitCurrent();
  },
  // 迟到票：C1/C2 快速一致判不合格并回报，C3 慢 3s 且结论相反，到达后只记迟到
  async late() {
    await setScenarioConfig({
      c1: { delay_sec: 0.1, fault: "none" },
      c2: { delay_sec: 0.15, fault: "none" },
      c3: { delay_sec: 3.0, fault: "none" },
    });
    fillFeatures(META.presets.late_disagree);
    $("#deadline").value = 10;
    await submitCurrent();
  },
};

/* ---------------------------------------------------------- 渲染：名额条 */

function renderSlots(state) {
  $("#slot-summary").textContent =
    `占用 ${state.active_count}/${state.slot_count} · 队列等待 ${state.queue_depth}`;
  const lanes = [0, 1].map((i) => {
    const act = state.active[i];
    if (!act) {
      return `<div class="slot-lane">
        <div class="slot-idx">${i + 1}</div>
        <div class="slot-body"><div class="slot-idle">名额空闲</div>
        <div class="slot-sub">可立即接收一路推理</div></div></div>`;
    }
    const elapsed = Math.max(0, serverNow() - act.started_at);
    return `<div class="slot-lane busy">
      <div class="slot-idx">${i + 1}</div>
      <div class="slot-body">
        <div class="slot-title"><span class="pulse-dot"></span>${esc(act.job_id)} · ${act.route_id.toUpperCase()}</div>
        <div class="slot-sub">开始 ${fmtClock(act.started_at)} · 已占用 ${elapsed.toFixed(2)}s</div>
      </div></div>`;
  });
  $("#slots-inner").innerHTML = lanes.join("");
}

/* ---------------------------------------------------------- 渲染：回报顺序 */

function renderReports(state) {
  $("#report-count").textContent = `${state.reports.length} 次`;
  const ol = $("#reports");
  if (!state.reports.length) {
    ol.innerHTML = `<li class="empty-li">还没有产生回报<br>两票一致后将按先后编号显示</li>`;
    return;
  }
  ol.innerHTML = state.reports.map((r) => `
    <li class="report-item">
      <div class="report-seq">${r.seq}</div>
      <div class="report-main">
        <div class="r-job">${esc(r.job_id)} · 第 ${r.seq} 号回报</div>
        <div class="r-sub">${fmtClock(r.at)} · 一致票 ${r.consensus_routes.map((x) => x.toUpperCase()).join("+")}</div>
      </div>
      <span class="report-result ${r.result_label === 1 ? "pass" : "fail"}">${esc(r.result_name)}</span>
    </li>`).join("");
}

/* ---------------------------------------------------------- 渲染：事件流 */

function renderEvents(state) {
  $("#events").innerHTML = state.events.map((e) => `
    <div class="event-line kind-${esc(e.kind)}">
      <span class="event-time">${fmtClock(e.t, false)}</span>
      <span class="event-dot ${esc(e.kind)}"></span>
      <span class="event-text">${esc(e.text)}</span>
    </div>`).join("") || `<div class="empty">等待事件…</div>`;
}

/* ---------------------------------------------------------- 渲染：工件卡片 */

function statusBadge(job) {
  if (job.status === "reported") {
    return `<span class="badge reported">✔ 已回报</span>
      <span class="badge result-${job.result_label === 1 ? "pass" : "fail"}">结论：${esc(job.result_name)}</span>
      <span class="badge seq">回报 #${job.report_seq}</span>`;
  }
  if (job.status === "manual") {
    return `<span class="badge manual">⚠ 待人工复检</span>`;
  }
  return `<span class="badge pending"><span class="pulse-dot" style="background:var(--run)"></span>复判进行中</span>`;
}

function countdownChip(job) {
  if (job.status !== "pending") {
    if (job.status === "reported") return `<span class="countdown safe">用时 ${((job.reported_at - job.received_at) * 1000).toFixed(0)} ms</span>`;
    return `<span class="countdown dead">时限 ${job.limit_sec}s 已到</span>`;
  }
  const remain = job.deadline_at - serverNow();
  if (remain > 2) return `<span class="countdown safe">剩余 ${remain.toFixed(1)}s</span>`;
  if (remain > 0) return `<span class="countdown hot">剩余 ${remain.toFixed(1)}s</span>`;
  return `<span class="countdown dead">已到期 · 等待巡检</span>`;
}

function ganttHtml(job) {
  const now = serverNow();
  const ends = ROUTE_ORDER.map((r) => job.votes[r].ended_at).filter((t) => t != null);
  const starts = ROUTE_ORDER.map((r) => job.votes[r].started_at).filter((t) => t != null);
  const terminalAt = job.reported_at || job.manual_at;
  const refEnd = Math.max(job.deadline_at, now, ...ends, ...starts, terminalAt || 0);
  const span = Math.max(refEnd - job.received_at, 0.001);
  const pct = (t) => Math.min(100, Math.max(0, ((t - job.received_at) / span) * 100));

  const rows = ROUTE_ORDER.map((rid) => {
    const v = job.votes[rid];
    let bar = "";
    if (v.started_at != null) {
      const end = v.ended_at != null ? v.ended_at : now;
      const left = pct(v.started_at);
      const width = Math.max(0.6, pct(end) - left);
      bar = `<div class="gantt-bar ${v.status}" style="left:${left}%;width:${width}%"
              title="${rid} ${STATE_LABEL[v.status] || v.status}"></div>`;
    } else if (v.cancelled_at != null) {
      const left = pct(v.cancelled_at);
      bar = `<div class="gantt-bar cancelled" style="left:${left}%;width:2%" title="未派发已取消"></div>`;
    }
    return `<div class="gantt-row">
      <span class="gantt-label">${rid.toUpperCase()}</span>
      <div class="gantt-track">${bar}</div></div>`;
  }).join("");

  const deadlineMarker = `<div class="gantt-marker deadline" style="left:${pct(job.deadline_at)}%" title="判定时限"></div>`;
  const terminalMarker = terminalAt
    ? `<div class="gantt-marker terminal" style="left:${pct(terminalAt)}%" title="终态时刻"></div>` : "";

  return `<div class="gantt">
    ${rows}
    <div class="gantt-row" style="grid-template-columns:46px 1fr">
      <span class="gantt-label"></span>
      <div class="gantt-track" style="overflow:visible">${deadlineMarker}${terminalMarker}</div>
    </div>
    <div class="gantt-axis"><span>收件 0s</span><span>窗口 ${span.toFixed(2)}s（橙线=时限，黑线=终态）</span></div>
  </div>`;
}

function voteRow(job, rid) {
  const v = job.votes[rid];
  const meta = META.route_meta[rid] || { name: rid.toUpperCase() };
  const consensus = job.status === "reported" && job.consensus_routes.includes(rid);
  let voteCell = "—";
  if (v.status === "done") {
    voteCell = `<span class="vote-label ${v.label === 1 ? "pass" : "fail"}">${esc(v.label_name)}</span>
      <span class="vote-sub" style="color:var(--ink-3);font-family:var(--mono);font-size:11px"> p=${Number(v.probability).toFixed(3)}</span>`;
  } else if (v.status === "error") {
    voteCell = `<span class="err-text">${esc(v.error || "推理故障")}</span>`;
  } else if (v.status === "cancelled") {
    voteCell = `<span style="color:var(--cancel)">未运行，已取消派发</span>`;
  } else if (v.status === "running") {
    voteCell = `<span style="color:var(--run);font-weight:700">NumPy 推理中…</span>`;
  } else {
    voteCell = `<span style="color:var(--queue)">在全局队列中等待名额</span>`;
  }
  const lateTag = v.late ? `<span class="late-tag">迟到票 · 不计结果</span>` : "";
  const times = v.started_at != null
    ? `${fmtClock(v.started_at)} → ${fmtClock(v.ended_at)}<br><span style="color:var(--ink-3)">耗时 ${fmtDuration(v.duration_ms)}</span>`
    : (v.cancelled_at != null ? `取消于 ${fmtClock(v.cancelled_at)}` : "—");
  return `<tr class="${consensus ? "consensus" : ""}">
    <td><span class="vote-route">${esc(meta.name)}</span>${consensus ? ' <span class="badge result-pass" style="padding:1px 7px;font-size:10.5px">一致票</span>' : ""}${lateTag}</td>
    <td><span class="vote-state ${v.status}">${STATE_LABEL[v.status] || v.status}</span></td>
    <td class="vote-times">${times}</td>
    <td>${voteCell}</td>
  </tr>`;
}

function jobCard(job) {
  let conclusion = "";
  if (job.status === "reported") {
    conclusion = `<div class="job-conclusion reported">
      ✅ 两票一致，已立即回报（第 ${job.report_seq} 号）：结论 <b>${esc(job.result_name)}</b>
      （一致路线 ${job.consensus_routes.map((r) => r.toUpperCase()).join("、")}）
      ｜回报时刻 ${fmtClock(job.reported_at)}，收件后 ${((job.reported_at - job.received_at) * 1000).toFixed(0)} ms
      ｜之后到达的票一律为迟到票，不能改结果
    </div>`;
  } else if (job.status === "manual") {
    conclusion = `<div class="job-conclusion manual">
      ⚠ 时限 ${job.limit_sec}s 自收件 ${fmtClock(job.received_at)} 起算，已于 ${fmtClock(job.manual_at)} 到期，
      标记为<b>待人工复检</b>。原因：${esc(job.manual_reason || "未凑齐两票一致")}
    </div>`;
  } else {
    conclusion = `<div class="job-conclusion" style="background:#f4f7fd;color:var(--brand);border:1px solid #d6e2f5">
      ⏳ 等待两票一致；时限截止 ${fmtClock(job.deadline_at)}。到期未凑齐将自动转待人工复检。
    </div>`;
  }
  return `
  <article class="job-card is-${job.status}" data-job="${esc(job.id)}">
    <div class="job-head">
      <div>
        <div class="job-id">${esc(job.id)}</div>
        <div class="job-meta">收件 ${fmtClock(job.received_at)} ｜ 时限 ${job.limit_sec}s ｜ 截止 ${fmtClock(job.deadline_at)}</div>
      </div>
      <div class="job-badges">${countdownChip(job)}${statusBadge(job)}</div>
    </div>
    <div class="job-body">
      ${ganttHtml(job)}
      <table class="vote-table">
        <thead><tr><th>分类器路线</th><th>状态</th><th>推理起止 / 耗时</th><th>NumPy 判定</th></tr></thead>
        <tbody>${ROUTE_ORDER.map((r) => voteRow(job, r)).join("")}</tbody>
      </table>
      ${conclusion}
      <div class="job-features">特征向量 = [${job.features.map((x) => Number(x).toFixed(2)).join(", ")}]</div>
    </div>
  </article>`;
}

function renderJobs(state) {
  $("#job-count").textContent = `${state.jobs.length} 件`;
  const wrap = $("#jobs");
  if (!state.jobs.length) {
    wrap.innerHTML = `<div class="empty">尚无工件提交。在左侧填入特征（或选预置样本）后点击「提交复判」。</div>`;
    return;
  }
  wrap.innerHTML = state.jobs.map(jobCard).join("");
}

function renderClock() {
  $("#clock").textContent = fmtClock(Date.now() / 1000);
}

function render(state) {
  lastState = state;
  clockOffset = Date.now() / 1000 - state.server_time;
  syncConfigInputs(state);
  renderSlots(state);
  renderReports(state);
  renderEvents(state);
  renderJobs(state);
  renderClock();
}

async function refresh() {
  try {
    const state = await api("/api/state");
    $("#conn").textContent = "轮询正常";
    $("#conn").className = "conn ok";
    render(state);
  } catch (err) {
    $("#conn").textContent = "连接断开";
    $("#conn").className = "conn bad";
  }
}

/* ---------------------------------------------------------- 启动与绑定 */

async function boot() {
  try {
    META = await api("/api/meta");
  } catch (err) {
    $("#feature-form").innerHTML = `<div class="empty">无法加载元数据：${esc(err.message)}</div>`;
    return;
  }
  buildFeatureForm();
  await refresh();                 // 首帧渲染名额 / 工件 / 事件（此时配置输入框尚未构建）
  buildRouteConfig(lastState);     // 用快照中的真实路线配置构建设置区
  buildModels(lastState);
  bindStaticActions();
  setInterval(refresh, 500);
  setInterval(renderClock, 250);
}

function bindStaticActions() {
  $("#btn-submit").addEventListener("click", submitCurrent);
  $("#btn-apply-config").addEventListener("click", applyConfig);
  $("#btn-reset").addEventListener("click", async () => {
    if (!confirm("清空当前所有工件记录与事件流？（正在运行的推理仍会实际退出后释放名额）")) return;
    await api("/api/reset", {});
    showMsg("记录已清空", "ok");
    await refresh();
  });
  $$(".btn.scn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const fn = SCENARIOS[btn.dataset.scn];
      if (!fn) return;
      btn.disabled = true;
      showMsg(`正在执行场景：${btn.textContent}…`, "");
      try { await fn(); } catch (err) { showMsg("场景执行失败：" + err.message, "error"); }
      finally { btn.disabled = false; }
    });
  });
}

boot();
