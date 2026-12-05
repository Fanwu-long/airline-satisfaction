"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const MAX_FILE_BYTES = 5 * 1024 * 1024;
  const statusNames = {
    auto_routed: "模型已发出", review_queued: "待人复核", pending: "名额不足",
    reviewed: "人工已确定", unable: "无法判断"
  };
  const reasonNames = {
    confidence: "达到阈值", uncertain: "分数低于阈值", ambiguous_top_tie: "最高分并列",
    random_audit: "随机抽检（同样占用复核容量）"
  };
  const eventNames = {
    batch_created: "创建批次", review_approve: "确认建议", review_correct: "更正标签",
    review_unable: "无法判断", capacity_added: "增加容量", review: "人工复核"
  };
  const state = {
    meta: null, health: null, batches: [], batch: null, items: [], stats: null,
    selected: null, offset: 0, limit: 20, total: 0, query: "", status: "",
    requestVersion: 0, busy: new Set(), demoIds: new Set(), csvHeaderHasScores: null,
    overview: null, history: []
  };

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined && text !== null) element.textContent = String(text);
    return element;
  }
  function text(id, value) { $(id).textContent = value === undefined || value === null ? "—" : String(value); }
  function json(value) { return value === undefined || value === null ? "未提供" : JSON.stringify(value, null, 2); }
  function count(value) { return typeof value === "number" && Number.isFinite(value) ? value.toLocaleString("zh-CN") : "—"; }
  function percent(value) { return typeof value === "number" && Number.isFinite(value) ? (value * 100).toFixed(1) + "%" : "—"; }
  function date(value) {
    if (!value) return "—";
    const parsed = new Date(value);
    return Number.isNaN(parsed.getTime()) ? String(value) : parsed.toLocaleString("zh-CN", { hour12: false });
  }
  function notify(message, type = "info") {
    const notice = $("notice");
    notice.textContent = message;
    notice.className = "notice " + type;
    notice.hidden = false;
    notice.setAttribute("role", type === "error" ? "alert" : "status");
  }
  class ApiError extends Error {
    constructor(message, status) { super(message); this.name = "ApiError"; this.status = status; }
  }
  function errorDetail(payload) {
    if (typeof payload === "string") return payload;
    const detail = payload && (payload.detail || payload.message || payload.error);
    if (typeof detail === "string") return detail;
    if (detail) return JSON.stringify(detail);
    return "服务器未提供错误详情";
  }
  async function api(path, options = {}) {
    // Only fixed same-origin paths are accepted; user text never becomes a URL.
    if (!path.startsWith("/api/") || path.startsWith("//")) throw new Error("仅允许同源 API 请求。");
    const headers = new Headers(options.headers || {});
    headers.set("Accept", "application/json");
    let response;
    try { response = await fetch(path, { ...options, headers, credentials: "same-origin", mode: "same-origin", cache: "no-store" }); }
    catch (_) { throw new ApiError("无法连接本地服务器。请确认服务仍在运行，然后点击刷新工作台。", 0); }
    const raw = await response.text();
    let payload;
    try { payload = raw ? JSON.parse(raw) : null; }
    catch (_) { throw new ApiError("服务器返回了非 JSON 内容（HTTP " + response.status + "）。请检查本地服务。", response.status); }
    if (!response.ok) throw new ApiError("请求失败（HTTP " + response.status + "）：" + errorDetail(payload), response.status);
    return payload;
  }
  function post(path, body) {
    return api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  }
  function batchPath(batchId) { return "/api/batches/" + encodeURIComponent(batchId); }
  function setLabels(target, labels) {
    const root = $(target);
    root.replaceChildren();
    if (!Array.isArray(labels) || !labels.length) { root.append(node("span", "help", "没有服务器词表")); return; }
    labels.forEach((label) => root.append(node("span", "label-chip", label)));
  }
  function setStatus(element, status) {
    element.className = "status-pill " + (Object.hasOwn(statusNames, status) ? status : "unknown");
    element.textContent = statusNames[status] || String(status || "未知状态");
  }
  function renderHealth() {
    const okay = state.health && state.health.status === "ok";
    $("health-badge").classList.toggle("online", Boolean(okay));
    text("health-label", okay ? "本地服务已连接" : "服务未连接");
    text("server-info", state.health ? state.health.status + " / " + state.health.version + " / " + state.health.mode : "读取失败");
  }
  function syncTextAvailability() {
    const available = Boolean(state.meta && state.meta.model_available);
    $("text-fields").disabled = !available || state.busy.has("submit-text");
    text("text-mode-badge", available ? "已配置" : "未配置");
    const model = state.meta && state.meta.model;
    const modelTitle = model && (model.id || model.name || model.version);
    text("model-info", available ? (modelTitle || "服务器已配置可信本地模型") : "未配置 · 仅可导入已有分数");
    text("service-summary", state.meta ? (available ? "本地文本模型已配置；模型细节与限制见下方" : "本地文本模型未配置；可使用分数导入与虚构演示") : "服务器配置读取失败；文本推理已禁用");
    text("text-model-notice", available ? "使用服务器明确配置的本地模型；模型版本与词表会冻结在新批次中。请查看服务与模型中的元数据及限制。" : "文本推理不可用：服务器未配置可信本地模型（或配置尚未读取）。表单与 id,text 文本 CSV 已禁用；仍可导入完整模型分数，或创建显式虚构演示。不能在此上传模型文件。");
    text("csv-mode-note", available ? "分数模式：id、text、score::<label>；本地模型文本模式：仅 id、text。" : "本地模型未配置：只能导入带 score::<label> 分数列的 CSV；仅 id、text 的文本 CSV 不可提交。");
    updateCsvAvailability();
  }
  function renderMeta() {
    syncTextAvailability();
    const meta = state.meta;
    text("record-limit", meta ? count(meta.max_records) + " 条 / 批次；文件 ≤ 5 MB" : "配置未读取");
    text("server-notice", meta && meta.notice);
    text("meta-model", json(meta && meta.model));
    setLabels("meta-labels", meta && meta.labels);
    const limits = $("model-limitations");
    limits.replaceChildren();
    if (meta && Array.isArray(meta.model_limitations)) meta.model_limitations.forEach((item) => limits.append(node("li", "", typeof item === "string" ? item : json(item))));
  }
  async function loadServer() {
    const results = await Promise.allSettled([api("/api/health"), api("/api/meta")]);
    state.health = results[0].status === "fulfilled" ? results[0].value : null;
    state.meta = results[1].status === "fulfilled" ? results[1].value : null;
    renderHealth();
    renderMeta();
    const errors = results.filter((result) => result.status === "rejected");
    if (errors.length) throw errors[0].reason;
  }
  function mountPolicy(prefix) {
    const wrapper = node("details", "policy-details");
    wrapper.append(node("summary", "", "手工路由策略 · 查看 / 修改默认值（不是模型推荐）"));
    wrapper.append(node("p", "help", "这些是手工填写的默认策略，创建后随批次固定；不是模型推荐的最优阈值。复核名额可以为 0，超出名额的记录继续等待。"));
    const grid = node("div", "policy-grid");
    [
      ["threshold", "置信阈值", "number", "0.85", "0", "1", "0.01"],
      ["capacity", "初始复核名额", "number", "20", "0", "10000", "1"],
      ["audit", "随机抽检比例", "number", "0", "0", "1", "0.01"],
      ["seed", "抽检随机种子", "number", "42", "0", "2147483647", "1"],
      ["version", "策略版本（手工）", "text", "manual-v1"]
    ].forEach(([key, title, type, value, min, max, step]) => {
      const group = node("div");
      const label = node("label", "", title);
      label.htmlFor = prefix + "-" + key;
      const input = node("input");
      input.id = label.htmlFor; input.type = type; input.value = value; input.required = true;
      if (min !== undefined) input.min = min;
      if (max !== undefined) input.max = max;
      if (step !== undefined) input.step = step;
      if (type === "text") input.maxLength = 200;
      group.append(label, input); grid.append(group);
    });
    wrapper.append(grid);
    $(prefix + "-policy-mount").append(wrapper);
  }
  function readPolicy(prefix) {
    const policy = {
      confidence_threshold: Number($(prefix + "-threshold").value),
      review_capacity: Number($(prefix + "-capacity").value),
      audit_fraction: Number($(prefix + "-audit").value),
      audit_seed: Number($(prefix + "-seed").value),
      policy_version: $(prefix + "-version").value.trim()
    };
    if (!policy.policy_version || !Number.isInteger(policy.review_capacity) || !Number.isInteger(policy.audit_seed)) throw new Error("请填写有效的手工策略：名额和种子必须为整数，策略版本不可为空。");
    return policy;
  }
  function switchTab(tabName) {
    document.querySelectorAll("[data-tab]").forEach((button) => {
      const active = button.dataset.tab === tabName;
      button.setAttribute("aria-selected", String(active)); button.tabIndex = active ? 0 : -1;
      $("panel-" + button.dataset.tab).hidden = !active;
    });
  }
  async function busy(buttonId, operation) {
    if (state.busy.has(buttonId)) return;
    const button = $(buttonId);
    state.busy.add(buttonId); button.disabled = true; button.setAttribute("aria-busy", "true");
    try { await operation(); }
    catch (error) { notify(error.message || "操作失败，请刷新后重试。", "error"); }
    finally {
      state.busy.delete(buttonId); button.disabled = false; button.removeAttribute("aria-busy");
      syncTextAvailability(); syncReviewAvailability();
    }
  }
  async function loadBatches(preferred) {
    const data = await api("/api/batches");
    if (!Array.isArray(data)) throw new Error("批次列表响应不符合契约：应为数组。");
    state.batches = data;
    const select = $("batch-select"); select.replaceChildren();
    if (!data.length) {
      select.append(new Option("尚无批次", "")); state.batch = null; state.selected = null;
      $("batch-workspace").hidden = true; $("empty-workspace").hidden = false; return;
    }
    data.forEach((batch) => select.append(new Option(batch.name + " · " + batch.id, batch.id)));
    const currentId = preferred || (state.batch && state.batch.id);
    select.value = data.some((batch) => batch.id === currentId) ? currentId : data[0].id;
    await loadBatch(select.value);
  }
  function renderBatch() {
    const batch = state.batch;
    if (!batch) return;
    $("empty-workspace").hidden = true; $("batch-workspace").hidden = false;
    text("batch-name", batch.name);
    const model = batch.model || {};
    const explicitDemo = state.demoIds.has(batch.id) || model.is_demo === true || model.kind === "fictional_demo" || model.source === "fictional_demo" || model.type === "fictional_demo";
    text("batch-provenance", explicitDemo ? "虚构演示 · 手写概率分数，不是已训练模型的预测，也不是模型性能证据。" : "模型来源与版本以本批次冻结的元数据为准；导入的外部分数不等于本地训练模型证据。");
    $("batch-provenance").classList.toggle("demo-provenance", explicitDemo);
    text("batch-id", batch.id); text("batch-created", date(batch.created_at));
    text("batch-revision", "batch revision " + batch.revision);
    text("capacity-revision", "将使用批次版本 " + batch.revision + " 提交");
    text("batch-model", json(batch.model)); text("batch-policy", json(batch.policy));
    setLabels("batch-labels", batch.labels);
    $("export-csv").href = batchPath(batch.id) + "/export.csv";
    $("export-json").href = batchPath(batch.id) + "/events.json";
    $("capacity-fields").disabled = state.busy.has("submit-capacity");
    const labels = $("correct-label"); const previous = labels.value; labels.replaceChildren();
    (batch.labels || []).forEach((label) => labels.append(new Option(label, label)));
    if ((batch.labels || []).includes(previous)) labels.value = previous;
  }
  function renderStats() {
    const stats = state.stats || {};
    [ ["stat-total", "records_total"], ["stat-queued", "queued_count"], ["stat-pending", "pending_count"],
      ["stat-auto", "auto_count"], ["stat-human", "human_final_count"], ["stat-unable", "unable_count"]
    ].forEach(([id, key]) => text(id, count(stats[key])));
    text("capacity-summary", "已分配复核名额 " + count(stats.used_review_slots) + " / " + count(stats.review_capacity));
    text("agreement-summary", "已复核队列的模型 / 人工一致率：" + percent(stats.model_human_agreement) + " · 仅基于已定案复核，不是模型准确率。");
  }
  function renderQueue() {
    const list = $("queue-list"); list.replaceChildren();
    text("queue-count", count(state.total));
    if (!state.items.length) {
      list.append(node("div", "queue-empty", "没有符合条件的记录。试试其他状态或关键词。"));
    } else {
      state.items.forEach((item) => {
        const row = node("button", "queue-row"); row.type = "button";
        const selected = Boolean(state.selected && state.selected.id === item.id);
        row.classList.toggle("selected", selected); row.setAttribute("aria-pressed", String(selected));
        const content = node("span", "queue-record");
        content.append(node("strong", "", item.id), node("span", "queue-preview", item.text || "（无文本）"));
        const prediction = node("span", "queue-prediction");
        prediction.append(node("span", "", item.predicted_label || "—"), node("small", "", percent(item.confidence)));
        const status = node("span"); setStatus(status, item.status);
        row.append(content, prediction, status);
        row.addEventListener("click", () => {
          const different = !state.selected || state.selected.id !== item.id;
          state.selected = item; renderQueue(); renderDetail(different);
          if (window.matchMedia("(max-width: 900px)").matches) $("review-panel").scrollIntoView({ behavior: "smooth", block: "start" });
        });
        list.append(row);
      });
    }
    const start = state.total ? state.offset + 1 : 0;
    text("page-summary", start + "–" + Math.min(state.offset + state.limit, state.total) + " / " + count(state.total) + " 条");
    $("page-prev").disabled = state.offset === 0;
    $("page-next").disabled = state.offset + state.limit >= state.total;
  }
  function renderDetail(resetForm = false) {
    const item = state.selected;
    $("detail-empty").hidden = Boolean(item); $("detail-content").hidden = !item;
    if (!item) { syncReviewAvailability(); return; }
    text("detail-id", item.id); setStatus($("detail-status"), item.status);
    text("detail-revision", "记录版本 " + item.revision + " · 模型原始建议始终保留");
    text("detail-text", item.text || "（此记录没有文本）");
    text("detail-predicted", item.predicted_label);
    text("detail-reason", "最高分 " + percent(item.confidence) + " · " + (reasonNames[item.routing_reason] || item.routing_reason || "未提供路由原因") + (item.review_rank ? " · 候选顺序 " + item.review_rank : ""));
    const scores = $("detail-scores"); scores.replaceChildren();
    Object.entries(item.scores || {}).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, 3).forEach(([label, score]) => {
      const row = node("li");
      const top = node("div", "score-top"); top.append(node("span", "", label), node("strong", "", percent(score)));
      const track = node("div", "score-track"); const bar = node("span");
      const numeric = typeof score === "number" && Number.isFinite(score) ? Math.max(0, Math.min(1, score)) : 0;
      bar.style.width = numeric * 100 + "%"; track.append(bar); row.append(top, track); scores.append(row);
    });
    const final = $("detail-final"); final.replaceChildren();
    final.append(node("strong", "", "最终标签：" + (item.final_label || "尚无最终标签")));
    final.append(node("span", "", "决定来源：" + (item.decision_source === "human" ? "人工" : item.decision_source === "model" ? "模型" : "尚未决定")));
    if (item.reviewer) final.append(node("span", "", "复核人：" + item.reviewer + " · " + date(item.reviewed_at)));
    if (item.notes) final.append(node("p", "saved-notes", "备注：" + item.notes));
    if (resetForm) {
      $("review-notes").value = "";
      document.querySelector('input[name="review-action"][value="approve"]').checked = true;
      $("correct-label").value = item.predicted_label;
      updateReviewAction();
    }
    syncReviewAvailability();
  }
  function syncReviewAvailability() {
    const item = state.selected;
    const allowed = Boolean(item && item.status === "review_queued");
    $("review-fields").disabled = !allowed || state.busy.has("submit-review");
    const reason = $("review-disabled-reason"); reason.hidden = allowed || !item;
    if (item && !allowed) {
      reason.textContent = item.status === "pending" ? "这条记录还在等待名额，不能直接复核。请在下方增加名额，它会按原顺序进入待人复核。" : "当前状态不能复核。只有“待人复核”可以提交；模型已发出和已经处理的记录不会被这个表单覆盖。";
    }
    if (item) text("review-submit-hint", "提交时携带 expected_revision: " + item.revision + "。若他人已更新，服务器将拒绝并刷新，不会覆盖原决定。");
  }
  function updateReviewAction() {
    const action = document.querySelector('input[name="review-action"]:checked').value;
    $("correct-label-wrap").hidden = action !== "correct";
    $("correct-label").required = action === "correct";
  }
  function renderEvents(events) {
    const list = $("events-list"); list.replaceChildren();
    if (!Array.isArray(events)) throw new Error("审计响应不符合契约：应为数组。");
    text("events-count", count(events.length));
    if (!events.length) { list.append(node("p", "help", "尚无审计事件。")); return; }
    events.slice().reverse().forEach((event) => {
      const row = node("details", "event-row");
      const summary = node("summary"); const main = node("span", "event-main");
      main.append(node("strong", "", eventNames[event.event] || event.event || "事件"));
      main.append(node("small", "", (event.item_id ? "记录 " + event.item_id + " · " : "") + "操作人：" + (event.actor || "未提供")));
      summary.append(main, node("time", "", date(event.created_at)));
      row.append(summary, node("pre", "", json(event))); list.append(row);
    });
  }
  async function loadBatch(id) {
    if (!id) return;
    const version = ++state.requestVersion;
    const previousBatchId = state.batch && state.batch.id;
    const selectedId = previousBatchId === id && state.selected ? state.selected.id : null;
    if (previousBatchId !== id) state.offset = 0;
    $("queue-list").setAttribute("aria-busy", "true");
    // Lock old detail/capacity while new revisions are being fetched.
    $("review-fields").disabled = true; $("capacity-fields").disabled = true;
    const params = new URLSearchParams({ limit: String(state.limit), offset: String(state.offset) });
    if (state.status) params.set("status", state.status);
    if (state.query) params.set("query", state.query);
    try {
      const [batch, items, stats, events] = await Promise.all([
        api(batchPath(id)), api(batchPath(id) + "/items?" + params),
        api(batchPath(id) + "/stats"), api(batchPath(id) + "/events")
      ]);
      if (version !== state.requestVersion) return;
      if (!items || !Array.isArray(items.items) || !Number.isInteger(items.total)) throw new Error("队列响应不符合契约。");
      state.batch = batch; state.items = items.items; state.total = items.total; state.stats = stats;
      state.selected = state.items.find((item) => item.id === selectedId) || state.items.find((item) => item.status === "review_queued") || state.items[0] || null;
      renderBatch(); renderStats(); renderQueue(); renderDetail(!selectedId || !state.selected || state.selected.id !== selectedId); renderEvents(events);
    } catch (error) {
      if (version === state.requestVersion) {
        state.selected = null; state.batch = null; state.items = []; state.stats = null;
        $("batch-workspace").hidden = true; $("empty-workspace").hidden = false;
        throw error;
      }
    } finally {
      if (version === state.requestVersion) $("queue-list").removeAttribute("aria-busy");
    }
  }
  async function refreshCurrent() {
    const id = $("batch-select").value;
    if (id) await loadBatch(id);
  }
  async function created(batch, demo) {
    if (!batch || !batch.id) throw new Error("创建响应缺少批次 ID；请刷新批次列表检查是否已创建，勿重复提交。");
    if (demo) state.demoIds.add(batch.id);
    state.offset = 0; state.query = ""; state.status = "review_queued";
    $("status-filter").value = state.status; $("search-input").value = "";
    try { await loadBatches(batch.id); }
    catch (error) { throw new Error("批次已创建（" + batch.id + "），但读取工作区失败。请刷新，不要重复导入。" + error.message); }
    try { await loadOverview(); } catch (_) { /* history refresh is not fatal */ }
    if (state.status === "review_queued" && state.stats && state.stats.queued_count === 0) {
      // A batch with nothing queued would otherwise look empty right after import.
      state.status = ""; $("status-filter").value = "";
      try { await refreshCurrent(); }
      catch (error) { notify("批次已创建，但读取全部记录失败。请手动刷新。" + error.message, "error"); }
    }
    notify(demo ? "虚构演示已写入本地数据库。这些概率是手工编写的，不代表训练模型的表现；现在可以复核、增加名额并导出。" : "批次已校验并保存。请复核队列中的记录；名额不足的记录要显式增加名额。", "success");
    $("workspace").scrollIntoView({ behavior: "smooth", block: "start" });
  }
  function validateFile(file) {
    if (!file) throw new Error("请先选择文件。");
    if (file.size > MAX_FILE_BYTES) throw new Error("文件超过 5 MB。请拆分批次后重试。");
    if (!file.size) throw new Error("文件为空。");
  }
  function parseCsvHeader(content) {
    const cells = []; let cell = ""; let quoted = false;
    for (let i = 0; i < content.length; i += 1) {
      const char = content[i];
      if (char === '"') {
        if (quoted && content[i + 1] === '"') { cell += '"'; i += 1; } else quoted = !quoted;
      } else if (char === "," && !quoted) { cells.push(cell); cell = ""; }
      else if ((char === "\n" || char === "\r") && !quoted) { cells.push(cell); return cells; }
      else cell += char;
    }
    cells.push(cell); return cells;
  }
  function updateCsvAvailability() {
    const textOnlyBlocked = state.csvHeaderHasScores === false && !(state.meta && state.meta.model_available);
    $("submit-csv").disabled = textOnlyBlocked || state.busy.has("submit-csv");
    if (textOnlyBlocked) text("csv-mode-note", "已识别为无分数列的文本 CSV，但服务器本地模型未配置，提交已禁用。请改用含 score::<label> 列的分数 CSV。");
  }
  async function handleConflict(error) {
    if (error.status !== 409) throw error;
    try { await refreshCurrent(); }
    catch (refreshError) { notify("发生版本冲突（409），未覆盖任何决定，且刷新失败：" + refreshError.message + " 请手动刷新后重试。", "error"); return; }
    notify("发生版本冲突（409）：此记录或批次已被更新。已从服务器刷新最新状态与 revision；请重新检查后再决定，不会自动重试或覆盖。", "warning");
  }


  async function loadOverview() {
    const results = await Promise.allSettled([
      api("/api/overview/global"), api("/api/overview/batches")
    ]);
    if (results[0].status === "fulfilled") state.overview = results[0].value;
    if (results[1].status === "fulfilled") state.history = results[1].value.items || [];
    renderOverview();
    renderHistory();
  }
  function renderOverview() {
    const overview = state.overview;
    if (!overview) return;
    text("global-batches", count(overview.batch_count));
    text("global-queued", count(overview.counts.review_queued));
    text("global-pending", count(overview.counts.pending));
    text("global-auto", count(overview.counts.auto_routed));
    text("global-reviewed", count(overview.counts.reviewed));
    text("global-unable", count(overview.counts.unable));
    text("nav-summary", overview.batch_count
      ? overview.batch_count + " 个批次 · 待人复核 " + count(overview.counts.review_queued)
      : "还没有批次");
  }
  function renderHistory() {
    const list = $("history-list");
    if (!list) return;
    list.replaceChildren();
    if (!state.history.length) {
      list.append(node("p", "queue-empty", "还没有批次。先在“导入”里创建，或加载手写演示。"));
      return;
    }
    const currentId = state.batch && state.batch.id;
    state.history.forEach((row) => {
      const wrapper = node("div", "history-row" + (row.id === currentId ? " current" : ""));
      const name = node("div", "history-name");
      name.append(node("strong", "", row.name), node("small", "", date(row.created_at) + " · " + row.records_total + " 条"));
      const bars = node("div", "history-bars");
      const total = Math.max(1, row.records_total);
      [
        ["seg-auto", row.auto], ["seg-queued", row.queued], ["seg-reviewed", row.reviewed],
        ["seg-unable", row.unable], ["seg-pending", row.pending]
      ].forEach(([className, value]) => {
        if (!value) return;
        const segment = node("span", className);
        segment.style.flex = String(value / total);
        segment.title = className.replace("seg-", "") + ": " + value;
        bars.append(segment);
      });
      const meta = node("div", "history-meta");
      meta.append(node("span", "", "待人复核 " + count(row.queued) + " · 名额不足 " + count(row.pending) + " · 名额 " + count(row.review_capacity)));
      const open = node("button", "button secondary small", row.id === currentId ? "当前批次" : "打开");
      open.type = "button";
      open.disabled = row.id === currentId;
      open.addEventListener("click", () => busy("history-open", async () => {
        state.offset = 0; state.query = ""; state.status = "";
        $("status-filter").value = ""; $("search-input").value = "";
        $("batch-select").value = row.id;
        await loadBatch(row.id);
        await loadOverview();
        $("workspace").scrollIntoView({ behavior: "smooth", block: "start" });
      }));
      wrapper.append(name, bars, open);
      list.append(wrapper);
    });
  }
  async function loadNextItem() {
    if (!state.batch) return;
    const after = state.selected ? state.selected.id : "";
    const next = await api(batchPath(state.batch.id) + "/next-item" + (after ? "?after=" + encodeURIComponent(after) : ""));
    if (!next) { notify("这个批次已经没有待复核记录。可以增加名额，或换一个批次。"); return; }
    state.selected = next;
    state.query = ""; state.status = "review_queued";
    $("status-filter").value = "review_queued"; $("search-input").value = "";
    await refreshCurrent();
    state.selected = state.items.find((item) => item.id === next.id) || next;
    renderQueue(); renderDetail(true);
    $("review-panel").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  function setupShortcuts() {
    document.addEventListener("keydown", (event) => {
      const tag = (event.target && event.target.tagName) || "";
      if (["INPUT", "TEXTAREA", "SELECT"].includes(tag) || event.metaKey || event.ctrlKey || event.altKey) return;
      const key = event.key.toLowerCase();
      if (key === "n") { event.preventDefault(); busy("next-item", loadNextItem); return; }
      if (key === "j" || key === "k") {
        if (!state.items.length) return;
        event.preventDefault();
        const index = state.items.findIndex((item) => state.selected && item.id === state.selected.id);
        const nextIndex = key === "j" ? Math.min(state.items.length - 1, index + 1) : Math.max(0, index - 1);
        state.selected = state.items[nextIndex];
        renderQueue(); renderDetail(true);
        return;
      }
      if (!state.selected || state.selected.status !== "review_queued") return;
      if (key === "a") { event.preventDefault(); $("review-form").requestSubmit(); }
      if (key === "u") {
        event.preventDefault();
        document.querySelector('input[name="review-action"][value="unable"]').checked = true;
        updateReviewAction();
        $("review-form").requestSubmit();
      }
    });
  }
  function setupNavSpy() {
    const sections = ["workspace", "history", "import", "about"]
      .map((id) => document.getElementById(id)).filter(Boolean);
    const links = { workspace: "nav-review", history: "nav-history", import: "nav-import", about: "nav-about" };
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        Object.values(links).forEach((id) => $(id) && $(id).classList.remove("active"));
        const active = $(links[entry.target.id]);
        if (active) active.classList.add("active");
      });
    }, { rootMargin: "-45% 0px -50% 0px" });
    sections.forEach((section) => observer.observe(section));
  }
  mountPolicy("csv"); mountPolicy("text");
  document.querySelectorAll("[data-tab]").forEach((button, index, buttons) => {
    button.addEventListener("click", () => switchTab(button.dataset.tab));
    button.addEventListener("keydown", (event) => {
      if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      const next = event.key === "Home" ? 0 : event.key === "End" ? buttons.length - 1 : (index + (event.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length;
      buttons[next].focus(); switchTab(buttons[next].dataset.tab);
    });
  });
  $("load-demo").addEventListener("click", () => busy("load-demo", async () => {
    const demo = await api("/api/demo");
    $("json-input").value = JSON.stringify(demo, null, 2);
    await created(await post("/api/batches", demo), true);
  }));
  $("json-file").addEventListener("change", async () => {
    try {
      const file = $("json-file").files[0]; if (!file) return;
      validateFile(file); $("json-input").value = (await file.text()).replace(/^\uFEFF/, "");
      notify("JSON 已读入可编辑区域，尚未上传。检查后点击“校验并创建批次”。");
    } catch (error) { notify(error.message, "error"); }
  });
  $("json-form").addEventListener("submit", (event) => {
    event.preventDefault(); busy("submit-json", async () => {
      const raw = $("json-input").value;
      if (new Blob([raw]).size > MAX_FILE_BYTES) throw new Error("JSON 内容超过 5 MB。");
      let payload;
      try { payload = JSON.parse(raw); } catch (_) { throw new Error("JSON 语法无效，请检查引号、逗号和括号。尚未创建批次。"); }
      if (!payload || Array.isArray(payload) || typeof payload !== "object") throw new Error("请输入完整批次 JSON 对象，不是数组或单个值。");
      ["name", "labels", "model", "records", "policy"].forEach((key) => { if (!Object.hasOwn(payload, key)) throw new Error("缺少必填字段 " + key + "。浏览器不会代填标签、模型元数据或策略。"); });
      await created(await post("/api/batches", payload), false);
    });
  });
  let csvFileVersion = 0;
  $("csv-file").addEventListener("change", async () => {
    const version = ++csvFileVersion; state.csvHeaderHasScores = null;
    try {
      const file = $("csv-file").files[0]; if (!file) { syncTextAvailability(); return; }
      validateFile(file);
      const contents = (await file.text()).replace(/^\uFEFF/, "");
      if (version !== csvFileVersion) return;
      state.csvHeaderHasScores = parseCsvHeader(contents).some((column) => column.startsWith("score::"));
      syncTextAvailability();
    } catch (error) { notify(error.message, "error"); }
  });
  $("csv-form").addEventListener("submit", (event) => {
    event.preventDefault(); busy("submit-csv", async () => {
      const file = $("csv-file").files[0]; validateFile(file);
      const contents = (await file.text()).replace(/^\uFEFF/, "");
      const hasScores = parseCsvHeader(contents).some((column) => column.startsWith("score::"));
      if (!hasScores && !(state.meta && state.meta.model_available)) throw new Error("文本 CSV 需要配置本地模型。当前只可导入含 score::<label> 分数列的文件。");
      const form = new FormData(); form.append("file", file); form.append("name", $("csv-name").value.trim()); form.append("policy_json", JSON.stringify(readPolicy("csv")));
      await created(await api("/api/batches/csv", { method: "POST", body: form }), false);
    });
  });
  $("text-form").addEventListener("submit", (event) => {
    event.preventDefault(); busy("submit-text", async () => {
      if (!(state.meta && state.meta.model_available)) throw new Error("本地模型未配置，文本推理已禁用。");
      const payload = { name: $("text-name").value.trim(), records: [{ id: $("text-id").value.trim(), text: $("text-content").value }], policy: readPolicy("text") };
      await created(await post("/api/batches/text", payload), false);
    });
  });
  $("batch-select").addEventListener("change", () => busy("refresh-queue", async () => { state.offset = 0; await refreshCurrent(); }));
  $("queue-filter").addEventListener("submit", (event) => {
    event.preventDefault(); state.query = $("search-input").value.trim(); state.status = $("status-filter").value; state.offset = 0;
    busy("refresh-queue", refreshCurrent);
  });
  $("status-filter").addEventListener("change", () => { state.status = $("status-filter").value; state.query = $("search-input").value.trim(); state.offset = 0; busy("refresh-queue", refreshCurrent); });
  $("page-size").addEventListener("change", () => { state.limit = Number($("page-size").value); state.offset = 0; busy("refresh-queue", refreshCurrent); });
  $("page-prev").addEventListener("click", () => { state.offset = Math.max(0, state.offset - state.limit); busy("refresh-queue", refreshCurrent); });
  $("page-next").addEventListener("click", () => { if (state.offset + state.limit < state.total) state.offset += state.limit; busy("refresh-queue", refreshCurrent); });
  $("refresh-queue").addEventListener("click", () => busy("refresh-queue", refreshCurrent));
  $("refresh-all").addEventListener("click", () => busy("refresh-all", async () => { await loadServer(); await loadBatches(); await loadOverview(); notify("服务配置、批次与队列已从本地服务器刷新。", "success"); }));
  $("refresh-history").addEventListener("click", () => busy("refresh-history", async () => { await loadOverview(); notify("批次历史已刷新。", "success"); }));
  $("next-item").addEventListener("click", () => busy("next-item", loadNextItem));
  document.querySelectorAll('input[name="review-action"]').forEach((input) => input.addEventListener("change", updateReviewAction));
  $("review-form").addEventListener("submit", (event) => {
    event.preventDefault(); busy("submit-review", async () => {
      const item = state.selected; const batch = state.batch;
      if (!item || !batch || item.status !== "review_queued") throw new Error("只有待人复核的记录可以提交。请刷新队列。");
      const reviewer = $("reviewer").value.trim(); if (!reviewer) throw new Error("请填写复核人署名。");
      const action = document.querySelector('input[name="review-action"]:checked').value;
      const payload = { action, label: action === "correct" ? $("correct-label").value : null, reviewer, notes: $("review-notes").value, expected_revision: item.revision };
      $("review-fields").disabled = true;
      try {
        await post(batchPath(batch.id) + "/items/" + encodeURIComponent(item.id) + "/review", payload);
      } catch (error) { await handleConflict(error); return; }
      $("review-notes").value = "";
      if (!$("capacity-actor").value) $("capacity-actor").value = reviewer;
      try { await refreshCurrent(); }
      catch (error) { throw new Error("复核已经保存，但刷新失败。请手动刷新，不要重复提交。" + error.message); }
      notify("记录 " + item.id + " 的复核已保存。原始模型建议未改动；决定与署名已进入审计历史。", "success");
    });
  });
  $("capacity-form").addEventListener("submit", (event) => {
    event.preventDefault(); busy("submit-capacity", async () => {
      const batch = state.batch; if (!batch) throw new Error("请先选择批次。");
      const additional = Number($("additional-capacity").value); const actor = $("capacity-actor").value.trim();
      if (!Number.isInteger(additional) || additional < 1 || !actor) throw new Error("请输入正整数名额与操作人署名。");
      $("capacity-fields").disabled = true;
      try { await post(batchPath(batch.id) + "/capacity", { additional, actor, expected_revision: batch.revision }); }
      catch (error) { await handleConflict(error); return; }
      $("additional-capacity").value = "";
      try { await refreshCurrent(); }
      catch (error) { throw new Error("容量已经增加，但刷新失败。请手动刷新，不要重复扩容。" + error.message); }
      notify("容量已显式增加 " + additional + " 个名额。待处理记录按原候选顺序晋升；已处理名额不回收，批次 revision 已刷新。", "success");
    }).finally(() => { $("capacity-fields").disabled = !state.batch; });
  });
  async function init() {
    try { await loadServer(); } catch (error) { notify(error.message, "error"); }
    try { await loadBatches(); } catch (error) { notify(error.message, "error"); }
    try { await loadOverview(); } catch (error) { notify(error.message, "error"); }
    setupShortcuts();
    setupNavSpy();
  }
  init();
})();