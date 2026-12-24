"use strict";

const state = {
  thinkJobs: [], thinkDatasets: [], selectedThinkJobId: null, thinkLogOffset: 0, thinkLogTimer: null,
  jobs: [],
  adapters: [],
  system: null,
  health: null,
  selectedJobId: null,
  logOffset: 0,
  logTimer: null,
  unslothVersion: null,
  unslothRemote: null, // 最近一次「檢查更新」的結果與當時啟用的版本
  unslothBusy: null, // { kind: "check" | "update" | "rollback" | "activate", slot? }
  unslothActionError: null,
  unslothRenderedGpuBusy: null,
};

const DEFAULT_TARGET_MODULES = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj";
// Qwen4 MoE：只訓練 attention（含 linear attention）。列出 gate/up/down_proj 會讓 Unsloth
// 替每個專家各建一份 LoRA，35B-A3B 在 r16 約 9.3 億參數，32GB 顯卡放不下。
const QWEN4_MOE_TARGET_MODULES = "q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj";

// 與表單初始值相同；每個 preset 都要帶排程欄位，切換時才不會殘留上一個 preset 的值。
const DEFAULT_SCHEDULE = {
  learning_rate: 0.0002, warmup_steps: 10, max_steps: 100, num_train_epochs: 1,
  logging_steps: 5, save_steps: 50, lr_scheduler_type: "linear",
};

const presets = {
  "qwen-finetome": {
    ...DEFAULT_SCHEDULE,
    model: "unsloth/Qwen3.5-9B", model_family: "language", output_name: "qwen3.5-finetome",
    dataset: "mlabonne/FineTome-100k", dataset_config: "", dataset_split: "train",
    dataset_format: "sharegpt", source_filter: "", text_field: "text", max_samples: 3000,
    max_seq_length: 4096, load_in_4bit: true, lora_r: 16, lora_alpha: 16,
    lora_dropout: 0, target_modules: DEFAULT_TARGET_MODULES, batch_size: 2, gradient_accumulation_steps: 4,
    assistant_only_loss: true, packing: false, empty_think: "train", filter_overlength: true,
  },
  "qwen-fable": {
    ...DEFAULT_SCHEDULE,
    model: "unsloth/Qwen3.5-9B", model_family: "language", output_name: "qwen3.5-fable-agent",
    dataset: "Crownelius/Complete-FABLE.5-traces-2M", dataset_config: "", dataset_split: "train",
    dataset_format: "fable_trace", source_filter: "greghavens/fable-5-coding-and-debugging-traces",
    text_field: "text", max_samples: 3000, max_seq_length: 8192, load_in_4bit: true,
    lora_r: 16, lora_alpha: 16, lora_dropout: 0, target_modules: DEFAULT_TARGET_MODULES, batch_size: 1,
    gradient_accumulation_steps: 8, assistant_only_loss: true, packing: false, empty_think: "train",
    filter_overlength: true,
  },
  "gemma-finetome": {
    ...DEFAULT_SCHEDULE,
    model: "unsloth/gemma-4-12b-it", model_family: "multimodal", output_name: "gemma4-12b-finetome",
    dataset: "mlabonne/FineTome-100k", dataset_config: "", dataset_split: "train",
    dataset_format: "sharegpt", source_filter: "", text_field: "text", max_samples: 3000,
    max_seq_length: 2048, load_in_4bit: true, lora_r: 16, lora_alpha: 16,
    lora_dropout: 0, target_modules: DEFAULT_TARGET_MODULES, batch_size: 1, gradient_accumulation_steps: 8,
    assistant_only_loss: false, packing: false, empty_think: "train", filter_overlength: true,
  },
  // 正式訓練用：整份資料跑 1 epoch。不含資料集路徑與格式，從「推理補完」帶入後再套用不會被蓋掉。
  "qwen4-moe": {
    model: "/workspace/work/models/Qwen4-35B-A3B-t451-heretic-a7f3fa", model_family: "auto",
    output_name: "aratako-rp-think-qwen4-35b-r16", max_samples: 0, max_seq_length: 16384, load_in_4bit: true,
    lora_r: 16, lora_alpha: 16, lora_dropout: 0, target_modules: QWEN4_MOE_TARGET_MODULES,
    batch_size: 1, gradient_accumulation_steps: 8, learning_rate: 0.0001, warmup_steps: 100,
    max_steps: 0, num_train_epochs: 1, logging_steps: 5, save_steps: 250, lr_scheduler_type: "cosine",
    assistant_only_loss: true, packing: false, empty_think: "mask", filter_overlength: true,
  },
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>'"]/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;",
  })[character]);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!response.ok) {
    let messages = [`${response.status} ${response.statusText}`];
    try {
      const body = await response.json();
      if (Array.isArray(body.detail)) messages = body.detail.map((item) => item.msg.replace(/^Value error, /, ""));
      else if (body.detail) messages = [body.detail];
    } catch (_) { /* response is not JSON */ }
    // raw 保留原文，畫面上會留著的錯誤在切換語言時才能重新翻譯
    throw Object.assign(new Error(messages.map(tServer).join(t("；"))), { raw: messages.join("；") });
  }
  return response.json();
}

let toastTimer;
function emptyState(message) {
  return `<div class="empty-state">${escapeHtml(message)}</div>`;
}

function toast(message, error = false) {
  const element = $("#toast");
  element.textContent = message;
  element.className = `toast show${error ? " error" : ""}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { element.className = "toast"; }, 3600);
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / 1024 ** index).toFixed(index > 1 ? 1 : 0)} ${units[index]}`;
}

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return new Intl.DateTimeFormat(i18n.language, { dateStyle: "short", timeStyle: "short" }).format(date);
}

function duration(job) {
  if (!job.started_at) return t("尚未開始");
  const end = job.finished_at ? new Date(job.finished_at) : new Date();
  const seconds = Math.max(0, Math.floor((end - new Date(job.started_at)) / 1000));
  if (seconds < 60) return t("{s} 秒", { s: seconds });
  if (seconds < 3600) return t("{m} 分 {s} 秒", { m: Math.floor(seconds / 60), s: seconds % 60 });
  return t("{h} 小時 {m} 分", { h: Math.floor(seconds / 3600), m: Math.floor((seconds % 3600) / 60) });
}

const statusNames = { queued: "排隊中", running: "訓練中", completed: "已完成", failed: "失敗", cancelled: "已取消" };

function showView(name) {
  $$(".view").forEach((view) => view.classList.toggle("active", view.id === `${name}View`));
  $$(".nav-item").forEach((item) => item.classList.toggle("active", item.dataset.view === name));
  $("#sidebar").classList.remove("open");
  if (name === "jobs") loadJobs();
  if (name === "adapters") loadAdapters();
  if (name === "datasets") {
    if (location.hash !== "#datasets") history.replaceState(null, "", "#datasets");
    datasetPage.refresh();
  } else if (location.hash === "#datasets") {
    history.replaceState(null, "", location.pathname + location.search);
  }
  if (name === "think") { loadThinkJobs(); loadThinkDatasets(); }
  // 操作進行中不重新讀取，避免較舊的狀態蓋掉操作結果
  if (name === "versions") { if (state.unslothBusy) renderUnslothVersion(); else loadUnslothVersion(); }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function setFormValue(name, value) {
  const input = document.querySelector(`[name="${name}"]`);
  if (!input) return;
  if (input.type === "checkbox") {
    input.checked = Boolean(value);
    return;
  }
  if (input.tagName === "SELECT" && ![...input.options].some((option) => option.value === String(value))) {
    const option = document.createElement("option");
    option.value = String(value);
    option.textContent = Number.isFinite(Number(value)) ? formatNumber(value) : String(value);
    input.append(option);
  }
  input.value = value;
}

function applyPreset(name) {
  const preset = presets[name];
  if (!preset) return;
  Object.entries(preset).forEach(([key, value]) => setFormValue(key, value));
  updateDatasetFields();
  updateSummary();
  showView("create");
  toast(t("已套用訓練 preset，可繼續調整參數"));
}

function applyJobConfig(jobId) {
  const job = state.jobs.find((item) => item.id === jobId);
  if (!job?.request) {
    toast(t("找不到該任務的設定"), true);
    return;
  }
  Object.entries(job.request).forEach(([key, value]) => {
    if (key === "hf_token") return; // token 不會被保存，也不應回填
    if (Array.isArray(value)) value = value.join(",");
    setFormValue(key, value ?? "");
  });
  updateDatasetFields();
  updateSummary();
  showView("create");
  const select = $("#historySelect");
  if (select) select.value = jobId;
  toast(t("已載入「{name}」的訓練設定，可調整後重新送出", { name: job.request.output_name }));
}

function renderHistoryOptions() {
  const loader = $("#historyLoader");
  const select = $("#historySelect");
  if (!state.jobs.length) {
    loader.hidden = true;
    return;
  }
  const previous = select.value;
  select.innerHTML = state.jobs.map((job) => {
    const model = (job.request.model || "").split("/").pop();
    const label = `${job.request.output_name} · ${model} · ${formatDate(job.created_at)} · ${t(statusNames[job.status])}`;
    return `<option value="${job.id}">${escapeHtml(label)}</option>`;
  }).join("");
  if (state.jobs.some((job) => job.id === previous)) select.value = previous;
  loader.hidden = false;
}

function updateDatasetFields() {
  const format = $("#datasetFormat").value;
  $("#sourceFilterField").style.display = format === "fable_trace" ? "grid" : "none";
  $("#textFieldWrap").style.display = format === "text" ? "grid" : "none";
  const messages = {
    sharegpt: "ShareGPT 會先標準化角色，再套用目前模型的 chat template。",
    messages: "保留 messages 與 tools 語意，再使用模型原生 chat template。",
    messages_json: "r0b0tlab trace：支援原生 messages/tools 欄位或 messages_json/tools_json 字串，清理後套用模型原生 chat template。多 config 資料集記得填「Config」欄位（如 sft_balanced）。",
    prompt_completion: "Prompt 只當上下文，TRL 僅對 completion tokens 計算 loss。",
    text: "純文字模式會對整段文字計算 language-modeling loss。",
    fable_trace: "解析 row_json、過濾指定來源，並只訓練每筆 trace 最後的 assistant 目標。",
  };
  $("#datasetNotice").textContent = t(messages[format]);
}

function updateSummary() {
  const form = $("#trainingForm");
  const model = form.elements.model.value.split("/").pop() || "—";
  const dataset = form.elements.dataset.value.split("/").pop() || "—";
  const batch = Number(form.elements.batch_size.value || 0) * Number(form.elements.gradient_accumulation_steps.value || 0);
  const context = Number(form.elements.max_seq_length.value || 0);
  const maxSteps = Number(form.elements.max_steps.value || 0);
  $("#summaryModel").textContent = model;
  $("#summaryDataset").textContent = dataset;
  $("#summaryBatch").textContent = String(batch || "—");
  $("#summaryContext").textContent = formatNumber(context);
  $("#summaryLength").textContent = maxSteps > 0 ? `${formatNumber(maxSteps)} steps` : `${form.elements.num_train_epochs.value} epochs`;
  $("#summaryPrecision").textContent = form.elements.load_in_4bit.checked ? "4-bit QLoRA" : "LoRA";
}

function serializeForm(form) {
  const data = Object.fromEntries(new FormData(form).entries());
  const integers = ["max_samples", "max_seq_length", "lora_r", "lora_alpha", "batch_size", "gradient_accumulation_steps", "warmup_steps", "max_steps", "logging_steps", "save_steps", "seed"];
  const floats = ["lora_dropout", "learning_rate", "num_train_epochs", "weight_decay"];
  integers.forEach((key) => { data[key] = Number.parseInt(data[key], 10); });
  floats.forEach((key) => { data[key] = Number.parseFloat(data[key]); });
  ["load_in_4bit", "filter_overlength", "packing", "assistant_only_loss"].forEach((key) => { data[key] = form.elements[key].checked; });
  data.target_modules = data.target_modules.split(",").map((item) => item.trim()).filter(Boolean);
  ["hf_token", "dataset_config", "source_filter"].forEach((key) => { if (!data[key]) data[key] = null; });
  return data;
}

async function loadHealth() {
  try {
    state.health = await api("/api/health");
    const thinkActive = state.health.active_think_job;
    $("#healthDot").className = `status-dot ${state.health.active_job || thinkActive ? "busy" : "ok"}`;
    const healthKey = state.health.active_job ? "GPU 任務執行中" : thinkActive ? "推理補完執行中" : "服務正常";
    setText("#healthText", () => t(healthKey));
    $("#statService").textContent = "Online";
    $("#statRunner").textContent = state.health.runner_available ? "Runner ready" : "Runner missing";
    renderActiveJob();
    if (state.unslothVersion && state.unslothRenderedGpuBusy !== gpuBusy()) renderUnslothVersion();
  } catch (error) {
    $("#healthDot").className = "status-dot";
    setText("#healthText", () => t("服務異常"));
    $("#statService").textContent = "Offline";
  }
}

async function loadSystem() {
  try {
    state.system = await api("/api/system");
    renderSystem();
  } catch (error) {
    $("#gpuCards").innerHTML = `<div class="empty-state">${escapeHtml(error.message)}</div>`;
  }
}

function renderSystem() {
  const system = state.system;
  const gpu = system.gpus[0];
  $("#sidebarGpu").textContent = gpu ? gpu.name : t("未偵測到 NVIDIA GPU");
  renderSidebarVersions();
  $("#statDisk").textContent = t("可用 {free} / {total}", { free: formatBytes(system.disk_free), total: formatBytes(system.disk_total) });
  if (!gpu) {
    $("#statGpuUtil").textContent = "—";
    $("#statGpuMemory").textContent = t("nvidia-smi 無回應");
    $("#gpuCards").innerHTML = emptyState(t("WebUI 容器內未偵測到 NVIDIA GPU。"));
    return;
  }
  $("#statGpuUtil").textContent = `${gpu.utilization}%`;
  $("#statGpuMemory").textContent = `${(gpu.memory_used_mb / 1024).toFixed(1)} / ${(gpu.memory_total_mb / 1024).toFixed(1)} GB VRAM`;
  $("#gpuCards").innerHTML = system.gpus.map((item) => {
    const memoryPercent = Math.round(item.memory_used_mb / item.memory_total_mb * 100);
    return `<article class="gpu-card">
      <div class="gpu-card-head"><strong>GPU ${item.index} · ${escapeHtml(item.name)}</strong><span>${item.temperature}°C</span></div>
      <div class="meter"><span style="width:${memoryPercent}%"></span></div>
      <div class="meter-label"><span>VRAM ${memoryPercent}%</span><span>${(item.memory_used_mb / 1024).toFixed(1)} / ${(item.memory_total_mb / 1024).toFixed(1)} GB</span></div>
      <div class="gpu-meta"><span>UTIL ${item.utilization}%</span><span>FREE ${(item.memory_free_mb / 1024).toFixed(1)} GB</span></div>
    </article>`;
  }).join("");
}

function renderActiveJob() {
  const job = state.health?.active_job;
  const thinkJob = state.health?.active_think_job;
  if (!job && thinkJob) {
    const progress = thinkJob.progress ? `${formatNumber(thinkJob.progress.done)} / ${formatNumber(thinkJob.progress.total)}` : t("啟動中");
    $("#statActiveJob").textContent = `${t("推理補完")} · ${thinkJob.request.output_name}`;
    $("#activeJobCard").innerHTML = `<div class="active-job">
      <span class="status-badge ${thinkJob.status}">${t(thinkKindNames[thinkJob.kind] || thinkJob.kind)}</span>
      <h3>${escapeHtml(thinkJob.request.output_name)}</h3>
      <p>${escapeHtml(thinkJob.request.ollama_model || "")}<br>${escapeHtml(progress)}</p>
      <button class="primary" id="openActiveThink">${t("查看即時日誌")}</button>
    </div>`;
    $("#openActiveThink").addEventListener("click", () => { state.selectedThinkJobId = thinkJob.id; showView("think"); });
    return;
  }
  if (!job) {
    $("#activeJobCard").innerHTML = emptyState(t("GPU 目前閒置，可以建立新任務。"));
    $("#statActiveJob").textContent = t("目前閒置");
    return;
  }
  $("#statActiveJob").textContent = `${t(statusNames[job.status])} · ${job.request.output_name}`;
  $("#activeJobCard").innerHTML = `<div class="active-job">
    <span class="status-badge ${job.status}">${t(statusNames[job.status])}</span>
    <h3>${escapeHtml(job.request.output_name)}</h3>
    <p>${escapeHtml(job.request.model)}<br>${escapeHtml(job.request.dataset)}</p>
    <button class="primary" id="openActiveJob">${t("查看即時日誌")}</button>
  </div>`;
  $("#openActiveJob").addEventListener("click", () => { state.selectedJobId = job.id; showView("jobs"); });
}

async function loadJobs(pollSelected = true) {
  try {
    state.jobs = await api("/api/jobs");
    $("#jobCount").textContent = state.jobs.length;
    $("#statJobs").textContent = state.jobs.length;
    renderJobs();
    renderHistoryOptions();
    if (state.selectedJobId) selectJob(state.selectedJobId, false, pollSelected);
  } catch (error) { toast(error.message, true); }
}

function renderJobs() {
  const list = $("#jobList");
  if (!state.jobs.length) {
    list.innerHTML = emptyState(t("尚無任務。從「建立訓練」開始。"));
    return;
  }
  list.innerHTML = state.jobs.map((job) => `<button class="job-card ${job.id === state.selectedJobId ? "selected" : ""}" data-job-id="${job.id}">
    <div class="job-card-top"><strong>${escapeHtml(job.request.output_name)}</strong><span class="status-badge ${job.status}">${t(statusNames[job.status])}</span></div>
    <small>${escapeHtml(job.request.model)}</small>
    <div class="job-card-meta"><span>${formatDate(job.created_at)}</span><span>${duration(job)}</span></div>
  </button>`).join("");
  $$(".job-card").forEach((card) => card.addEventListener("click", () => selectJob(card.dataset.jobId)));
}

function selectJob(jobId, resetLog = true, startPolling = true) {
  const job = state.jobs.find((item) => item.id === jobId);
  if (!job) return;
  state.selectedJobId = jobId;
  renderJobs();
  $("#selectedStatus").className = `status-badge ${job.status}`;
  $("#selectedStatus").textContent = t(statusNames[job.status]);
  $("#selectedTitle").textContent = job.request.output_name;
  $("#jobMeta").textContent = `${job.id} · ${duration(job)}${job.error ? ` · ${tServer(job.error)}` : ""}`;
  $("#cancelButton").hidden = !["queued", "running"].includes(job.status);
  $("#retryButton").hidden = !["failed", "cancelled"].includes(job.status);
  $("#loadConfigButton").hidden = false;
  if (resetLog) {
    state.logOffset = 0;
    $("#console").textContent = "";
  }
  if (startPolling) pollLog();
}

// 伺服器每次最多回傳 256 KB，所以要一直讀到檔尾；已結束的任務不會再輪詢，只讀一次會少後半段。
// 回傳 false 表示讀取期間已改選別的任務或重新載入，由新的那次接手。
async function readLogToEnd(path, element, positionElement, selectedKey, offsetKey) {
  const jobId = state[selectedKey];
  for (;;) {
    const start = state[offsetKey];
    const result = await api(`${path}/${jobId}/log?offset=${start}`);
    if (state[selectedKey] !== jobId || state[offsetKey] !== start) return false;
    const stickToBottom = element.scrollTop + element.clientHeight >= element.scrollHeight - 32;
    if (result.content) element.append(result.content);
    state[offsetKey] = result.offset;
    positionElement.textContent = formatBytes(result.offset);
    if (stickToBottom) element.scrollTop = element.scrollHeight;
    if (!result.content || result.offset <= start) return true;
  }
}

async function pollLog() {
  clearTimeout(state.logTimer);
  if (!state.selectedJobId) return;
  try {
    if (!await readLogToEnd("/api/jobs", $("#console"), $("#logPosition"), "selectedJobId", "logOffset")) return;
  } catch (error) { /* selected job may have been refreshed */ }
  const job = state.jobs.find((item) => item.id === state.selectedJobId);
  if (job && ["queued", "running"].includes(job.status)) state.logTimer = setTimeout(async () => { await loadJobs(false); pollLog(); }, 1800);
}

async function loadAdapters() {
  try {
    state.adapters = await api("/api/adapters");
    $("#adapterCount").textContent = state.adapters.length;
    $("#statAdapters").textContent = state.adapters.length;
    renderAdapters();
  } catch (error) { toast(error.message, true); }
}

function renderAdapters() {
  const library = $("#adapterLibrary");
  if (!state.adapters.length) {
    library.innerHTML = emptyState(t("尚無已完成的 adapter。"));
    return;
  }
  library.innerHTML = state.adapters.map((adapter) => `<article class="adapter-card">
    <div class="adapter-card-head"><h2>${escapeHtml(adapter.name)}</h2><span class="status-badge completed">READY</span></div>
    <dl>
      <div><dt>Base model</dt><dd>${escapeHtml(adapter.base_model || "—")}</dd></div>
      <div><dt>LoRA rank</dt><dd>${escapeHtml(adapter.lora_r ?? "—")}</dd></div>
      <div><dt>${t("大小")}</dt><dd>${formatBytes(adapter.size)}</dd></div>
      <div><dt>${t("完成時間")}</dt><dd>${formatDate(adapter.modified_at)}</dd></div>
    </dl>
    <div class="path-box"><code title="${escapeHtml(adapter.path)}">${escapeHtml(adapter.path)}</code><button class="copy-button" data-copy="${escapeHtml(adapter.path)}">${t("複製")}</button></div>
  </article>`).join("");
  $$(".copy-button").forEach((button) => button.addEventListener("click", async () => {
    await navigator.clipboard.writeText(button.dataset.copy);
    toast(t("已複製 adapter 路徑"));
  }));
}

function gpuBusy() {
  return Boolean(state.health?.active_job || state.health?.active_think_job?.kind === "generate");
}

// ---------------------------------------------------------------------------
// Unsloth 版本：映像檔內建 + A/B slot（unsloth 與 unsloth_zoo 成對處理）
// ---------------------------------------------------------------------------
const unslothSlotOrder = ["image", "A", "B"];
const unslothSlotNames = { image: "映像檔內建", A: "Slot A", B: "Slot B" };
const patchStatusNames = { applied: "已套用", included_upstream: "上游已包含" };
const versionButtonLabels = {
  check: ["檢查更新", "檢查中..."],
  update: ["更新至最新版", "更新中，可能需要數分鐘..."],
  rollback: ["退回上一個版本", "退回中..."],
};

function slotName(slot) {
  return t(unslothSlotNames[slot] || String(slot ?? "—"));
}

function unslothComponentNames(version) {
  const names = (version?.components || []).map((item) => item?.name).filter(Boolean);
  return names.length ? names : ["unsloth", "unsloth_zoo"];
}

function unslothSlotMeta(version, slot) {
  return slot === "A" || slot === "B" ? version?.slots?.[slot] || null : null;
}

// 純文字描述，給 confirm 與提示用（不進 innerHTML）
function unslothSlotLabel(version, slot) {
  if (!slot) return t("上一個版本");
  if (slot === "image") {
    const core = version?.image_versions?.unsloth;
    return core ? t("映像檔內建（unsloth {version}）", { version: core }) : t("映像檔內建");
  }
  const core = unslothSlotMeta(version, slot)?.components?.unsloth;
  const detail = [core?.version, core?.short_commit].filter(Boolean).join(" · ");
  return detail ? t("{slot}（unsloth {version}）", { slot: slotName(slot), version: detail }) : slotName(slot);
}

// 更新會建置到沒在使用的 slot，由伺服器回報是哪一個
function unslothUpdateTarget(version) {
  return unslothSlotOrder.includes(version?.update_target) ? version.update_target : null;
}

function unslothActiveKey(version) {
  const slot = version?.active_slot;
  const meta = unslothSlotMeta(version, slot);
  if (!meta) return String(slot);
  return [slot, ...unslothComponentNames(version).map((name) => meta.components?.[name]?.commit || "")].join(":");
}

function setUnslothVersion(version) {
  state.unslothVersion = version;
  if (version && ("latest" in version || "update_available" in version)) {
    state.unslothRemote = {
      latest: version.latest || {},
      updateAvailable: Boolean(version.update_available),
      basis: unslothActiveKey(version),
      checkedAt: new Date(),
    };
  }
}

// 遠端檢查只對當時啟用的版本有效；切換後只有目前 slot 正好是遠端最新 commit 時才能確定不必更新
function unslothRemoteState(version) {
  const remote = state.unslothRemote;
  if (!remote || !version) return null;
  if (unslothActiveKey(version) === remote.basis) return { ...remote, known: true };
  const meta = unslothSlotMeta(version, version.active_slot);
  const upToDate = Boolean(meta) && unslothComponentNames(version).every((name) => {
    const latest = remote.latest[name]?.commit;
    return latest && meta.components?.[name]?.commit === latest;
  });
  return { ...remote, updateAvailable: false, known: upToDate };
}

async function loadUnslothVersion({ checkRemote = false, quiet = false } = {}) {
  try {
    setUnslothVersion(await api(`/api/unsloth/version${checkRemote ? "?check_remote=true" : ""}`));
    renderUnslothVersion();
    renderSidebarVersions();
    if (checkRemote) {
      const version = state.unslothVersion;
      if (!version.available) toast(tServer(version.error) || t("Unsloth 版本管理無法使用"), true);
      else toast(version.update_available ? t("偵測到新版本，可以更新") : t("已是上游最新版本"));
    }
  } catch (error) {
    if (quiet) return;
    if (checkRemote) {
      toast(t("無法檢查上游版本：{error}", { error: error.message }), true);
      return;
    }
    setText("#unslothVersionNotice", () => t("無法讀取版本資訊：{error}", { error: tServer(error.raw ?? error.message) }));
    toast(error.message, true);
  }
}

function setVersionButton(selector, kind, disabled) {
  const button = $(selector);
  const running = state.unslothBusy?.kind === kind;
  button.disabled = disabled;
  button.classList.toggle("is-busy", running);
  button.setAttribute("aria-busy", String(running));
  button.textContent = t(versionButtonLabels[kind][running ? 1 : 0]);
}

function renderUnslothVersion() {
  const version = state.unslothVersion;
  const busy = Boolean(state.unslothBusy);
  const gpu = gpuBusy();
  state.unslothRenderedGpuBusy = gpu;
  const available = Boolean(version?.available);
  // version.busy：伺服器上有版本操作在跑，但不是這個分頁送出的（例如更新途中重新整理了頁面）
  const locked = busy || gpu || !available || Boolean(version?.busy);
  const remote = available ? unslothRemoteState(version) : null;

  $("#refreshVersionButton").disabled = busy;
  setVersionButton("#checkVersionButton", "check", busy || Boolean(version && !available));
  setVersionButton("#updateVersionButton", "update", locked || !(remote?.updateAvailable || version.patch_update_available));
  setVersionButton("#rollbackVersionButton", "rollback", locked || !version.rollback_available);
  if (!version) return;

  $("#unslothVersionNotice").textContent = unslothNotice(version);
  if (!available) {
    $("#unslothSummary").innerHTML = `<div class="version-commit"><span>${t("下一個訓練任務使用")}</span><strong>—</strong><small>${t("版本管理無法使用")}</small></div>`;
    $("#unslothSlots").innerHTML = emptyState(t("無法讀取 slot 狀態。"));
    $("#unslothPatches").innerHTML = emptyState(t("無法讀取受管 patch。"));
    $("#unslothActionHint").textContent = "";
    return;
  }
  $("#unslothActionHint").textContent = unslothActionHint(version, remote);
  renderUnslothSummary(version, remote);
  renderUnslothSlots(version, locked);
  renderUnslothPatches(version);
}

function unslothNotice(version) {
  if (!version.available) return tServer(version.error) || t("Unsloth 版本管理無法使用。");
  if (state.unslothBusy?.kind === "update") {
    return t("正在更新：抓取 unsloth 與 unsloth_zoo 的最新 main、建置、套用 patch 並執行 import 測試。第一次可能需要數分鐘，完成前無法進行其他操作。");
  }
  if (version.busy && !state.unslothBusy) return t("伺服器正在更新或切換 Unsloth 版本，完成前無法進行其他操作；稍後按「重新整理」查看結果。");
  if (state.unslothActionError) return t("上一次操作失敗，目前使用的版本沒有改變：{error}", { error: tServer(state.unslothActionError) });
  if (gpuBusy()) return t("GPU 任務執行中；為避免影響進行中的任務，暫時無法更新或切換版本。");
  if (version.patch_update_available) return t("patch 有變動，更新後會以新的 patch 重建。");
  if (version.rollback_available && version.previous_slot) return t("可退回上一個版本：{version}。", { version: unslothSlotLabel(version, version.previous_slot) });
  return t("更新會建置到沒在使用的 slot，通過 import 測試才會啟用，失敗時版本不變。切換在下一個訓練任務生效，已完成的訓練不受影響。");
}

function unslothActionHint(version, remote) {
  if (!remote?.updateAvailable && !version.patch_update_available) {
    return remote?.known ? "" : t("先按「檢查更新」確認上游有沒有新版本。");
  }
  const target = unslothUpdateTarget(version);
  const built = ["A", "B"].filter((slot) => unslothSlotMeta(version, slot));
  if (target) {
    return built.includes(target)
      ? t("更新會建置到 {slot}，並覆蓋其中現有的版本。", { slot: slotName(target) })
      : t("更新會建置到 {slot}。", { slot: slotName(target) });
  }
  return built.length ? t("更新會建置到 Slot A 或 Slot B，可能覆蓋其中現有的版本。") : t("更新會建置到 Slot A 或 Slot B。");
}

function renderUnslothSummary(version, remote) {
  const slot = version.active_slot;
  const meta = unslothSlotMeta(version, slot);
  const switched = version.updated_at ? t("切換於 {time}", { time: formatDate(version.updated_at) }) : t("尚未切換過");
  const cells = [`<div class="version-commit"><span>${t("下一個訓練任務使用")}</span><strong>${escapeHtml(slotName(slot))}</strong><small>${escapeHtml(switched)}</small></div>`];
  unslothComponentNames(version).forEach((name) => {
    if (slot === "image") {
      cells.push(`<div class="version-meta"><span>${escapeHtml(name)}</span><strong>${escapeHtml(version.image_versions?.[name] || t("版本未知"))}</strong><small>${t("映像檔內建，沒有 commit 資訊")}</small></div>`);
      return;
    }
    const component = meta?.components?.[name];
    const head = [component?.version, component?.short_commit].filter(Boolean).join(" · ") || "—";
    cells.push(`<div class="version-meta"><span>${escapeHtml(name)}</span><strong title="${escapeHtml(head)}">${escapeHtml(head)}</strong><small title="${escapeHtml(component?.subject || "")}">${escapeHtml(component?.subject || "—")}</small><small>${escapeHtml(formatDate(component?.committed_at))}</small></div>`);
  });
  cells.push(unslothRemoteCell(version, remote));
  $("#unslothSummary").innerHTML = cells.join("");
}

function unslothRemoteCell(version, remote) {
  const branches = [...new Set((version.components || []).map((item) => item?.branch).filter(Boolean))];
  const label = t("上游最新版（{branch}）", { branch: branches.join(" / ") || "main" });
  if (!remote) {
    return `<div class="version-meta"><span>${escapeHtml(label)}</span><strong>${t("尚未檢查")}</strong><small>${t("按「檢查更新」向上游查詢最新 commit")}</small></div>`;
  }
  const meta = unslothSlotMeta(version, version.active_slot);
  const lines = unslothComponentNames(version).map((name) => {
    const latest = remote.latest[name];
    const current = meta?.components?.[name]?.commit;
    const newer = Boolean(latest?.commit && current && current !== latest.commit);
    return `<small>${escapeHtml(name)} ${escapeHtml(latest?.short_commit || "—")}${newer ? t("（有新 commit）") : ""}</small>`;
  }).join("");
  const status = t(!remote.known ? "版本已切換，請重新檢查" : remote.updateAvailable ? "有新版本可更新" : "已是最新版本");
  return `<div class="version-meta"><span>${escapeHtml(label)}</span><strong>${status}</strong>${lines}<small>${escapeHtml(t("檢查於 {time}", { time: formatDate(remote.checkedAt) }))}</small></div>`;
}

function unslothComponentHtml(name, component) {
  if (!component) {
    return `<section class="slot-component"><div class="slot-component-head"><code>${escapeHtml(name)}</code><span>—</span></div></section>`;
  }
  const patches = Array.isArray(component.patches) ? component.patches : [];
  const patchHtml = patches.length
    ? `<ul class="patch-list">${patches.map((patch) => {
      const status = patch?.status;
      return `<li><code title="${escapeHtml(patch?.name)}">${escapeHtml(patch?.name)}</code><span class="status-badge${status === "applied" ? " completed" : ""}">${escapeHtml(t(patchStatusNames[status] || status || "—"))}</span></li>`;
    }).join("")}</ul>`
    : `<p class="slot-note">${t("沒有套用 patch")}</p>`;
  return `<section class="slot-component">
    <div class="slot-component-head"><code>${escapeHtml(name)}</code><span>${escapeHtml(component.version || "—")}</span></div>
    <p class="slot-subject" title="${escapeHtml(component.subject || "")}">${escapeHtml(component.subject || "—")}</p>
    <div class="slot-component-meta"><span title="${escapeHtml(component.commit || "")}">${escapeHtml(component.short_commit || "—")}</span><span>${escapeHtml(formatDate(component.committed_at))}</span></div>
    ${patchHtml}
  </section>`;
}

function renderUnslothSlots(version, locked) {
  const names = unslothComponentNames(version);
  $("#unslothSlots").innerHTML = unslothSlotOrder.map((slot) => {
    const active = version.active_slot === slot;
    const meta = unslothSlotMeta(version, slot);
    const exists = slot === "image" || Boolean(meta);
    const badges = [
      active ? `<span class="status-badge completed">${t("使用中")}</span>` : "",
      version.previous_slot === slot ? `<span class="status-badge">${t("上一個版本")}</span>` : "",
      exists ? "" : `<span class="status-badge">${t("尚未建置")}</span>`,
    ].join("");
    let body;
    if (slot === "image") {
      body = `<dl class="slot-versions">${names.map((name) => `<div><dt>${escapeHtml(name)}</dt><dd>${escapeHtml(version.image_versions?.[name] || t("版本未知"))}</dd></div>`).join("")}</dl>`;
    } else if (meta) {
      body = names.map((name) => unslothComponentHtml(name, meta.components?.[name])).join("");
    } else {
      body = emptyState(t("尚未建置。「更新至最新版」會建置到沒在使用的 slot。"));
    }
    const activating = state.unslothBusy?.kind === "activate" && state.unslothBusy.slot === slot;
    const button = exists && !active
      ? `<button class="secondary${activating ? " is-busy" : ""}" data-activate-slot="${escapeHtml(slot)}" aria-busy="${activating}"${locked ? " disabled" : ""}>${activating ? t("切換中...") : t("啟用")}</button>`
      : "";
    const foot = slot === "image" ? t("隨 Docker 映像檔安裝，重建映像檔才會改變") : meta ? t("建置於 {time}", { time: formatDate(meta.built_at) }) : "";
    return `<article class="slot-card${active ? " active" : ""}">
      <div class="slot-card-head"><h2>${escapeHtml(slotName(slot))}</h2><div class="slot-badges">${badges}</div></div>
      ${body}
      ${foot || button ? `<div class="slot-card-foot"><small>${escapeHtml(foot)}</small>${button}</div>` : ""}
    </article>`;
  }).join("");
}

function renderUnslothPatches(version) {
  const patches = version.patches || {};
  const names = [...new Set([...unslothComponentNames(version), ...Object.keys(patches)])];
  const total = names.reduce((sum, name) => sum + (Array.isArray(patches[name]) ? patches[name].length : 0), 0);
  if (!total) {
    $("#unslothPatches").innerHTML = emptyState(t("目前沒有受管 patch。"));
    return;
  }
  $("#unslothPatches").innerHTML = names.map((name) => {
    const files = Array.isArray(patches[name]) ? patches[name] : [];
    const list = files.length
      ? `<ul class="patch-list">${files.map((file) => `<li><code title="${escapeHtml(file)}">${escapeHtml(file)}</code></li>`).join("")}</ul>`
      : `<p class="slot-note">${t("沒有 patch")}</p>`;
    return `<div class="patch-group"><div class="patch-group-head"><code>${escapeHtml(name)}</code><span>${t("{n} 個", { n: files.length })}</span></div>${list}</div>`;
  }).join("");
}

function activeUnslothLabel() {
  const version = state.unslothVersion;
  if (!version?.available) return null;
  const slot = version.active_slot;
  if (slot === "A" || slot === "B") {
    const core = unslothSlotMeta(version, slot)?.components?.unsloth;
    return t("{version}（{slot}）", { version: core?.version || core?.short_commit || "—", slot: slotName(slot) });
  }
  return version.image_versions?.unsloth || null;
}

function renderSidebarVersions() {
  if (!state.system) return;
  const versions = state.system.versions || {};
  $("#sidebarVersions").textContent = `Unsloth ${activeUnslothLabel() || versions.unsloth || "—"} · TRL ${versions.trl || "—"}`;
}

async function checkUnslothUpdate() {
  if (state.unslothBusy) return;
  state.unslothBusy = { kind: "check" };
  state.unslothActionError = null;
  renderUnslothVersion();
  try { await loadUnslothVersion({ checkRemote: true }); }
  finally {
    state.unslothBusy = null;
    renderUnslothVersion();
  }
}

async function versionAction(busy, path, payload, confirmMessage) {
  if (state.unslothBusy || gpuBusy()) return;
  if (!window.confirm(confirmMessage)) return;
  state.unslothBusy = busy;
  state.unslothActionError = null;
  renderUnslothVersion();
  try {
    const result = await api(path, { method: "POST", body: JSON.stringify(payload) });
    setUnslothVersion(result);
    toast(tServer(result.message) || (result.changed ? t("版本已切換") : t("版本沒有變更")));
  } catch (error) {
    state.unslothActionError = error.raw ?? error.message;
    toast(error.message, true);
    await loadUnslothVersion({ quiet: true }); // 失敗後重新讀取實際狀態
  } finally {
    state.unslothBusy = null;
    renderUnslothVersion();
    renderSidebarVersions();
  }
}

function updateUnsloth() {
  const version = state.unslothVersion;
  const target = unslothUpdateTarget(version);
  const where = target ? slotName(target) : t("Slot A 或 Slot B（由伺服器挑沒在使用的）");
  const overwrite = target && unslothSlotMeta(version, target)
    ? `\n${t("{slot} 現有的版本會被覆蓋：{version}。", { slot: slotName(target), version: unslothSlotLabel(version, target) })}`
    : "";
  versionAction(
    { kind: "update" },
    "/api/unsloth/version/update",
    { confirmation: "UPDATE" },
    `${t("確定把 unsloth 與 unsloth_zoo 更新至上游最新版？")}\n\n${t("會建置到 {slot}，套用受管 patch 並通過 import 測試後才啟用；失敗時目前版本不變。", { slot: where })}${overwrite}\n${t("第一次可能需要數分鐘。")}`,
  );
}

function rollbackUnsloth() {
  const version = state.unslothVersion;
  versionAction(
    { kind: "rollback" },
    "/api/unsloth/version/rollback",
    { confirmation: "ROLLBACK" },
    t("確定退回「{version}」？下一個訓練任務起生效。", { version: unslothSlotLabel(version, version?.previous_slot) }),
  );
}

function activateUnslothSlot(slot) {
  if (!unslothSlotOrder.includes(slot)) return;
  versionAction(
    { kind: "activate", slot },
    "/api/unsloth/version/activate",
    { confirmation: "ACTIVATE", slot },
    t("確定改用「{version}」？下一個訓練任務起生效，不需重建映像檔。", { version: unslothSlotLabel(state.unslothVersion, slot) }),
  );
}

async function submitTraining(event) {
  event.preventDefault();
  const button = $("#submitButton");
  button.disabled = true;
  setText(`#${button.id}`, () => t("建立任務中..."));
  try {
    const job = await api("/api/jobs", { method: "POST", body: JSON.stringify(serializeForm(event.currentTarget)) });
    state.selectedJobId = job.id;
    toast(t("訓練任務已建立"));
    await Promise.all([loadHealth(), loadJobs()]);
    showView("jobs");
  } catch (error) { toast(error.message, true); }
  finally { button.disabled = false; setText("#submitButton", () => t("開始訓練")); }
}

async function cancelSelected() {
  if (!state.selectedJobId || !window.confirm(t("確定要取消目前訓練？已儲存的 checkpoint 會保留。"))) return;
  try {
    await api(`/api/jobs/${state.selectedJobId}/cancel`, { method: "POST" });
    toast(t("已送出取消指令"));
    await Promise.all([loadJobs(), loadHealth(), loadSystem()]);
  } catch (error) { toast(error.message, true); }
}

async function retrySelected() {
  if (!state.selectedJobId) return;
  try {
    await api(`/api/jobs/${state.selectedJobId}/retry`, { method: "POST" });
    state.logOffset = 0;
    $("#console").textContent = "";
    toast(t("任務已重新排入，將自動使用可用 checkpoint"));
    await Promise.all([loadJobs(), loadHealth()]);
  } catch (error) { toast(error.message, true); }
}

// ---------------------------------------------------------------------------
// 推理補完：用底模（經 Ollama）替資料集補上 think 推理
// ---------------------------------------------------------------------------
const thinkStatusNames = { queued: "排隊中", running: "執行中", completed: "已完成", failed: "失敗", cancelled: "已取消" };
const thinkKindNames = { generate: "產生推理", build: "組出 train.jsonl" };

function serializeThinkForm(form) {
  const data = Object.fromEntries(new FormData(form).entries());
  ["samples", "parallel", "seed", "num_ctx", "num_predict", "retry_on_length", "min_think_chars", "max_think_chars", "min_content_chars"].forEach((key) => { data[key] = Number.parseInt(data[key], 10); });
  return data;
}

async function checkOllama() {
  const url = $("#thinkForm").elements.ollama_url.value.trim();
  const backend = $("#thinkForm").elements.api.value;
  const apiKey = $("#thinkForm").elements.api_key.value.trim();
  const button = $("#ollamaCheckButton");
  button.disabled = true;
  setText("#ollamaCheckButton", () => t("連線中..."));
  try {
    const result = await api(`/api/think/ollama?url=${encodeURIComponent(url)}&api=${encodeURIComponent(backend)}`, {
      headers: apiKey ? { "X-Inference-Api-Key": apiKey } : {},
    });
    $("#ollamaModels").innerHTML = result.models.map((model) => `<option value="${escapeHtml(model.name)}"></option>`).join("");
    setText("#ollamaStatus", () => t("已連線 {url}（{backend}），{n} 個模型可從下拉選單挑選", {
      url: result.url, backend: backend === "openai" ? t("OpenAI 相容 /v1") : "Ollama", n: result.models.length,
    }));
    toast(t("連線成功，{n} 個模型", { n: result.models.length }));
  } catch (error) {
    setText("#ollamaStatus", () => tServer(error.raw ?? error.message));
    toast(error.message, true);
  } finally {
    button.disabled = false;
    setText("#ollamaCheckButton", () => t("測試連線"));
  }
}

async function submitThinkGenerate(event) {
  event.preventDefault();
  const button = $("#thinkSubmitButton");
  button.disabled = true;
  setText(`#${button.id}`, () => t("建立任務中..."));
  try {
    const job = await api("/api/think/generate", { method: "POST", body: JSON.stringify(serializeThinkForm(event.currentTarget)) });
    state.selectedThinkJobId = job.id;
    toast(t("推理補完任務已建立，日誌每 10 筆更新一次"));
    await Promise.all([loadHealth(), loadThinkJobs()]);
  } catch (error) { toast(error.message, true); }
  finally { button.disabled = false; setText("#thinkSubmitButton", () => t("開始產生")); }
}

async function buildThinkDataset(name) {
  const form = $("#thinkForm");
  const payload = {
    output_name: name,
    min_think_chars: Number.parseInt(form.elements.min_think_chars.value, 10),
    max_think_chars: Number.parseInt(form.elements.max_think_chars.value, 10),
    min_content_chars: Number.parseInt(form.elements.min_content_chars.value, 10),
    only_with_think: $("#thinkOnlyWithThink").checked,
  };
  try {
    const job = await api("/api/think/build", { method: "POST", body: JSON.stringify(payload) });
    state.selectedThinkJobId = job.id;
    toast(t("開始組 train.jsonl"));
    await loadThinkJobs();
  } catch (error) { toast(error.message, true); }
}

function useThinkDataset(path) {
  setFormValue("dataset", path);
  setFormValue("dataset_config", "");
  setFormValue("dataset_split", "train");
  setFormValue("dataset_format", "messages");
  setFormValue("max_samples", 0);
  setFormValue("empty_think", "mask");
  updateDatasetFields();
  updateSummary();
  showView("create");
  toast(t("已帶入資料集：messages 格式、空 think 遮罩不計 loss，其餘參數請自行調整"));
}

async function loadThinkJobs(pollSelected = true) {
  try {
    state.thinkJobs = await api("/api/think/jobs");
    renderThinkJobs();
    renderThinkHistoryOptions();
    if (state.selectedThinkJobId) selectThinkJob(state.selectedThinkJobId, false, pollSelected);
  } catch (error) { toast(error.message, true); }
}

function setThinkFormValue(name, value) {
  const input = $("#thinkForm").elements[name];
  if (!input) return;
  if (input.type === "checkbox") { input.checked = Boolean(value); return; }
  input.value = value ?? "";
}

function applyThinkJobConfig(jobId) {
  const job = state.thinkJobs.find((item) => item.id === jobId);
  if (!job?.request) { toast(t("找不到該任務的設定"), true); return; }
  if (job.kind === "generate") {
    // 加上思考強度之前的任務沒有這個欄位，等於預設
    Object.entries({ think_level: "default", ...job.request }).forEach(([key, value]) => setThinkFormValue(key, value));
  } else {
    setThinkFormValue("output_name", job.request.output_name);
    setThinkFormValue("min_think_chars", job.request.min_think_chars);
    setThinkFormValue("max_think_chars", job.request.max_think_chars);
    setThinkFormValue("min_content_chars", job.request.min_content_chars);
    $("#thinkOnlyWithThink").checked = Boolean(job.request.only_with_think);
  }
  const select = $("#thinkHistorySelect");
  if (select && state.thinkJobs.some((item) => item.id === jobId && item.kind === "generate")) select.value = jobId;
  $("#thinkForm").scrollIntoView({ behavior: "smooth", block: "start" });
  toast(t("已載入「{name}」的設定，可調整後重新送出", { name: `${t(thinkKindNames[job.kind] || job.kind)} · ${job.request.output_name}` }));
}

function renderThinkHistoryOptions() {
  const loader = $("#thinkHistoryLoader");
  const select = $("#thinkHistorySelect");
  const generateJobs = state.thinkJobs.filter((job) => job.kind === "generate");
  if (!generateJobs.length) { loader.hidden = true; return; }
  const previous = select.value;
  select.innerHTML = generateJobs.map((job) => {
    const label = `${job.request.output_name} · ${job.request.mode} · ${t("{n} 筆", { n: formatNumber(job.request.samples) })} · ${formatDate(job.created_at)} · ${t(thinkStatusNames[job.status])}`;
    return `<option value="${job.id}">${escapeHtml(label)}</option>`;
  }).join("");
  if (generateJobs.some((job) => job.id === previous)) select.value = previous;
  loader.hidden = false;
}

function thinkProgressHtml(job) {
  const progress = job.progress;
  if (!progress || !progress.total) return "";
  const percent = Math.min(100, Math.round(progress.done / progress.total * 100));
  return `<div class="meter"><span style="width:${percent}%"></span></div><small>${t("{done} / {total}（{percent}%）", { done: formatNumber(progress.done), total: formatNumber(progress.total), percent })}</small>`;
}

function renderThinkJobs() {
  const list = $("#thinkJobList");
  if (!state.thinkJobs.length) {
    list.innerHTML = emptyState(t("尚無推理補完任務。"));
    return;
  }
  list.innerHTML = state.thinkJobs.map((job) => {
    const detail = job.kind === "generate"
      ? `${job.request.mode} · ${job.request.ollama_model} · ${t("{n} 筆", { n: formatNumber(job.request.samples) })}`
      : `${t("推理 {min} 到 {max} 字", { min: job.request.min_think_chars, max: job.request.max_think_chars || "∞" })}${job.request.only_with_think ? ` · ${t("只含推理")}` : ""}`;
    return `<button class="job-card ${job.id === state.selectedThinkJobId ? "selected" : ""}" data-think-id="${job.id}">
      <div class="job-card-top"><strong>${escapeHtml(t(thinkKindNames[job.kind] || job.kind))} · ${escapeHtml(job.request.output_name)}</strong><span class="status-badge ${job.status}">${t(thinkStatusNames[job.status])}</span></div>
      <small>${escapeHtml(detail)}</small>
      ${thinkProgressHtml(job)}
      <div class="job-card-meta"><span>${formatDate(job.created_at)}</span><span>${duration(job)}</span></div>
    </button>`;
  }).join("");
  $$("[data-think-id]").forEach((card) => card.addEventListener("click", () => selectThinkJob(card.dataset.thinkId)));
}

function selectThinkJob(jobId, resetLog = true, startPolling = true) {
  const job = state.thinkJobs.find((item) => item.id === jobId);
  if (!job) return;
  state.selectedThinkJobId = jobId;
  renderThinkJobs();
  $("#thinkStatus").className = `status-badge ${job.status}`;
  $("#thinkStatus").textContent = t(thinkStatusNames[job.status]);
  $("#thinkTitle").textContent = `${t(thinkKindNames[job.kind] || job.kind)} · ${job.request.output_name}`;
  $("#thinkMeta").textContent = `${job.id} · ${duration(job)}${job.error ? ` · ${tServer(job.error)}` : ""}`;
  $("#thinkCancelButton").hidden = !["queued", "running"].includes(job.status);
  $("#thinkLoadConfigButton").hidden = false;
  if (resetLog) {
    state.thinkLogOffset = 0;
    $("#thinkConsole").textContent = "";
  }
  if (startPolling) pollThinkLog();
}

async function pollThinkLog() {
  clearTimeout(state.thinkLogTimer);
  if (!state.selectedThinkJobId) return;
  try {
    if (!await readLogToEnd("/api/think/jobs", $("#thinkConsole"), $("#thinkLogPosition"), "selectedThinkJobId", "thinkLogOffset")) return;
  } catch (error) { /* job list may have been refreshed */ }
  const job = state.thinkJobs.find((item) => item.id === state.selectedThinkJobId);
  if (job && ["queued", "running"].includes(job.status)) {
    state.thinkLogTimer = setTimeout(async () => { await loadThinkJobs(false); pollThinkLog(); }, 2500);
  } else {
    loadThinkDatasets();
  }
}

async function cancelThinkJob() {
  if (!state.selectedThinkJobId || !window.confirm(t("確定要取消？已完成的樣本會保留，之後用同一個輸出名稱可以續跑。"))) return;
  try {
    await api(`/api/think/jobs/${state.selectedThinkJobId}/cancel`, { method: "POST" });
    toast(t("已送出取消指令"));
    await Promise.all([loadThinkJobs(), loadHealth()]);
  } catch (error) { toast(error.message, true); }
}

async function loadThinkDatasets() {
  try {
    state.thinkDatasets = await api("/api/think/datasets");
    renderThinkDatasets();
  } catch (error) { toast(error.message, true); }
}

function renderThinkDatasets() {
  const box = $("#thinkDatasets");
  if (!state.thinkDatasets.length) {
    box.innerHTML = emptyState(t("尚無資料集，先在上方產生推理。"));
    return;
  }
  box.innerHTML = state.thinkDatasets.map((item) => {
    const stats = item.build_stats || {};
    const built = Number.isFinite(item.train_rows);
    const withThink = Number.isFinite(stats.with_think) ? formatNumber(stats.with_think) : "—";
    const source = item.meta?.dataset || "";
    return `<article class="adapter-card">
      <div class="adapter-card-head"><h2>${escapeHtml(item.name)}</h2><span class="status-badge ${built ? "completed" : "queued"}">${built ? "READY" : t("未組")}</span></div>
      <dl>
        <div><dt>${t("來源")}</dt><dd title="${escapeHtml(source)}">${escapeHtml(source.split("/").pop() || "—")}</dd></div>
        <div><dt>${t("模式")}</dt><dd>${escapeHtml(item.meta?.mode || "—")} · ${escapeHtml(item.meta?.turn || "—")}</dd></div>
        <div><dt>${t("思考強度")}</dt><dd>${escapeHtml(!item.meta?.think_level || item.meta.think_level === "default" ? t("預設") : item.meta.think_level)}</dd></div>
        <div><dt>${t("已生成")}</dt><dd>${t("{n} 筆", { n: formatNumber(item.generated_rows || 0) })}</dd></div>
        <div><dt>train.jsonl</dt><dd>${built ? t("{n} 筆，含推理 {think}", { n: formatNumber(item.train_rows), think: withThink }) : t("尚未組出")}</dd></div>
        <div><dt>${t("更新")}</dt><dd>${formatDate(item.train_at || item.generated_at)}</dd></div>
      </dl>
      <div class="path-box"><code title="${escapeHtml(item.path)}">${escapeHtml(item.path)}</code><button class="copy-button copy-think-path" data-copy="${escapeHtml(item.path)}">${t("複製")}</button></div>
      <div class="card-actions"><button class="secondary" data-build="${escapeHtml(item.name)}">${t("組出 train.jsonl")}</button><button class="primary" data-use="${escapeHtml(item.path)}" ${built ? "" : "disabled"}>${t("用它建立訓練")}</button></div>
    </article>`;
  }).join("");
  $$(".copy-think-path").forEach((button) => button.addEventListener("click", async () => {
    await navigator.clipboard.writeText(button.dataset.copy);
    toast(t("已複製資料集路徑"));
  }));
  $$("[data-build]").forEach((button) => button.addEventListener("click", () => buildThinkDataset(button.dataset.build)));
  $$("[data-use]").forEach((button) => button.addEventListener("click", () => useThinkDataset(button.dataset.use)));
}

function renderLanguageOptions() {
  $("#languageSelect").innerHTML = Object.entries(LANGUAGES).map(([code, { name }]) => `<option value="${code}">${name}</option>`).join("");
}

// 由程式產生的內容從現有的 state 重畫，不重新讀取，也不動表單裡填的值
function renderAll() {
  datasetPage.render();
  updateDatasetFields();
  updateSummary();
  if (state.system) renderSystem();
  if (state.health) renderActiveJob();
  renderJobs();
  renderHistoryOptions();
  if (state.selectedJobId) selectJob(state.selectedJobId, false, false);
  renderAdapters();
  renderUnslothVersion();
  renderThinkJobs();
  renderThinkHistoryOptions();
  if (state.selectedThinkJobId) selectThinkJob(state.selectedThinkJobId, false, false);
  renderThinkDatasets();
}

async function changeLanguage(language) {
  try {
    if (await loadLanguage(language, true)) renderAll();
  } catch (error) {
    toast(t("無法載入語言檔：{error}", { error: error.message }), true);
  }
  $("#languageSelect").value = i18n.language;
}

function bindEvents() {
  datasetPage.bind();
  $("#languageSelect").addEventListener("change", (event) => changeLanguage(event.target.value));
  $$(".nav-item").forEach((button) => button.addEventListener("click", () => showView(button.dataset.view)));
  $$("[data-preset]").forEach((button) => button.addEventListener("click", () => applyPreset(button.dataset.preset)));
  $$(".jump-create").forEach((button) => button.addEventListener("click", () => showView("create")));
  $("#mobileMenu").addEventListener("click", () => $("#sidebar").classList.toggle("open"));
  $("#datasetFormat").addEventListener("change", updateDatasetFields);
  $("#trainingForm").addEventListener("input", updateSummary);
  $("#trainingForm").addEventListener("submit", submitTraining);
  $("#refreshSystem").addEventListener("click", loadSystem);
  $("#refreshJobs").addEventListener("click", loadJobs);
  $("#refreshAdapters").addEventListener("click", loadAdapters);
  $("#cancelButton").addEventListener("click", cancelSelected);
  $("#retryButton").addEventListener("click", retrySelected);
  $("#loadConfigButton").addEventListener("click", () => { if (state.selectedJobId) applyJobConfig(state.selectedJobId); });
  $("#historyApplyButton").addEventListener("click", () => { const id = $("#historySelect").value; if (id) applyJobConfig(id); });
  $("#refreshVersionButton").addEventListener("click", () => { state.unslothActionError = null; loadUnslothVersion(); });
  $("#checkVersionButton").addEventListener("click", checkUnslothUpdate);
  $("#updateVersionButton").addEventListener("click", updateUnsloth);
  $("#rollbackVersionButton").addEventListener("click", rollbackUnsloth);
  $("#unslothSlots").addEventListener("click", (event) => {
    const button = event.target.closest("[data-activate-slot]");
    if (button && !button.disabled) activateUnslothSlot(button.dataset.activateSlot);
  });
  $("#refreshThink").addEventListener("click", () => { loadThinkJobs(); loadThinkDatasets(); });
  $("#thinkForm").addEventListener("submit", submitThinkGenerate);
  $("#ollamaCheckButton").addEventListener("click", checkOllama);
  $("#thinkCancelButton").addEventListener("click", cancelThinkJob);
  $("#thinkLoadConfigButton").addEventListener("click", () => { if (state.selectedThinkJobId) applyThinkJobConfig(state.selectedThinkJobId); });
  $("#thinkHistoryApplyButton").addEventListener("click", () => { const id = $("#thinkHistorySelect").value; if (id) applyThinkJobConfig(id); });
}

async function initialize() {
  renderLanguageOptions();
  bindEvents();
  const language = preferredLanguage();
  try { await loadLanguage(language); } catch (error) { toast(t("無法載入語言檔：{error}", { error: error.message }), true); }
  $("#languageSelect").value = i18n.language;
  updateDatasetFields();
  updateSummary();
  datasetPage.render();
  if (location.hash === "#datasets") showView("datasets");
  // 版本狀態只讀本機資料；先載入讓側欄顯示下一個任務實際使用的 Unsloth
  await Promise.all([loadHealth(), loadSystem(), loadJobs(), loadAdapters(), loadUnslothVersion({ quiet: true })]);
  setInterval(async () => { await Promise.all([loadHealth(), loadSystem()]); }, 8000);
}

document.addEventListener("DOMContentLoaded", initialize);
