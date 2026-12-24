"use strict";

const datasetPage = (() => {
  const base = "/api/datasets";
  const templateKey = "lora-forge-dataset-mappings";
  const post = (path, data) => api(base + path, { method: "POST", body: JSON.stringify(data) });
  const local = { files: [], selected: new Set() };
  const hub = { files: [], selected: new Set() };
  let source = local;
  let samples = [], columns = [], position = 0, jobs = [], templates = [];
  let arrayColumns = [], targets = [], sourceRows = null;
  let previewVersion = 0, previewTimer, pollTimer, jobVersion = 0, hubVersion = 0;
  let ready = false, submitting = false;
  const selected = () => [...source.selected];
  const running = (job) => ["running", "cancelling"].includes(job.status);

  function errorText(message = "") {
    $("#dsError").textContent = message;
    $("#dsError").hidden = !message;
  }

  function buttons() {
    const busy = submitting || jobs.some(running);
    $("#dsExport").disabled = busy || !ready || source !== local;
    $("#dsDownload").disabled = busy || !hub.selected.size;
    $("#dsSave").disabled = !ready;
    $("#dsApply").disabled = !columns.length;
  }

  function filtered() {
    const query = $("#dsFilter").value.toLowerCase();
    return source.files.filter((file) => file.path.toLowerCase().includes(query));
  }

  function selectionInfo() {
    const bytes = source.files.reduce((sum, file) => sum + (source.selected.has(file.path) ? file.size || 0 : 0), 0);
    $("#dsCount").textContent = t("已選 {n} / {total} 個檔案", {
      n: formatNumber(source.selected.size), total: formatNumber(source.files.length),
    }) + " · " + formatBytes(bytes);
    $("#dsClear").disabled = !source.selected.size;
    $("#dsAll").disabled = !filtered().length;
    buttons();
  }

  function renderFiles() {
    const files = filtered();
    const empty = source === hub && !hub.revision ? t("輸入資料集 ID 以查看可下載的檔案") : t("沒有符合的資料檔案");
    $("#dsFiles").innerHTML = files.map(({ path, size }) =>
      `<label class="ds-check"><input type="checkbox" value="${escapeHtml(path)}" ${source.selected.has(path) ? "checked" : ""}>
        <span>${escapeHtml(path)}</span><small>${formatBytes(size)}</small></label>`).join("") || emptyState(empty);
    selectionInfo();
  }

  function switchSource(next) {
    source = next;
    $("#dsLocal").setAttribute("aria-pressed", String(source === local));
    $("#dsHub").setAttribute("aria-pressed", String(source === hub));
    $("#dsRoot").hidden = $("#dsMappingPanel").hidden = $("#dsPreviewPanel").hidden = source === hub;
    $("#dsLookup").hidden = $("#dsDownloadPanel").hidden = source === local;
    $("#dsFilter").value = "";
    errorText();
    renderFiles();
    if (source === local && local.selected.size) inspect();
  }

  async function scan() {
    const result = await api(base + "/files");
    $("#dsRoot").textContent = result.root + "/";
    local.files = result.files;
    const paths = new Set(local.files.map((file) => file.path));
    if ([...local.selected].some((path) => !paths.has(path))) {
      local.selected.clear();
      if (source === local) inspect();
    }
    if (source === local) renderFiles();
  }

  function clearHub() {
    ++hubVersion;
    hub.files = [];
    hub.selected.clear();
    hub.revision = null;
    $("#dsList").disabled = false;
    $("#dsList").classList.remove("is-busy");
    renderFiles();
  }

  async function lookup(event) {
    event.preventDefault();
    clearHub();
    const version = hubVersion;
    const repo = $("#dsRepo").value.trim();
    $("#dsList").disabled = true;
    $("#dsList").classList.add("is-busy");
    errorText();
    try {
      const result = await post("/hub", { repo_id: repo, revision: $("#dsRevision").value.trim() || "main" });
      if (version !== hubVersion) return;
      Object.assign(hub, result, { repo_id: repo });
      $("#dsDownloadName").value = repo.split("/").pop().slice(0, 92) + "-source";
      $("#dsFilter").value = "";
      renderFiles();
    } catch (error) {
      if (version === hubVersion) errorText(error.message);
    } finally {
      if (version === hubVersion) {
        $("#dsList").disabled = false;
        $("#dsList").classList.remove("is-busy");
      }
    }
  }

  function readSampling() {
    const mode = $("#dsSampleMode").value;
    if (!mode) return null;
    const unit = $("#dsSampleUnit").value;
    const sampling = { mode, unit, seed: Number($("#dsSampleSeed").value) };
    sampling[unit] = Number($(unit === "percent" ? "#dsSamplePercent" : "#dsSampleCount").value);
    if (mode === "coverage") sampling.tag_goal = Number($("#dsSampleTagGoal").value);
    return sampling;
  }

  function renderSampling() {
    const canUseTags = ["pair", "expand"].includes($("#dsMode").value);
    $("#dsSampleMode option[value=coverage]").disabled = !canUseTags;
    if (!canUseTags && $("#dsSampleMode").value === "coverage") $("#dsSampleMode").value = "balanced";
    const sampling = readSampling();
    const percent = sampling?.unit === "percent";
    $("#dsSampleMethod").classList.toggle("span-2", !sampling);
    $("#dsSampleInfo").hidden = $("#dsSamplePreview").hidden = !sampling;
    for (const [key, visible] of Object.entries({
      Unit: !!sampling, Percent: percent, Count: sampling?.unit === "count",
      Seed: !!sampling, TagGoal: sampling?.mode === "coverage",
    })) {
      const input = $("#dsSample" + key);
      input.closest("label").hidden = !visible;
      input.disabled = !visible || !columns.length;
    }
    if (!sampling) return;
    const balanced = $("#dsMode").value === "expand"
      ? t("先按輸入語言平分，再按來源檔案平分。樣本不足時會重新分配名額。")
      : t("按來源檔案平分，樣本不足時會重新分配名額。");
    $("#dsSampleRule").textContent = sampling.mode === "random"
      ? t("每筆有效樣本都有相同機會被抽中，不重複抽取。")
      : balanced + (sampling.mode === "coverage" ? " " + t("約一半訓練名額可優先保留稀有標籤，僅支援標籤陣列。目標筆數不保證達成。") : "");
    $("#dsSampleBasis").textContent = percent
      ? t("依展開、清理後的有效樣本計算，訓練集與驗證集各自保留相同比例。")
      : t("指定訓練筆數，驗證集按相同比例縮減。超過可用筆數時全部保留。");
    const estimate = $("#dsSampleEstimate");
    estimate.textContent = "";
    if (!sampling[sampling.unit] || !$("#dsPercent").checkValidity() || $("#dsSampling :invalid")) return;
    const languages = $("#dsMode").value === "expand" ? $$("#dsLanguages input:checked").length : 1;
    if (!languages) return;
    if (sourceRows == null) {
      estimate.textContent = percent
        ? t("每 100 萬筆約保留 {n} 筆", { n: formatNumber(Math.max(1, Math.round(10000 * sampling.percent))) })
        : t("最多保留 {n} 筆訓練樣本", { n: formatNumber(sampling.count) });
      return;
    }
    const total = sourceRows * languages;
    const fraction = percent ? sampling.percent / 100 : sampling.count / (total * (1 - Number($("#dsPercent").value) / 100));
    estimate.textContent = t("預估共 {total} 筆，抽樣後約 {n} 筆（含驗證集）", {
      total: formatNumber(total), n: formatNumber(Math.min(total, Math.max(1, Math.round(total * fraction)))),
    });
  }

  function readMapping() {
    const mode = $("#dsMode").value;
    let inputs = [$("#dsInput").value];
    if (mode === "expand") inputs = $$("#dsLanguages input:checked").map((input) => input.value);
    if (mode === "pair" && $("#dsExtra").value) inputs.push($("#dsExtra").value);
    const mapping = { mode, inputs, validation_percent: Number($("#dsPercent").value) };
    if (mapping.validation_percent) mapping.group_by = $("#dsGroup").value;
    if (mode === "prompt_completion") mapping.target = $("#dsTarget").value;
    if (["pair", "expand"].includes(mode)) {
      Object.assign(mapping, { targets: [...targets], system: $("#dsSystem").value, separator: $("#dsSeparator").value,
        dedupe_tags: $("#dsDedupeTags").checked, remove_empty_tags: $("#dsRemoveEmptyTags").checked,
        a1111: $("#dsTags").checked, reasoning: $("#dsReasoning").value });
    }
    if (mode === "messages") mapping.tools = $("#dsTools").value;
    const sampling = readSampling();
    if (sampling) mapping.sampling = sampling;
    return mapping;
  }

  function renderTargets() {
    // Keep selection order independent of source column order.
    const arraysOnly = $("#dsTags").checked && arrayColumns.length > 0;
    $$("#dsTargets input").forEach((input) => {
      input.checked = targets.includes(input.value);
      input.parentElement.hidden = arraysOnly && !input.checked && !arrayColumns.includes(input.value);
    });
    $("#dsTargetOrder").textContent = targets.join(" → ") || "—";
  }

  function showMode() {
    const mode = $("#dsMode").value;
    $$("#dsMapping [data-modes]").forEach((element) => {
      element.hidden = !element.dataset.modes.split(" ").includes(mode);
    });
    $("#dsGroup").disabled = !Number($("#dsPercent").value);
    $("#dsMapping").querySelectorAll("input,select,textarea").forEach((element) => {
      if (element.id !== "dsGroup") element.disabled = !columns.length;
    });
    renderSampling();
  }

  function setMapping(mapping) {
    $("#dsMode").value = mapping.mode;
    $("#dsInput").value = mapping.inputs[0] || columns[0] || "";
    $("#dsExtra").value = mapping.mode === "pair" ? mapping.inputs[1] || "" : "";
    $("#dsTarget").value = mapping.target || mapping.targets?.[0] || columns[1] || columns[0] || "";
    targets = mapping.targets ? [...mapping.targets] : [$("#dsTarget").value].filter(Boolean);
    $("#dsReasoning").value = mapping.reasoning || "";
    $("#dsTools").value = mapping.tools || "";
    $("#dsSystem").value = mapping.system || "";
    $("#dsSeparator").value = mapping.separator ?? ", ";
    $("#dsTags").checked = Boolean(mapping.a1111);
    $("#dsDedupeTags").checked = Boolean(mapping.dedupe_tags);
    $("#dsRemoveEmptyTags").checked = Boolean(mapping.remove_empty_tags);
    renderTargets();
    $("#dsPercent").value = mapping.validation_percent || 0;
    $("#dsGroup").value = mapping.group_by || (columns.includes("id") ? "id" : "");
    const sampling = mapping.sampling || {};
    $("#dsSampleMode").value = sampling.mode || "";
    $("#dsSampleUnit").value = sampling.unit || "percent";
    $("#dsSamplePercent").value = sampling.percent ?? 1;
    $("#dsSampleCount").value = sampling.count ?? 128000;
    $("#dsSampleSeed").value = sampling.seed ?? 3407;
    $("#dsSampleTagGoal").value = sampling.tag_goal ?? 20;
    $$("#dsLanguages input").forEach((input) => { input.checked = mapping.inputs.includes(input.value); });
    showMode();
  }

  function infer() {
    const first = (...keys) => keys.find((key) => columns.includes(key));
    const tools = first("tools", "tools_json");
    const messages = first("messages", "messages_json");
    if (messages) return { mode: "messages", inputs: [messages], tools };
    if (first("conversations")) return { mode: "sharegpt", inputs: ["conversations"] };
    const languages = columns.filter((name) => name.startsWith("summary_") && name !== "summary_tags" && !arrayColumns.includes(name));
    if (languages.length && first("summary_tags")) {
      const fields = ["character", "copyright"].filter((name) => arrayColumns.includes(name));
      return { mode: "expand", inputs: languages, targets: [...fields, "summary_tags"], a1111: true,
        dedupe_tags: true, remove_empty_tags: true,
        system: "Convert the scene into one line of comma-separated English Danbooru tags for A1111. Output only tags supported by the description." };
    }
    if (first("prompt") && first("completion")) return { mode: "prompt_completion", inputs: ["prompt"], target: "completion" };
    const input = first("instruction", "question", "problem", "source", "user", "prompt", "input");
    if (!input && (first("text") || columns.length === 1)) return { mode: "text", inputs: [first("text") || columns[0]] };
    const inputs = [input || columns[0]];
    if (input === "instruction" && first("input")) inputs.push("input");
    return { mode: "pair", inputs, target: first("output", "answer", "target", "assistant", "response"),
      reasoning: first("reasoning_content", "reasoning") };
  }

  function setColumns(names, arrays = []) {
    columns = names;
    arrayColumns = arrays;
    const options = names.map((key) => `<option value="${escapeHtml(key)}">${escapeHtml(key)}</option>`).join("");
    for (const id of ["Input", "Target", "Extra", "Tools", "Reasoning", "Group"]) {
      $("#ds" + id).innerHTML = (["Input", "Target"].includes(id) ? "" : '<option value="">—</option>') + options;
    }
    const chip = (key) =>
      `<label class="ds-check"><input type="checkbox" value="${escapeHtml(key)}">${escapeHtml(key)}</label>`;
    $("#dsLanguages").innerHTML = names.filter((name) => !arrays.includes(name)).map(chip).join("");
    const initial = names.length ? infer() : { mode: "pair", inputs: [] };
    const outputs = new Set([...(initial.targets || []), ...names]);
    $("#dsTargets").innerHTML = [...outputs].map(chip).join("");
    setMapping(initial);
  }

  async function inspect() {
    const version = ++previewVersion;
    clearTimeout(previewTimer);
    const files = [...local.selected];
    ready = false;
    sourceRows = null;
    position = 0;
    samples = [];
    errorText();
    if (!files.length) setColumns([]);
    else $$("#dsMapping input, #dsMapping select, #dsMapping textarea").forEach((element) => { element.disabled = true; });
    renderPreview();
    selectionInfo();
    if (!files.length) return;
    try {
      const result = await post("/preview", { files });
      if (version !== previewVersion) return;
      samples = result.samples;
      sourceRows = result.source_rows ?? null;
      if (JSON.stringify(result.columns) !== JSON.stringify(columns)) {
        setColumns(result.columns, result.array_columns);
      } else if (JSON.stringify(result.array_columns) !== JSON.stringify(arrayColumns)) {
        const current = readMapping();
        setColumns(result.columns, result.array_columns);
        setMapping(current);
      }
      renderPreview();
      if (source === local) schedulePreview(0);
      else showMode();
    } catch (error) {
      if (version === previewVersion) { setColumns([]); errorText(error.message); }
    }
  }

  function schedulePreview(delay = 300) {
    const version = ++previewVersion;
    clearTimeout(previewTimer);
    ready = false;
    showMode();
    buttons();
    errorText();
    renderPreview();
    if (!columns.length || !local.selected.size) return;
    const mapping = readMapping();
    if ($("#dsSampling :invalid")) {
      errorText(t("請檢查抽樣比例、筆數與種子"));
      return;
    }
    if (!mapping.inputs.length || mapping.targets?.length === 0 || !$("#dsPercent").checkValidity()) {
      errorText(t("請檢查欄位與驗證集比例"));
      return;
    }
    previewTimer = setTimeout(async () => {
      try {
        const result = await post("/preview", { files: [...local.selected], mapping });
        if (version !== previewVersion) return;
        samples = result.samples;
        ready = true;
        renderPreview();
        buttons();
      } catch (error) {
        if (version === previewVersion && source === local) errorText(error.message);
      }
    }, delay);
  }

  function renderPreview() {
    $("#dsBefore").scrollTop = $("#dsAfter").scrollTop = 0;
    position = Math.max(0, Math.min(position, samples.length - 1));
    const sample = samples[position];
    $("#dsLocation").textContent = sample ? sample.file + " · #" + sample.number : "";
    $("#dsPosition").textContent = sample ? `${position + 1} / ${samples.length}` : "—";
    $("#dsPrev").disabled = position === 0;
    $("#dsNext").disabled = position + 1 >= samples.length;
    $("#dsBefore").textContent = sample ? sample.raw + (sample.truncated ? "…" : "") : t("選擇本機檔案以預覽前 5 筆資料");
    if (ready && sample && !sample.outputs.length) {
      $("#dsAfter").textContent = t("合併後沒有標籤，匯出時會略過這筆資料");
      return;
    }
    $("#dsAfter").textContent = ready && sample ? sample.outputs.map((output) => {
      const content = output.truncated ? output.json + "…" : JSON.stringify(JSON.parse(output.json), null, 2);
      return `${output.split}.jsonl  ·  ${output.field}\n${content}`;
    }).join("\n\n") : "—";
  }

  function renderTemplates() {
    $("#dsTemplateBar").hidden = !templates.length;
    $("#dsTemplates").replaceChildren(...templates.map(({ name }, index) => new Option(name, index)));
    buttons();
  }

  function saveTemplates(next) {
    try {
      localStorage.setItem(templateKey, JSON.stringify(next));
      templates = next;
      renderTemplates();
    } catch (error) { toast(error.message, true); }
  }

  function saveMapping() {
    const name = window.prompt(t("範本名稱（儲存在此瀏覽器）"))?.trim();
    if (!name) return;
    if (templates.some((item) => item.name === name) && !window.confirm(t("覆寫同名範本？"))) return;
    saveTemplates([{ name, mapping: readMapping() }, ...templates.filter((item) => item.name !== name)]);
  }

  function applyMapping() {
    const { mapping } = templates[$("#dsTemplates").value];
    if ([...mapping.inputs, ...(mapping.targets || []), mapping.target, mapping.reasoning, mapping.tools, mapping.group_by]
      .some((key) => key && !columns.includes(key))) {
      toast(t("資料缺少範本指定的欄位"), true);
      return;
    }
    setMapping(mapping);
    schedulePreview(0);
  }

  function useDataset(job) {
    const settings = {
      dataset: job.output_directory, dataset_config: "", dataset_split: "train",
      dataset_format: job.format, source_filter: "", text_field: "text", max_samples: 0,
      assistant_only_loss: !["text", "prompt_completion"].includes(job.format),
    };
    Object.entries(settings).forEach(([key, value]) => setFormValue(key, value));
    updateDatasetFields();
    updateSummary();
    showView("create");
    toast(t("已帶入資料集，請確認訓練設定"));
  }

  function conversionDetails(p, sampling) {
    const parts = [];
    if (sampling) {
      const method = { balanced: t("平均抽樣"), random: t("隨機抽樣"), coverage: t("稀有標籤優先") }[sampling.mode];
      const amount = sampling.unit === "percent" ? sampling.percent + "%" : "train " + formatNumber(sampling.count);
      parts.push(method + " " + amount, t("抽樣種子") + " " + sampling.seed);
    }
    if (p.phase === "counting") {
      parts.push(t("正在統計有效樣本，已讀取 {n} 筆", { n: formatNumber(p.rows) }));
    } else {
      parts.push(t("讀取 {rows} 筆", { rows: formatNumber(p.rows || 0) }));
      if (p.phase === "sampling") parts.push(t("正在抽樣"));
      if (p.phase === "done") parts.push(t("保留筆數 / 有效筆數"));
      const totals = p.phase === "done" ? p.available : p.targets;
      for (const split of ["train", "validation"]) {
        if (totals && !totals[split]) continue;
        parts.push(split + " " + formatNumber(p[split] || 0) + (totals ? " / " + formatNumber(totals[split]) : ""));
      }
      if (p.skipped) parts.push(t("略過 {n} 筆空輸出", { n: formatNumber(p.skipped) }));
    }
    return parts.join(" · ");
  }

  function renderJobs() {
    const statuses = { ...thinkStatusNames, cancelling: "取消中" };
    $("#dsJobs").innerHTML = jobs.map((job) => {
      const p = job.progress;
      const conversion = job.kind === "convert";
      const done = job.status === "completed";
      const details = conversion ? conversionDetails(p, job.sampling) : formatBytes(p.bytes) + " / " + formatBytes(p.total);
      const fields = Object.entries(p.fields || {});
      const stats = fields.map(([name, count]) => {
        const ratio = fields.length > 1 ? ` (${(count * 100 / (p.train + p.validation)).toFixed(1)}%)` : "";
        return `${name} × ${formatNumber(count)}${ratio}`;
      }).join(" · ");
      const action = job.status === "running" ? t("取消") : done ? (conversion ? t("用它建立訓練") : t("開啟檔案")) : "";
      return `<article class="ds-job">
        <span class="status-badge ${job.status}">${t(statuses[job.status])}</span>
        <div><strong>${conversion ? t("轉換") : t("下載")} · ${escapeHtml(job.name)}</strong>
          <small>${formatDate(job.created_at)} · ${escapeHtml(job.source)} · ${t("{n} 個", { n: job.file_count })}</small>
          <p>${escapeHtml(details)}</p>
          ${stats ? `<small>${escapeHtml(stats)}</small>` : ""}
          ${p.file ? `<code>${escapeHtml(p.file)}</code>` : ""}
          ${done ? `<code>${escapeHtml(job.output_directory)}</code>` : ""}
          ${job.error ? `<p class="ds-failure">${escapeHtml(tServer(job.error))}</p>` : ""}
        </div>
        ${action ? `<button class="${done ? "secondary" : "danger"}" data-ds-job="${job.id}">${action}</button>` : ""}
      </article>`;
    }).join("") || emptyState(t("尚無任務"));
    buttons();
  }

  async function loadJobs() {
    const version = ++jobVersion;
    clearTimeout(pollTimer);
    try {
      const result = await api(base + "/jobs");
      if (version !== jobVersion) return;
      const completed = jobs.some((old) => running(old) && result.some((job) => job.id === old.id && job.status === "completed"));
      jobs = result;
      renderJobs();
      if (completed) await scan();
    } catch (error) { errorText(error.message); }
    finally {
      if (version === jobVersion && jobs.some(running)) pollTimer = setTimeout(loadJobs, 1500);
    }
  }

  async function jobAction(event) {
    const button = event.target.closest("[data-ds-job]");
    const job = jobs.find((item) => item.id === button?.dataset.dsJob);
    if (!job) return;
    try {
      if (job.status === "running") {
        await post("/jobs/" + job.id + "/cancel", {});
        await loadJobs();
      } else if (job.kind === "convert") {
        if (!local.files.some((file) => file.path === job.name + "/train.jsonl")) await scan();
        if (!local.files.some((file) => file.path === job.name + "/train.jsonl")) throw new Error(t("找不到輸出檔案"));
        useDataset(job);
      } else {
        await scan();
        local.selected = new Set(local.files.filter((file) => file.path.startsWith(job.name + "/")).map((file) => file.path));
        switchSource(local);
        $("#dsFilter").value = job.name + "/";
        renderFiles();
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    } catch (error) { toast(error.message, true); }
  }

  async function submit(event) {
    event.preventDefault();
    const conversion = event.target.id === "dsExportForm";
    if (submitting || (conversion && !ready)) return;
    const request = conversion
      ? { files: selected(), output_name: $("#dsName").value, mapping: readMapping() }
      : { files: selected(), output_name: $("#dsDownloadName").value, repo_id: hub.repo_id, revision: hub.revision };
    submitting = true;
    buttons();
    errorText();
    try {
      const job = await post(conversion ? "/convert" : "/download", request);
      jobs.unshift(job);
      renderJobs();
      $("#dsHistory").scrollIntoView({ block: "start", behavior: "smooth" });
      await loadJobs();
    } catch (error) {
      errorText(error.message);
      $("#dsError").scrollIntoView({ block: "center" });
    } finally { submitting = false; buttons(); }
  }

  async function refresh() {
    errorText();
    await Promise.all([scan().catch((error) => errorText(error.message)), loadJobs()]);
  }

  function bind() {
    try {
      const saved = JSON.parse(localStorage.getItem(templateKey) || "[]");
      if (Array.isArray(saved)) templates = saved.filter((item) => item?.name && Array.isArray(item.mapping?.inputs));
    } catch (_) { /* no storage */ }
    renderTemplates();
    setColumns([]);
    renderPreview();
    const on = (id, action, type = "click") => $("#ds" + id).addEventListener(type, action);
    on("Local", () => switchSource(local));
    on("Hub", () => switchSource(hub));
    on("Refresh", async () => { await refresh(); if (source === local) inspect(); });
    on("Lookup", lookup, "submit");
    on("Repo", clearHub, "input");
    on("Revision", clearHub, "input");
    on("Filter", renderFiles, "input");
    on("Files", ({ target }) => {
      if (target.checked) source.selected.add(target.value);
      else source.selected.delete(target.value);
      if (source === local) inspect();
      else selectionInfo();
    }, "change");
    on("All", () => {
      filtered().forEach(({ path }) => source.selected.add(path));
      renderFiles();
      if (source === local) inspect();
    });
    on("Clear", () => {
      source.selected.clear();
      renderFiles();
      if (source === local) inspect();
    });
    on("Mapping", ({ target }) => {
      if (target.closest("#dsTargets")) {
        targets = targets.filter((key) => key !== target.value);
        if (target.checked) targets.push(target.value);
        renderTargets();
      } else if (target.id === "dsTags") {
        renderTargets();
      }
      schedulePreview();
    }, "input");
    on("Save", saveMapping);
    on("Apply", applyMapping);
    on("Remove", () => {
      if (window.confirm(t("刪除所選範本？"))) saveTemplates(templates.filter((_, i) => i !== Number($("#dsTemplates").value)));
    });
    on("Prev", () => { position--; renderPreview(); });
    on("Next", () => { position++; renderPreview(); });
    const output = () => { $("#dsPath").textContent = "work/datasets/" + ($("#dsName").value || "…") + "/train.jsonl"; };
    output();
    on("Name", output, "input");
    on("ExportForm", submit, "submit");
    on("DownloadForm", submit, "submit");
    on("Jobs", jobAction);
  }

  function render() {
    renderFiles();
    renderSampling();
    renderPreview();
    renderJobs();
  }

  return { bind, refresh, render };
})();
