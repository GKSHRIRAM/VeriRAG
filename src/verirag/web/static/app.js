const STORAGE_KEY = "verirag_sessions_v2";
const THEME_KEY = "verirag_theme_v1";
const MODEL_KEY = "verirag_model_v1";

const TIER_LABELS = {
  tier4_full: "Tier 4",
  tier3_hybrid_calc: "Tier 3",
  tier2_dense_calc: "Tier 2",
  tier1_dense_only: "Tier 1",
};

// Matches both [TICKER | FYXXXX | Section | p.XX] and [Source Title | Section | p.X]
const CITATION_REGEX = /\[([^\[\]|]+\s*\|\s*[^\[\]|]+(?:\s*\|\s*[^\[\]|]+){1,2})\]/g;

const state = {
  sessions: [],
  activeSessionId: null,
  sources: [],
  selectedDocIds: new Set(),
  selectionInitialized: false,
  selectedTier: "tier4_full",
  selectedModel: "",
  busy: false,
  health: null,
  lastSources: [],
};

const el = {
  shell: document.getElementById("appShell"),
  sidebarCollapseBtn: document.getElementById("sidebarCollapseBtn"),
  sidebarExpandBtn: document.getElementById("sidebarExpandBtn"),
  addSourceBtn: document.getElementById("addSourceBtn"),
  selectAllSourcesBtn: document.getElementById("selectAllSourcesBtn"),
  clearSourcesBtn: document.getElementById("clearSourcesBtn"),
  selectedCountLabel: document.getElementById("selectedCountLabel"),
  sourceChecklist: document.getElementById("sourceChecklist"),
  newChatBtn: document.getElementById("newChatBtn"),
  sessionList: document.getElementById("sessionList"),
  modelSelect: document.getElementById("modelSelect"),
  tierSelect: document.getElementById("tierSelect"),
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
  statusPillBtn: document.getElementById("statusPillBtn"),
  themeToggleBtn: document.getElementById("themeToggleBtn"),
  themeIconSun: document.getElementById("themeIconSun"),
  themeIconMoon: document.getElementById("themeIconMoon"),
  scopeSummary: document.getElementById("scopeSummary"),
  openSourcesTopBtn: document.getElementById("openSourcesTopBtn"),
  openSourcesTopLabel: document.getElementById("openSourcesTopLabel"),
  setupBanner: document.getElementById("setupBanner"),
  chatScroll: document.getElementById("chatScroll"),
  emptyState: document.getElementById("emptyState"),
  starterGrid: document.getElementById("starterGrid"),
  messageThread: document.getElementById("messageThread"),
  composerForm: document.getElementById("composerForm"),
  questionInput: document.getElementById("questionInput"),
  activeFilterChips: document.getElementById("activeFilterChips"),
  sendBtn: document.getElementById("sendBtn"),
  inspector: document.getElementById("inspector"),
  inspectorSubtitle: document.getElementById("inspectorSubtitle"),
  inspectorCloseBtn: document.getElementById("inspectorCloseBtn"),
  inspectorBody: document.getElementById("inspectorBody"),
  addSourceModal: document.getElementById("addSourceModal"),
  addSourceCloseBtn: document.getElementById("addSourceCloseBtn"),
  tabUploadBtn: document.getElementById("tabUploadBtn"),
  tabPasteBtn: document.getElementById("tabPasteBtn"),
  uploadPane: document.getElementById("uploadPane"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("fileInput"),
  uploadTitleInput: document.getElementById("uploadTitleInput"),
  uploadStatus: document.getElementById("uploadStatus"),
  pasteForm: document.getElementById("pasteForm"),
  pasteTitleInput: document.getElementById("pasteTitleInput"),
  pasteContentInput: document.getElementById("pasteContentInput"),
  pasteSubmitBtn: document.getElementById("pasteSubmitBtn"),
  pasteStatus: document.getElementById("pasteStatus"),
  drawerScrim: document.getElementById("drawerScrim"),
};

function escapeHtml(raw) {
  return String(raw ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function normalizeCitationKey(cit) {
  return String(cit ?? "")
    .replace(/[\[\]]/g, "")
    .replace(/\s*\|\s*/g, " | ")
    .trim()
    .toLowerCase();
}

function formatLatexExpression(expr) {
  return expr
    .replace(/\\times/g, "×")
    .replace(/\\cdot/g, "·")
    .replace(/\\approx/g, "≈")
    .replace(/\\le(?:q)?/g, "≤")
    .replace(/\\ge(?:q)?/g, "≥")
    .replace(/\\neq/g, "≠")
    .replace(/\\pm/g, "±")
    .replace(/\\infty/g, "∞")
    .replace(/\\to/g, "→")
    .replace(/\^2\b/g, "²")
    .replace(/\^3\b/g, "³")
    .replace(/\^\{([^}]+)\}/g, "^$1")
    .replace(/_\{([^}]+)\}/g, "_$1")
    .replace(/\\text\{([^}]+)\}/g, "$1")
    .replace(/\\mathrm\{([^}]+)\}/g, "$1")
    .replace(/\\([a-zA-Z]+)/g, "$1")
    .trim();
}

function formatInlineMarkdown(escapedText, linkCitations) {
  const codeSpans = [];
  let out = escapedText.replace(/`([^`\n]+)`/g, (_m, code) => {
    const idx = codeSpans.push(`<code>${code}</code>`) - 1;
    return `\u0000CODE${idx}\u0000`;
  });

  // Clean inline/display LaTeX delimiters emitted by reasoning models (e.g. \(O(n^2d)\))
  out = out.replace(/\\\(([^)]*(?:\([^)]*\)[^)]*)*)\\\)/g, (_m, expr) => {
    const idx = codeSpans.push(`<span class="math-inline">${formatLatexExpression(expr)}</span>`) - 1;
    return `\u0000CODE${idx}\u0000`;
  });
  out = out.replace(/\\\[([\s\S]+?)\\\]/g, (_m, expr) => {
    const idx = codeSpans.push(`<span class="math-inline">${formatLatexExpression(expr)}</span>`) - 1;
    return `\u0000CODE${idx}\u0000`;
  });

  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/(^|[^\*])\*([^*\n]+)\*/g, "$1<em>$2</em>");

  if (linkCitations) {
    out = out.replace(/\[([^\[\]]*\\\|[^\[\]]*)\]/g, (full) => full.replace(/\\\|/g, "|"));
    out = out.replace(CITATION_REGEX, (full) => {
      const normalized = escapeHtml(full);
      return `<button type="button" class="citation-chip" data-citation="${normalized}">${normalized}</button>`;
    });
  }

  out = out.replace(/\u0000CODE(\d+)\u0000/g, (_m, idx) => codeSpans[Number(idx)] ?? "");
  return out;
}

function isTableSeparator(line) {
  const trimmed = line.trim();
  return /^\|?[\s:-]+\|[\s|:-]+\|?$/.test(trimmed) && trimmed.includes("-");
}

function splitTableRow(line) {
  let row = line.trim();
  if (row.startsWith("|")) row = row.slice(1);
  if (row.endsWith("|")) row = row.slice(0, -1);
  // Split only on unescaped pipe characters so [Doc \| Sec \| p.1] stays intact inside cells
  return row.split(/(?<!\\)\|/).map((cell) => cell.trim());
}

function renderMarkdown(rawText, { linkCitations = true } = {}) {
  const escaped = escapeHtml(rawText).replace(/\r\n/g, "\n");
  const lines = escaped.split("\n");
  const html = [];
  let i = 0;

  while (i < lines.length) {
    const trimmed = lines[i].trim();
    if (!trimmed) {
      i += 1;
      continue;
    }

    if (trimmed.startsWith("```")) {
      const codeLines = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      i += 1;
      html.push(`<pre><code>${codeLines.join("\n")}</code></pre>`);
      continue;
    }

    if (trimmed.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = splitTableRow(trimmed);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim().includes("|")) {
        bodyRows.push(splitTableRow(lines[i]));
        i += 1;
      }
      const headHtml = headers
        .map((cell) => `<th>${formatInlineMarkdown(cell, linkCitations)}</th>`)
        .join("");
      const rowsHtml = bodyRows
        .map(
          (row) =>
            `<tr>${headers
              .map(
                (_h, cIdx) =>
                  `<td>${formatInlineMarkdown(row[cIdx] ?? "", linkCitations)}</td>`
              )
              .join("")}</tr>`
        )
        .join("");
      html.push(
        `<div class="table-scroll"><table class="md-table"><thead><tr>${headHtml}</tr></thead><tbody>${rowsHtml}</tbody></table></div>`
      );
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      html.push(`<h${level}>${formatInlineMarkdown(headingMatch[2], linkCitations)}</h${level}>`);
      i += 1;
      continue;
    }

    if (/^[-*]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        items.push(`<li>${formatInlineMarkdown(lines[i].trim().replace(/^[-*]\s+/, ""), linkCitations)}</li>`);
        i += 1;
      }
      html.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    if (/^\d+\.\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(`<li>${formatInlineMarkdown(lines[i].trim().replace(/^\d+\.\s+/, ""), linkCitations)}</li>`);
        i += 1;
      }
      html.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].trim().startsWith("```") &&
      !/^#{1,4}\s+/.test(lines[i].trim()) &&
      !/^[-*]\s+/.test(lines[i].trim()) &&
      !/^\d+\.\s+/.test(lines[i].trim()) &&
      !(lines[i].trim().includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
    ) {
      paraLines.push(formatInlineMarkdown(lines[i].trim(), linkCitations));
      i += 1;
    }
    html.push(`<p>${paraLines.join("<br />")}</p>`);
  }

  return html.join("");
}

function loadSessions() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveSessions() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.sessions));
  } catch {
    // ignore quota errors
  }
}

function getActiveSession() {
  return state.sessions.find((s) => s.id === state.activeSessionId) ?? null;
}

function createSession() {
  const session = {
    id: `chat_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    title: "New chat",
    createdAt: Date.now(),
    messages: [],
  };
  state.sessions.unshift(session);
  state.activeSessionId = session.id;
  saveSessions();
  return session;
}

function applyTheme(theme) {
  const safe = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", safe);
  localStorage.setItem(THEME_KEY, safe);
  el.themeIconSun.classList.toggle("hidden", safe === "dark");
  el.themeIconMoon.classList.toggle("hidden", safe !== "dark");
}

function updateScopeUI() {
  const total = state.sources.length;
  const selected = state.selectedDocIds.size;
  el.selectedCountLabel.textContent = String(selected);

  const scopeLabel =
    total === 0
      ? "No sources yet"
      : selected === total
        ? `All ${total} sources`
        : `${selected} of ${total} sources`;
  const modelPart = state.selectedModel ? ` · ${state.selectedModel}` : "";
  el.scopeSummary.textContent = `${scopeLabel} · ${TIER_LABELS[state.selectedTier] ?? state.selectedTier}${modelPart}`;

  const chips = [];
  if (total > 0) {
    chips.push(
      `<span class="filter-tag">${escapeHtml(
        selected === total ? `${total} sources` : `${selected}/${total} sources`
      )}</span>`
    );
  }
  el.activeFilterChips.innerHTML = chips.join("");
  el.questionInput.placeholder =
    selected > 0
      ? `Ask anything across your ${selected} selected source${selected === 1 ? "" : "s"}…`
      : "Upload a source or select documents in the sidebar…";
}

function renderSourceChecklist() {
  el.sourceChecklist.innerHTML = "";
  if (!state.sources.length) {
    const empty = document.createElement("li");
    empty.className = "field-caption";
    empty.style.padding = "6px 6px";
    empty.textContent = "Click “+ Add source” to upload PDF, DOCX, MD, TXT, or CSV.";
    el.sourceChecklist.appendChild(empty);
    return;
  }

  for (const src of state.sources) {
    const li = document.createElement("li");
    li.className = "src-item";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.className = "src-checkbox";
    cb.checked = state.selectedDocIds.has(src.doc_id);
    cb.addEventListener("change", () => {
      if (cb.checked) {
        state.selectedDocIds.add(src.doc_id);
      } else {
        state.selectedDocIds.delete(src.doc_id);
      }
      updateScopeUI();
    });

    const meta = document.createElement("div");
    meta.className = "src-meta";
    meta.innerHTML = `
      <span class="src-title" title="${escapeHtml(src.title)}">${escapeHtml(src.title)}</span>
      <span class="src-sub">
        <span class="src-type-badge">${escapeHtml(src.source_type)}</span>
        <span>${escapeHtml(src.chunk_count)} chunks</span>
      </span>
    `;
    meta.addEventListener("click", () => {
      cb.checked = !cb.checked;
      cb.dispatchEvent(new Event("change"));
    });

    li.append(cb, meta);

    if (src.kind === "upload") {
      const del = document.createElement("button");
      del.type = "button";
      del.className = "src-delete";
      del.title = "Remove uploaded source";
      del.textContent = "×";
      del.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        await deleteUserSource(src.doc_id);
      });
      li.appendChild(del);
    }

    el.sourceChecklist.appendChild(li);
  }
}

function renderSessionList() {
  el.sessionList.innerHTML = "";
  const visible = state.sessions.filter((s) => s.messages.length > 0 || s.id === state.activeSessionId);
  for (const session of visible) {
    const li = document.createElement("li");
    li.className = `session-item${session.id === state.activeSessionId ? " active" : ""}`;

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "session-select";
    btn.textContent = session.title || "New chat";
    btn.addEventListener("click", () => {
      state.activeSessionId = session.id;
      closeMobileDrawers();
      renderAll();
    });

    const del = document.createElement("button");
    del.type = "button";
    del.className = "session-delete";
    del.textContent = "×";
    del.addEventListener("click", (ev) => {
      ev.stopPropagation();
      state.sessions = state.sessions.filter((s) => s.id !== session.id);
      if (state.activeSessionId === session.id) {
        state.activeSessionId = state.sessions[0]?.id ?? null;
        if (!state.activeSessionId) createSession();
      }
      saveSessions();
      renderAll();
    });

    li.append(btn, del);
    el.sessionList.appendChild(li);
  }
}

function formatTelemetryLine(t, model) {
  if (!t) return "";
  const costLabel =
    Number(t.estimated_cost_usd) === 0 ? "free tier" : `$${Number(t.estimated_cost_usd).toFixed(5)}`;
  const parts = [];
  if (model) parts.push(model);
  parts.push(
    TIER_LABELS[t.tier] ?? t.tier,
    `retrieval ${Number(t.retrieval_latency_ms).toFixed(0)}ms`,
    `rerank ${Number(t.rerank_latency_ms).toFixed(0)}ms (${t.rerank_status})`,
    `calc ${t.tool_calls_count}`,
    `llm ${Number(t.llm_latency_ms).toFixed(0)}ms`,
    costLabel
  );
  return parts.join(" · ");
}

function openInspector(sources, highlightCitation = null) {
  state.lastSources = sources ?? [];
  if (!state.lastSources.length) return;

  el.inspectorSubtitle.textContent = `${state.lastSources.length} retrieved passage${
    state.lastSources.length === 1 ? "" : "s"
  }`;
  el.inspectorBody.innerHTML = "";

  const targetKey = highlightCitation ? normalizeCitationKey(highlightCitation) : null;
  let highlightedCard = null;

  for (const src of state.lastSources) {
    const card = document.createElement("article");
    const isMatch = targetKey && normalizeCitationKey(src.citation) === targetKey;
    card.className = `source-card${isMatch ? " highlighted" : ""}`;

    const head = document.createElement("div");
    head.className = "source-card-head";
    head.innerHTML = `
      <span class="source-citation">${escapeHtml(src.citation)}</span>
      <span class="source-score">score ${Number(src.score).toFixed(3)}</span>
    `;

    const tags = document.createElement("div");
    tags.className = "source-tags";
    const tagValues = [
      src.filing_type,
      src.chunk_type,
      src.sector && src.sector !== "User-Upload" ? src.sector : null,
      src.unit_hint ? `unit: ${src.unit_hint}` : null,
    ].filter(Boolean);
    tags.innerHTML = tagValues.map((v) => `<span class="source-tag">${escapeHtml(v)}</span>`).join("");

    const body = document.createElement("div");
    body.className = "source-text";
    body.innerHTML = renderMarkdown(src.text, { linkCitations: false });

    card.append(head, tags, body);
    el.inspectorBody.appendChild(card);

    if (isMatch && !highlightedCard) highlightedCard = card;
  }

  el.shell.classList.add("inspector-open");
  if (window.innerWidth <= 1080) el.drawerScrim.classList.remove("hidden");
  if (highlightedCard) {
    requestAnimationFrame(() => {
      highlightedCard.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  }
}

function closeInspector() {
  el.shell.classList.remove("inspector-open");
  if (!el.shell.classList.contains("sidebar-mobile-open")) {
    el.drawerScrim.classList.add("hidden");
  }
}

function closeMobileDrawers() {
  el.shell.classList.remove("sidebar-mobile-open");
  if (window.innerWidth <= 1080 && !el.shell.classList.contains("inspector-open")) {
    el.drawerScrim.classList.add("hidden");
  } else if (window.innerWidth > 1080) {
    el.drawerScrim.classList.add("hidden");
  }
}

async function sendFeedback(msg, rating, upBtn, downBtn) {
  if (!msg.response_id) return;
  try {
    const resp = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ response_id: msg.response_id, rating }),
    });
    if (resp.ok) {
      msg.rating = rating;
      saveSessions();
      upBtn.classList.toggle("active-up", rating === "up");
      downBtn.classList.toggle("active-down", rating === "down");
    }
  } catch {
    // non-fatal
  }
}

function renderMessages() {
  const session = getActiveSession();
  const messages = session?.messages ?? [];
  el.emptyState.classList.toggle("hidden", messages.length > 0);
  el.messageThread.innerHTML = "";

  let latestSources = [];
  for (const msg of messages) {
    const row = document.createElement("div");
    row.className = `msg-row ${msg.role}`;

    if (msg.role === "user") {
      const bubble = document.createElement("div");
      bubble.className = "user-bubble";
      bubble.textContent = msg.content;
      row.appendChild(bubble);
    } else if (msg.pending) {
      const head = document.createElement("div");
      head.className = "assistant-head";
      head.textContent = "VeriRAG";
      const thinking = document.createElement("div");
      thinking.className = "thinking";
      thinking.innerHTML =
        '<span class="thinking-dot"></span><span class="thinking-dot"></span><span class="thinking-dot"></span>';
      row.append(head, thinking);
    } else if (msg.error) {
      const err = document.createElement("div");
      err.className = "error-card";
      err.innerHTML = `<strong>${escapeHtml(msg.errorTitle || "Request failed")}:</strong> ${escapeHtml(msg.error)}`;
      row.appendChild(err);
    } else {
      const head = document.createElement("div");
      head.className = "assistant-head";
      head.textContent = "VeriRAG";

      const body = document.createElement("div");
      body.className = "assistant-body";
      body.innerHTML = renderMarkdown(msg.content, { linkCitations: true });

      const msgSources = Array.isArray(msg.sources) ? msg.sources : [];
      if (msgSources.length) latestSources = msgSources;

      body.addEventListener("click", (ev) => {
        const chip = ev.target.closest(".citation-chip");
        if (!chip) return;
        openInspector(msgSources, chip.dataset.citation || "");
      });

      const actions = document.createElement("div");
      actions.className = "msg-actions";

      if (msgSources.length) {
        const srcBtn = document.createElement("button");
        srcBtn.type = "button";
        srcBtn.className = "action-btn";
        srcBtn.textContent = `Sources (${msgSources.length})`;
        srcBtn.addEventListener("click", () => openInspector(msgSources, null));
        actions.appendChild(srcBtn);
      }

      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "action-btn";
      copyBtn.textContent = "Copy";
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(msg.content);
          copyBtn.textContent = "Copied";
          setTimeout(() => {
            copyBtn.textContent = "Copy";
          }, 1400);
        } catch {
          copyBtn.textContent = "Copy failed";
        }
      });
      actions.appendChild(copyBtn);

      if (msg.response_id && msg.provider === "coarena") {
        const upBtn = document.createElement("button");
        upBtn.type = "button";
        upBtn.className = `feedback-btn${msg.rating === "up" ? " active-up" : ""}`;
        upBtn.title = "Helpful reply (Coarena feedback)";
        upBtn.textContent = "↑";

        const downBtn = document.createElement("button");
        downBtn.type = "button";
        downBtn.className = `feedback-btn${msg.rating === "down" ? " active-down" : ""}`;
        downBtn.title = "Needs improvement (Coarena feedback)";
        downBtn.textContent = "↓";

        upBtn.addEventListener("click", () => sendFeedback(msg, "up", upBtn, downBtn));
        downBtn.addEventListener("click", () => sendFeedback(msg, "down", upBtn, downBtn));
        actions.append(upBtn, downBtn);
      }

      if (msg.mode === "retrieval_only") {
        const badge = document.createElement("span");
        badge.className = "meta-badge";
        badge.textContent = "Retrieval-only";
        actions.appendChild(badge);
      }
      if (msg.abstained) {
        const badge = document.createElement("span");
        badge.className = "meta-badge";
        badge.textContent = "Abstained";
        actions.appendChild(badge);
      }
      if (msg.telemetry?.rerank_fallback_used) {
        const badge = document.createElement("span");
        badge.className = "meta-badge";
        badge.textContent = "RRF Fallback";
        actions.appendChild(badge);
      }

      row.append(head, body, actions);
      if (msg.telemetry) {
        const tel = document.createElement("div");
        tel.className = "telemetry-line";
        tel.textContent = formatTelemetryLine(msg.telemetry, msg.model);
        row.appendChild(tel);
      }
    }

    el.messageThread.appendChild(row);
  }

  state.lastSources = latestSources;
  const hasTopSources = latestSources.length > 0;
  el.openSourcesTopBtn.classList.toggle("hidden", !hasTopSources);
  if (hasTopSources) {
    el.openSourcesTopLabel.textContent = `Passages (${latestSources.length})`;
  }

  requestAnimationFrame(() => {
    el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
  });
}

function renderAll() {
  renderSourceChecklist();
  renderSessionList();
  updateScopeUI();
  renderMessages();
}

function autoResizeTextarea() {
  el.questionInput.style.height = "auto";
  el.questionInput.style.height = `${Math.min(el.questionInput.scrollHeight, 180)}px`;
  el.sendBtn.disabled = state.busy || !el.questionInput.value.trim();
}

async function fetchSources() {
  try {
    const resp = await fetch("/api/sources");
    const data = await resp.json();
    const rawSources = Array.isArray(data.sources) ? data.sources : [];
    state.sources = rawSources.filter((s) => s.kind === "upload");
    const validIds = new Set(state.sources.map((s) => s.doc_id));
    if (!state.selectionInitialized) {
      state.selectedDocIds = new Set(validIds);
      state.selectionInitialized = true;
    } else {
      for (const id of [...state.selectedDocIds]) {
        if (!validIds.has(id)) state.selectedDocIds.delete(id);
      }
    }
    renderSourceChecklist();
    updateScopeUI();
  } catch {
    // non-fatal
  }
}

async function fetchModels() {
  try {
    const resp = await fetch("/api/models");
    const data = await resp.json();
    const models = Array.isArray(data.models) ? data.models : [];
    el.modelSelect.innerHTML = "";
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      const ctx = m.context_length ? ` (${Math.round(m.context_length / 1000)}k)` : "";
      opt.textContent = `${m.display_name || m.id}${ctx}`;
      el.modelSelect.appendChild(opt);
    }
    const savedModel = localStorage.getItem(MODEL_KEY);
    if (savedModel && models.some((m) => m.id === savedModel)) {
      state.selectedModel = savedModel;
    } else {
      state.selectedModel = data.default_model || models[0]?.id || "";
    }
    el.modelSelect.value = state.selectedModel;
    updateScopeUI();
  } catch {
    // ignore
  }
}

async function fetchHealth() {
  try {
    const resp = await fetch("/api/health");
    const data = await resp.json();
    state.health = data;

    if (!data.postgres_ok || !data.qdrant_ok) {
      el.statusDot.className = "status-dot err";
      el.statusText.textContent = "Services offline";
      el.setupBanner.textContent =
        "PostgreSQL or Qdrant is offline. Start Docker services and run `verirag init-db`.";
      el.setupBanner.classList.remove("hidden");
    } else if (data.active_provider === "coarena") {
      el.statusDot.className = "status-dot ok";
      el.statusText.textContent = `Coarena · ${data.active_model}`;
      el.setupBanner.classList.add("hidden");
    } else if (data.active_provider === "groq") {
      el.statusDot.className = "status-dot ok";
      el.statusText.textContent = `Groq · ${data.active_model}`;
      el.setupBanner.classList.add("hidden");
    } else {
      el.statusDot.className = "status-dot warn";
      const total = data.sources_count ?? data.user_sources_count ?? 0;
      el.statusText.textContent = `${total} source${total === 1 ? "" : "s"} · Retrieval-only`;
      el.setupBanner.textContent =
        "Add COARENA_API_KEY (free 1M context) or GROQ_API_KEY in .env and restart `verirag serve` for full NotebookLM synthesis.";
      el.setupBanner.classList.remove("hidden");
    }
  } catch {
    el.statusDot.className = "status-dot err";
    el.statusText.textContent = "Server unreachable";
  }
}

function setModalStatus(node, text, kind = "") {
  node.textContent = text;
  node.className = `modal-status${kind ? ` ${kind}` : ""}`;
}

async function uploadFile(file) {
  if (!file) return;
  setModalStatus(el.uploadStatus, `Uploading and indexing "${file.name}"…`);
  const formData = new FormData();
  formData.append("file", file);
  const customTitle = el.uploadTitleInput.value.trim();
  if (customTitle) formData.append("title", customTitle);

  try {
    const resp = await fetch("/api/sources/upload", {
      method: "POST",
      body: formData,
    });
    const data = await resp.json();
    if (!resp.ok) {
      setModalStatus(el.uploadStatus, data.detail || "Upload failed.", "err");
      return;
    }
    const newId = data.source?.doc_id;
    await fetchSources();
    if (newId) state.selectedDocIds.add(newId);
    renderSourceChecklist();
    updateScopeUI();
    fetchHealth();
    const label = data.status === "duplicate" ? "Already in notebook" : `Indexed (${data.source.chunk_count} chunks)`;
    setModalStatus(el.uploadStatus, `${data.source.title}: ${label}`, "ok");
    el.uploadTitleInput.value = "";
    el.fileInput.value = "";
  } catch (err) {
    setModalStatus(el.uploadStatus, err?.message || "Network error during upload.", "err");
  }
}

async function submitPastedText(ev) {
  ev.preventDefault();
  const title = el.pasteTitleInput.value.trim();
  const content = el.pasteContentInput.value.trim();
  if (!title || !content) return;
  el.pasteSubmitBtn.disabled = true;
  setModalStatus(el.pasteStatus, "Chunking and indexing text…");

  try {
    const resp = await fetch("/api/sources/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, content }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      setModalStatus(el.pasteStatus, data.detail || "Could not index text.", "err");
      return;
    }
    const newId = data.source?.doc_id;
    await fetchSources();
    if (newId) state.selectedDocIds.add(newId);
    renderSourceChecklist();
    updateScopeUI();
    fetchHealth();
    const label = data.status === "duplicate" ? "Already in notebook" : `Indexed (${data.source.chunk_count} chunks)`;
    setModalStatus(el.pasteStatus, `${data.source.title}: ${label}`, "ok");
    el.pasteTitleInput.value = "";
    el.pasteContentInput.value = "";
  } catch (err) {
    setModalStatus(el.pasteStatus, err?.message || "Network error.", "err");
  } finally {
    el.pasteSubmitBtn.disabled = false;
  }
}

async function deleteUserSource(sourceId) {
  try {
    const resp = await fetch(`/api/sources/${encodeURIComponent(sourceId)}`, {
      method: "DELETE",
    });
    if (resp.ok) {
      state.selectedDocIds.delete(sourceId);
      await fetchSources();
      fetchHealth();
    }
  } catch {
    // non-fatal
  }
}

async function submitQuestion(rawQuestion) {
  const question = rawQuestion.trim();
  if (!question || state.busy) return;

  const session = getActiveSession() ?? createSession();
  if (session.messages.length === 0) {
    session.title = question.length > 46 ? `${question.slice(0, 46)}…` : question;
  }

  session.messages.push({ role: "user", content: question });
  const pendingMsg = { role: "assistant", content: "", pending: true };
  session.messages.push(pendingMsg);
  saveSessions();

  el.questionInput.value = "";
  state.busy = true;
  autoResizeTextarea();
  renderAll();

  const allSelected = state.sources.length > 0 && state.selectedDocIds.size === state.sources.length;
  const payload = {
    question,
    tier: state.selectedTier,
    model: state.selectedModel || null,
    doc_ids: allSelected || state.selectedDocIds.size === 0 ? null : [...state.selectedDocIds],
  };

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();

    if (!resp.ok) {
      pendingMsg.pending = false;
      pendingMsg.errorTitle = data.error === "api_key_missing" ? "API key required" : "Request error";
      pendingMsg.error = data.detail || `Server returned HTTP ${resp.status}.`;
    } else {
      pendingMsg.pending = false;
      pendingMsg.content = data.answer;
      pendingMsg.mode = data.mode || "llm";
      pendingMsg.provider = data.provider || "";
      pendingMsg.model = data.model || "";
      pendingMsg.response_id = data.response_id || null;
      pendingMsg.abstained = Boolean(data.abstained);
      pendingMsg.citations = data.citations || [];
      pendingMsg.sources = data.sources || [];
      pendingMsg.telemetry = data.telemetry || null;
    }
  } catch (err) {
    pendingMsg.pending = false;
    pendingMsg.errorTitle = "Network error";
    pendingMsg.error = err?.message || "Unable to reach the VeriRAG server.";
  } finally {
    state.busy = false;
    saveSessions();
    autoResizeTextarea();
    renderAll();
  }
}

function setModalTab(tab) {
  const isUpload = tab === "upload";
  el.tabUploadBtn.classList.toggle("active", isUpload);
  el.tabPasteBtn.classList.toggle("active", !isUpload);
  el.uploadPane.classList.toggle("hidden", !isUpload);
  el.pasteForm.classList.toggle("hidden", isUpload);
}

function wireEvents() {
  el.sidebarCollapseBtn.addEventListener("click", () => {
    if (window.innerWidth <= 780) closeMobileDrawers();
    else el.shell.classList.add("sidebar-collapsed");
  });

  el.sidebarExpandBtn.addEventListener("click", () => {
    if (window.innerWidth <= 780) {
      el.shell.classList.add("sidebar-mobile-open");
      el.drawerScrim.classList.remove("hidden");
    } else {
      el.shell.classList.remove("sidebar-collapsed");
    }
  });

  el.addSourceBtn.addEventListener("click", () => {
    el.uploadStatus.classList.add("hidden");
    el.pasteStatus.classList.add("hidden");
    el.addSourceModal.classList.remove("hidden");
  });
  el.addSourceCloseBtn.addEventListener("click", () => el.addSourceModal.classList.add("hidden"));
  el.addSourceModal.addEventListener("click", (ev) => {
    if (ev.target === el.addSourceModal) el.addSourceModal.classList.add("hidden");
  });

  el.tabUploadBtn.addEventListener("click", () => setModalTab("upload"));
  el.tabPasteBtn.addEventListener("click", () => setModalTab("paste"));

  el.fileInput.addEventListener("change", () => uploadFile(el.fileInput.files?.[0]));
  el.dropzone.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    el.dropzone.classList.add("dragover");
  });
  el.dropzone.addEventListener("dragleave", () => el.dropzone.classList.remove("dragover"));
  el.dropzone.addEventListener("drop", (ev) => {
    ev.preventDefault();
    el.dropzone.classList.remove("dragover");
    uploadFile(ev.dataTransfer?.files?.[0]);
  });
  el.pasteForm.addEventListener("submit", submitPastedText);

  el.selectAllSourcesBtn.addEventListener("click", () => {
    state.selectedDocIds = new Set(state.sources.map((s) => s.doc_id));
    renderSourceChecklist();
    updateScopeUI();
  });
  el.clearSourcesBtn.addEventListener("click", () => {
    state.selectedDocIds.clear();
    renderSourceChecklist();
    updateScopeUI();
  });

  el.newChatBtn.addEventListener("click", () => {
    closeInspector();
    createSession();
    closeMobileDrawers();
    renderAll();
    el.questionInput.focus();
  });

  el.modelSelect.addEventListener("change", () => {
    state.selectedModel = el.modelSelect.value;
    localStorage.setItem(MODEL_KEY, state.selectedModel);
    updateScopeUI();
  });

  el.tierSelect.addEventListener("change", () => {
    state.selectedTier = el.tierSelect.value;
    updateScopeUI();
  });

  el.statusPillBtn.addEventListener("click", () => {
    fetchHealth();
    fetchSources();
  });

  el.themeToggleBtn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(current === "dark" ? "light" : "dark");
  });

  el.starterGrid.addEventListener("click", (ev) => {
    const card = ev.target.closest(".starter-card");
    if (!card) return;
    submitQuestion(card.dataset.prompt || "");
  });

  el.questionInput.addEventListener("input", autoResizeTextarea);
  el.questionInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      if (!el.sendBtn.disabled) submitQuestion(el.questionInput.value);
    }
  });
  el.composerForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    submitQuestion(el.questionInput.value);
  });

  el.openSourcesTopBtn.addEventListener("click", () => {
    if (state.lastSources.length) openInspector(state.lastSources, null);
  });
  el.inspectorCloseBtn.addEventListener("click", closeInspector);
  el.drawerScrim.addEventListener("click", () => {
    closeInspector();
    closeMobileDrawers();
  });
}

async function init() {
  applyTheme(localStorage.getItem(THEME_KEY) || "light");
  state.sessions = loadSessions();
  if (state.sessions.length) state.activeSessionId = state.sessions[0].id;
  else createSession();

  wireEvents();
  renderAll();
  autoResizeTextarea();
  await Promise.all([fetchHealth(), fetchModels(), fetchSources()]);
}

init();
