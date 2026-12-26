/* =========================================================================
   Search Atlas — front-end controller
   Vanilla JS, no build step. Talks to the FastAPI backend over JSON + SSE.
   ========================================================================= */
(() => {
  "use strict";

  /* ------------------------------------------------------------- utilities */
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ESCAPES[c]);

  function hl(text) {
    return esc(text).replace(/&lt;&lt;([\s\S]*?)&gt;&gt;/g, "<mark>$1</mark>");
  }

  function fmt(n) {
    const value = Number(n) || 0;
    if (value >= 1e6) return (value / 1e6).toFixed(1).replace(/\.0$/, "") + "M";
    if (value >= 1e4) return (value / 1e3).toFixed(0) + "k";
    if (value >= 1e3) return (value / 1e3).toFixed(1).replace(/\.0$/, "") + "k";
    return String(value);
  }

  function pct(value) {
    if (value === null || value === undefined || value === "") return "—";
    const number = Number(value);
    if (!Number.isFinite(number)) return "—";
    return (number * 100).toFixed(1) + "%";
  }

  function short(text, length = 90) {
    const value = String(text ?? "").replace(/\s+/g, " ").trim();
    return value.length > length ? value.slice(0, length - 1) + "…" : value;
  }

  function domainOf(url) {
    try {
      return new URL(url).hostname.replace(/^www\./, "");
    } catch {
      return "";
    }
  }

  function argPills(args) {
    if (!args || typeof args !== "object") return "";
    return Object.entries(args)
      .filter(([, value]) => value !== null && value !== undefined && value !== "")
      .map(([key, value]) => {
        const rendered =
          typeof value === "string" ? value : JSON.stringify(value);
        return `<span class="arg-pill"><span class="k">${esc(key)}</span>${esc(short(rendered, 120))}</span>`;
      })
      .join("");
  }

  let toastTimer = null;
  function toast(message, isError = false) {
    const node = $("#toast");
    node.textContent = message;
    node.classList.toggle("error", Boolean(isError));
    node.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => node.classList.remove("show"), 3600);
  }

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const area = document.createElement("textarea");
      area.value = text;
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      try { document.execCommand("copy"); } catch { /* ignore */ }
      area.remove();
    }
    toast("Copied to clipboard");
  }

  async function api(path, options = {}) {
    const response = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try {
        const body = await response.json();
        if (body && body.detail) detail = body.detail;
      } catch { /* non-JSON error */ }
      throw new Error(detail);
    }
    return response.json();
  }

  /* ----------------------------------------------------------- application */
  const app = {
    status: null,
    skills: [],
    samples: [],
    view: "ask",
    // live ask run
    traceItems: [],
    runSkills: [],
    context: null,
    agentState: null,
    answer: "",
    finalEvent: null,
    doneEvent: null,
    running: false,
    // batch
    job: null,
    jobES: null,
    results: new Map(),
    seededBatch: false,
    // document modal
    doc: null,
  };

  const TOOL_LABELS = {
    search: "search",
    open_document: "open_document",
    find_in_document: "find_in_document",
    get_document_metadata: "get_document_metadata",
    submit_answer: "submit_answer",
  };

  /* ------------------------------------------------------------- bootstrap */
  function init() {
    applyTheme(localStorage.getItem("atlas-theme") || "dark");
    bindChrome();
    bindAsk();
    bindBatch();
    bindModals();
    loadStatus();
    loadSamples();
    renderTrace();
    updateTraceMeta("idle");
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme === "light" ? "light" : "dark");
    localStorage.setItem("atlas-theme", theme);
  }

  function bindChrome() {
    $("#themeToggle").addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      applyTheme(current === "light" ? "dark" : "light");
    });

    $$(".tab").forEach((tab) => {
      tab.addEventListener("click", () => setView(tab.dataset.view));
    });

    const hash = (location.hash || "").replace("#", "");
    if (["ask", "batch", "system"].includes(hash)) setView(hash);
  }

  function setView(name) {
    app.view = name;
    $$(".tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.view === name));
    $$(".view").forEach((view) => view.classList.toggle("active", view.id === `view-${name}`));
    if (location.hash !== `#${name}`) history.replaceState(null, "", `#${name}`);
    if (name === "batch" && !app.job && !app.seededBatch) {
      app.seededBatch = true;
      loadLatestRun();
    }
    if (name === "system" && !app.status) loadStatus();
  }

  /* ---------------------------------------------------------------- status */
  async function loadStatus() {
    try {
      const status = await api("/api/status");
      app.status = status;
      app.skills = status.skills || [];
      renderTopStatus();
      renderSkillsMini();
      renderSystem();
      if (status.llm && status.llm.mock) {
        $("#mockBanner").classList.remove("hidden");
      }
      const methodSelect = $("#methodSelect");
      if (methodSelect.value === "hybrid" && !(status.retrieval.available || []).includes("sparse")) {
        /* leave selection; server reports the real error on run */
      }
      if (status.datasets && status.datasets.test && status.datasets.test.exists) {
        const option = $('#batchDataset option[value="test"]');
        if (option) option.textContent = `Test · ${status.datasets.test.count} questions (no answers)`;
      }
    } catch (error) {
      $("#topStatus").innerHTML = `<span class="chip bad"><span class="dot"></span>backend offline</span>`;
      console.error(error);
    }
  }

  function renderTopStatus() {
    const status = app.status;
    if (!status) return;
    const llm = status.llm || {};
    const retrieval = status.retrieval || {};
    const available = retrieval.available || [];
    const docs = retrieval.corpus && retrieval.corpus.documents ? retrieval.corpus.documents : 0;
    const chips = [];

    if (llm.mock) {
      chips.push(`<span class="chip warn" title="No API key configured"><span class="dot"></span>mock LLM</span>`);
    } else {
      chips.push(`<span class="chip ok" title="${esc(llm.llm_base_url || "")}"><span class="dot"></span>${esc(llm.llm_model || "LLM")}</span>`);
    }
    chips.push(
      docs
        ? `<span class="chip ok"><span class="dot"></span>${fmt(docs)} docs</span>`
        : `<span class="chip bad"><span class="dot"></span>no corpus</span>`
    );
    chips.push(
      `<span class="chip ${available.length ? "ok" : "bad"}"><span class="dot"></span>${available.length}/3 retrievers</span>`
    );
    chips.push(`<span class="chip ok"><span class="dot"></span>${app.skills.length} skills</span>`);
    $("#topStatus").innerHTML = chips.join("");
    $("#configModel").textContent = llm.mock ? "mock" : short(llm.llm_model || "", 16);
  }

  function renderSkillsMini() {
    const holder = $("#skillsMini");
    $("#skillCount").textContent = String(app.skills.length);
    if (!app.skills.length) {
      holder.innerHTML = `<p class="soft micro">No skills discovered.</p>`;
      return;
    }
    holder.innerHTML = app.skills
      .map((skill) => {
        const active = app.runSkills.includes(skill.name);
        return `
          <div class="skill-mini ${active ? "active" : ""}" data-skill="${esc(skill.name)}" role="button" tabindex="0">
            <span class="skill-glyph">${esc((skill.name || "?").slice(0, 2).toUpperCase())}</span>
            <span>
              <strong>${esc(skill.name)}</strong>
              <small>${esc(short(skill.description, 78))}</small>
            </span>
            <span class="skill-state">${active ? "loaded" : "idle"}</span>
          </div>`;
      })
      .join("");
    $$("#skillsMini .skill-mini").forEach((node) => {
      const open = () => openSkill(node.dataset.skill);
      node.addEventListener("click", open);
      node.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); open(); }
      });
    });
  }

  async function loadSamples() {
    try {
      const data = await api("/api/datasets?sample=4");
      app.samples = data.samples || [];
      $("#samples").innerHTML = app.samples
        .map(
          (item, index) =>
            `<button type="button" class="sample-chip" data-sample="${index}" title="${esc(item.question)}">${esc(short(item.question, 48))}</button>`
        )
        .join("");
      $$("#samples .sample-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
          const item = app.samples[Number(chip.dataset.sample)];
          if (!item) return;
          $("#questionInput").value = item.question;
          $("#questionInput").focus();
        });
      });
    } catch {
      $("#samples").innerHTML = "";
    }
  }

  /* ------------------------------------------------------------------- ask */
  function bindAsk() {
    $("#askForm").addEventListener("submit", (event) => {
      event.preventDefault();
      submitQuestion();
    });
    $("#questionInput").addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        submitQuestion();
      }
    });
    $("#copyAnswer").addEventListener("click", () => copyText(app.answer || $("#answerText").textContent || ""));
    $("#exportTrace").addEventListener("click", exportTrace);
    $("#mockDismiss").addEventListener("click", () => $("#mockBanner").classList.add("hidden"));
  }

  function resetAsk() {
    app.traceItems = [];
    app.runSkills = [];
    app.context = null;
    app.agentState = null;
    app.answer = "";
    app.finalEvent = null;
    app.doneEvent = null;
    $("#trace").innerHTML = "";
    $("#answerCard").classList.add("hidden");
    $("#answerText").textContent = "—";
    $("#answerMeta").innerHTML = "";
    $("#answerEvidence").innerHTML = "";
    $("#exportTrace").disabled = true;
    $("#contextMeter").textContent = "";
    $("#stateInspector").innerHTML = `
      <div class="state-empty">
        <p>The structured state is separate from the chat history. It records visited documents, selected evidence and the current search progress.</p>
      </div>`;
    $("#evidencePanel").innerHTML = `<p class="soft">Quotes gathered from opened documents appear here.</p>`;
    $("#evidenceCount").textContent = "0";
    $("#stateLive").textContent = "running";
    $("#stateLive").classList.add("running");
    renderSkillsMini();
  }

  async function submitQuestion() {
    if (app.running) return;
    const question = $("#questionInput").value.trim();
    if (!question) {
      toast("Type a question first", true);
      $("#questionInput").focus();
      return;
    }
    if (!(app.status?.retrieval?.available || []).length) {
      toast("No retrieval index is built yet. Run scripts/build_indexes.py.", true);
      return;
    }

    resetAsk();
    app.running = true;
    const button = $("#askBtn");
    button.classList.add("running");
    button.disabled = true;
    button.querySelector(".btn-label").textContent = "Running";
    updateTraceMeta("step 0");

    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          qid: `ask-${Date.now()}`,
          method: $("#methodSelect").value,
          max_steps: Number($("#maxSteps").value) || null,
          use_skills: $("#useSkills").checked,
        }),
      });
      if (!response.ok) {
        let detail = `${response.status} ${response.statusText}`;
        try { detail = (await response.json()).detail || detail; } catch { /* ignore */ }
        throw new Error(detail);
      }
      await readSSE(response, handleAskEvent);
    } catch (error) {
      pushTrace({ kind: "error", step: 0, message: error.message });
      renderTrace();
      toast(error.message, true);
    } finally {
      app.running = false;
      button.classList.remove("running");
      button.disabled = false;
      button.querySelector(".btn-label").textContent = "Run agent";
      $("#stateLive").classList.remove("running");
      if (!app.answer) $("#stateLive").textContent = "done";
    }
  }

  async function readSSE(response, onEvent) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) >= 0) {
        const raw = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        const event = parseSSE(raw);
        if (event) onEvent(event);
      }
    }
  }

  function parseSSE(raw) {
    let data = "";
    for (const line of raw.split("\n")) {
      if (line.startsWith("data:")) data += line.slice(5).trimStart();
    }
    if (!data) return null;
    try { return JSON.parse(data); } catch { return null; }
  }

  function pushTrace(item) {
    app.traceItems.push(item);
  }

  function handleAskEvent(event) {
    switch (event.type) {
      case "start": {
        updateTraceMeta(`step 0 / ${event.max_steps}`);
        break;
      }
      case "skill": {
        if (event.disabled) {
          pushTrace({ kind: "skill", step: event.step || 0, disabled: true, reason: event.reason });
        } else if (event.name) {
          if (!app.runSkills.includes(event.name)) app.runSkills.push(event.name);
          pushTrace({
            kind: "skill",
            step: event.step || 0,
            name: event.name,
            reason: event.reason,
            source: event.source,
            preview: event.preview || "",
          });
          renderSkillsMini();
        }
        break;
      }
      case "assistant": {
        if (event.content && event.content.trim()) {
          pushTrace({
            kind: "thought",
            step: event.step || 0,
            content: event.content,
            tokens: event.tokens || null,
            finalization: Boolean(event.finalization),
          });
        }
        break;
      }
      case "tool_call": {
        pushTrace({
          kind: "tool",
          step: event.step || 0,
          callId: event.call_id,
          tool: event.tool,
          args: event.arguments || {},
          result: null,
          status: "running",
          forced: Boolean(event.forced),
        });
        break;
      }
      case "tool_result": {
        let matched = false;
        for (const item of app.traceItems) {
          if (item.kind === "tool" && item.callId === event.call_id) {
            item.result = event.result;
            item.status = "done";
            matched = true;
            break;
          }
        }
        if (!matched) {
          pushTrace({
            kind: "tool",
            step: event.step || 0,
            callId: event.call_id,
            tool: event.tool,
            args: {},
            result: event.result,
            status: "done",
            forced: Boolean(event.forced),
          });
        }
        break;
      }
      case "context": {
        if (event.context) app.context = event.context;
        break;
      }
      case "state": {
        if (event.state) {
          app.agentState = event.state;
          renderAgentState();
        }
        break;
      }
      case "final": {
        pushTrace({
          kind: "final",
          step: event.step || 0,
          answer: event.answer || "",
          confidence: event.confidence,
          reason: event.reason || "",
        });
        if (event.answer) app.answer = event.answer;
        app.finalEvent = event;
        renderAnswer();
        break;
      }
      case "error": {
        pushTrace({ kind: "error", step: event.step || 0, message: event.message || "Unknown error" });
        toast(event.message || "Agent error", true);
        break;
      }
      case "done": {
        app.doneEvent = event;
        if (event.answer) app.answer = event.answer;
        if (event.evidence) {
          app.agentState = { ...(app.agentState || {}), evidence: event.evidence };
        }
        if (!app.answer && event.error) {
          $("#stateLive").textContent = "error";
        }
        renderAnswer();
        renderAgentState();
        $("#exportTrace").disabled = !event.trajectory;
        updateTraceMeta(
          `done · ${event.tool_calls || 0} calls · ${fmt(event.total_tokens || 0)} tokens · ${event.duration_s || 0}s`
        );
        $("#stateLive").textContent = event.error ? "error" : "done";
        $("#stateLive").classList.remove("running");
        break;
      }
      case "ping":
      default:
        break;
    }
    renderTrace();
    updateContextMeter();
  }

  function updateTraceMeta(text) {
    $("#traceMeta").textContent = text;
  }

  function updateContextMeter() {
    if (!app.context) {
      $("#contextMeter").textContent = "";
      return;
    }
    const chars = app.context.total_chars || 0;
    const tokens = app.context.approx_tokens || 0;
    const dropped = app.context.observations_dropped || 0;
    $("#contextMeter").textContent =
      `ctx ${fmt(chars)} chars · ~${fmt(tokens)} tok` + (dropped ? ` · ${dropped} dropped` : "");
  }

  /* -------------------------------------------------------------- trace UI */
  function renderTrace() {
    const holder = $("#trace");
    if (!app.traceItems.length) {
      if (!app.running) {
        holder.innerHTML = `
          <div class="empty-state" id="traceEmpty">
            <div class="empty-mark" aria-hidden="true"><span></span><span></span><span></span></div>
            <p>The trace will show skill selection, reasoning, every tool call and its result, and the evidence that supports the answer.</p>
          </div>`;
      }
      return;
    }
    const shouldStick = isNearBottom();
    holder.innerHTML = traceHTML(app.traceItems);
    if (shouldStick) {
      const last = holder.lastElementChild;
      if (last) last.scrollIntoView({ block: "nearest" });
    }
  }

  function isNearBottom() {
    return window.innerHeight + window.scrollY >= document.body.scrollHeight - 220;
  }

  function traceHTML(items) {
    return items.map(traceItemHTML).join("");
  }

  function traceItemHTML(item) {
    if (item.kind === "thought") {
      const tag = item.finalization ? "final synthesis" : `step ${item.step}`;
      const tokens = item.tokens?.total ? ` · ${fmt(item.tokens.total)} tok` : "";
      return `
        <div class="step">
          <span class="step-dot thought"></span>
          <div class="step-card thought has-body">
            <div class="step-head">
              <span class="step-label">${item.finalization ? "Final synthesis" : "Reasoning"}</span>
              <span class="step-tag">${esc(tag + tokens)}</span>
            </div>
            <div class="step-body"><div class="thought-body">${esc(item.content)}</div></div>
          </div>
        </div>`;
    }

    if (item.kind === "tool") {
      const status = item.status === "running"
        ? `<span class="step-status">running</span>`
        : `<span class="step-status done">result</span>`;
      const forced = item.forced ? `<span class="step-tag">auto</span>` : "";
      return `
        <div class="step">
          <span class="step-dot tool ${item.status === "running" ? "running" : ""}"></span>
          <div class="step-card has-body">
            <div class="step-head">
              <span class="step-label tool">${esc(item.tool || "tool")}</span>
              <span class="step-tag">step ${item.step}</span>${forced}
              ${status}
            </div>
            <div class="step-body">
              ${argPills(item.args) ? `<div class="args-line">${argPills(item.args)}</div>` : ""}
              ${item.result ? renderToolResult(item.tool, item.result) : `<span class="soft">Waiting for result…</span>`}
            </div>
          </div>
        </div>`;
    }

    if (item.kind === "skill") {
      if (item.disabled) {
        return `
          <div class="step">
            <span class="step-dot"></span>
            <div class="step-card has-body">
              <div class="step-head"><span class="step-label">Skills</span><span class="step-tag">disabled</span></div>
              <div class="step-body soft">${esc(item.reason || "Skill loading disabled for this run.")}</div>
            </div>
          </div>`;
      }
      return `
        <div class="step">
          <span class="step-dot skill"></span>
          <div class="step-card has-body">
            <div class="step-head">
              <span class="step-label skill">Skill loaded</span>
              <span class="step-tag">${esc(item.name)}</span>
              <span class="step-status done">${esc(item.source || "router")}</span>
            </div>
            <div class="step-body">
              <div class="skill-reason">${esc(item.reason || "Selected for this question.")}</div>
              ${item.preview ? `<div class="skill-preview">${esc(item.preview)}</div>` : ""}
            </div>
          </div>
        </div>`;
    }

    if (item.kind === "final") {
      return `
        <div class="step">
          <span class="step-dot final"></span>
          <div class="step-card final has-body">
            <div class="step-head">
              <span class="step-label">Final answer</span>
              <span class="step-tag">${esc(item.reason || "")}</span>
            </div>
            <div class="step-body">
              <div style="font-family:var(--serif);font-size:20px;color:var(--text);line-height:1.25">${esc(item.answer || "—")}</div>
              ${item.confidence !== null && item.confidence !== undefined ? `<div class="micro" style="margin-top:6px">confidence ${pct(item.confidence)}</div>` : ""}
            </div>
          </div>
        </div>`;
    }

    if (item.kind === "error") {
      return `
        <div class="step">
          <span class="step-dot error"></span>
          <div class="step-card error has-body">
            <div class="step-head"><span class="step-label error">Error</span></div>
            <div class="step-body">${esc(item.message)}</div>
          </div>
        </div>`;
    }
    return "";
  }

  function renderToolResult(tool, result) {
    if (!result || typeof result !== "object") {
      return `<span class="soft">No result.</span>`;
    }
    if (result.error) {
      return `<div style="color:var(--red)">${esc(result.error)}</div>`;
    }

    if (tool === "search") {
      const rows = result.results || [];
      const head = `<div class="micro" style="margin-bottom:6px">${rows.length} results${result.method ? ` · ${esc(result.method)}` : ""}${result.elapsed_ms ? ` · ${result.elapsed_ms} ms` : ""}</div>`;
      if (!rows.length) {
        return head + `<span class="soft">${esc(result.note || "No matching documents.")}</span>`;
      }
      return (
        (result.note ? `<div class="soft" style="font-size:11px;margin-bottom:6px">${esc(result.note)}</div>` : "") +
        head +
        rows
          .map(
            (row, index) => `
              <div class="search-result">
                <div class="rank">${index + 1}</div>
                <div class="result-main">
                  <div class="result-top">
                    <button class="doc-id" data-doc="${esc(row.doc_id)}">${esc(row.doc_id)}</button>
                    <span class="result-domain">${esc(domainOf(row.url))}</span>
                    ${(row.matched_by || []).map((name) => `<span class="src-tag">${esc(name)}</span>`).join("")}
                    ${row.score !== undefined ? `<span class="src-tag">rrf ${esc(row.score)}</span>` : ""}
                  </div>
                  <div class="result-snippet">${hl(row.snippet || "")}</div>
                </div>
              </div>`
          )
          .join("")
      );
    }

    if (tool === "open_document") {
      return `
        <div class="micro" style="margin-bottom:6px">
          chars ${result.start}–${result.end} of ${result.total_chars}
          ${result.has_more ? " · more available" : " · end of document"}
        </div>
        <pre class="doc-chunk">${esc(result.text || "")}</pre>
        <div style="margin-top:7px"><button class="ghost-btn" data-doc="${esc(result.doc_id)}">Open reader</button></div>`;
    }

    if (tool === "find_in_document") {
      const counts = Object.entries(result.term_counts || {})
        .map(([term, count]) => `${term}×${count}`)
        .join(" · ");
      const hits = result.hits || [];
      return `
        <div class="micro" style="margin-bottom:6px">${result.total_matches || 0} matches · ${esc(counts)}</div>
        ${hits.length
          ? hits
              .map(
                (hit) => `
                  <div class="hit">
                    <span class="hit-offset">@${hit.offset}</span><span class="src-tag">${esc(hit.term)}</span>
                    <div class="hit-snippet">${esc(hit.snippet || "")}</div>
                  </div>`
              )
              .join("")
          : `<span class="soft">No hits for those terms.</span>`}`;
    }

    if (tool === "get_document_metadata") {
      return `
        <dl class="meta-grid">
          <dt>doc_id</dt><dd>${esc(result.doc_id)}</dd>
          <dt>source</dt><dd>${esc(result.source || domainOf(result.url))}</dd>
          <dt>url</dt><dd>${esc(result.url || "")}</dd>
          <dt>chars</dt><dd>${fmt(result.chars)} · ~${fmt(result.words)} words</dd>
          <dt>opening</dt><dd>${esc(short(result.title_guess || "", 240))}</dd>
        </dl>`;
    }

    if (tool === "submit_answer") {
      return `
        <div class="candidate" style="font-size:13px">${esc(result.answer || "")}</div>
        <div class="micro" style="margin-top:6px">${esc(result.message || "")}${result.evidence_count ? ` · ${result.evidence_count} evidence items` : ""}</div>`;
    }

    return `<pre class="doc-chunk">${esc(JSON.stringify(result, null, 2))}</pre>`;
  }

  /* ------------------------------------------------------------ answer card */
  function renderAnswer() {
    const answer = app.answer || "";
    if (!answer && !app.finalEvent) return;
    $("#answerCard").classList.remove("hidden");
    $("#answerText").textContent = answer || "—";

    const done = app.doneEvent || {};
    const final = app.finalEvent || {};
    const confidence = final.confidence !== undefined ? final.confidence : done.confidence;
    const chips = [];
    if (confidence !== null && confidence !== undefined) {
      chips.push(`<span class="chip ok"><span class="dot"></span>confidence ${pct(confidence)}</span>`);
    }
    if (done.tool_calls !== undefined) chips.push(`<span class="chip">${done.tool_calls} tool calls</span>`);
    if (done.total_tokens !== undefined) chips.push(`<span class="chip">${fmt(done.total_tokens)} tokens</span>`);
    if (done.duration_s !== undefined) chips.push(`<span class="chip">${done.duration_s}s</span>`);
    if (app.runSkills.length) {
      chips.push(`<span class="chip"><span class="dot"></span>${app.runSkills.map(esc).join(" · ")}</span>`);
    }
    if (done.error) chips.push(`<span class="chip bad"><span class="dot"></span>error</span>`);
    $("#answerMeta").innerHTML = chips.join("");

    const evidence = (app.agentState?.evidence || done.evidence || []).slice(0, 5);
    $("#answerEvidence").innerHTML = evidence
      .map(
        (item) => `
          <div class="ev">
            <button class="doc-id" data-doc="${esc(item.doc_id)}">${esc(item.doc_id)}</button>
            <span>${esc(short(item.quote, 260))}</span>
          </div>`
      )
      .join("");
  }

  function exportTrace() {
    const done = app.doneEvent || {};
    const payload = {
      id: done.qid || "",
      question: $("#questionInput").value.trim(),
      answer: app.answer,
      trajectory: done.trajectory || [],
      tool_calls: done.tool_calls || 0,
      total_tokens: done.total_tokens || 0,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `trace-${Date.now()}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }

  /* ---------------------------------------------------------- state panels */
  function renderAgentState() {
    const state = app.agentState;
    if (!state) return;
    const inspector = $("#stateInspector");

    const block = (label, inner) =>
      `<div class="state-block"><div class="state-label">${esc(label)}</div>${inner}</div>`;

    const meta = `
      <div class="state-list">
        <div class="state-item"><span class="bullet"></span><span>step ${state.step} · ${state.tool_calls || 0} calls · ${fmt(state.total_tokens || 0)} tokens</span></div>
        ${state.loaded_skills?.length ? `<div class="state-item"><span class="bullet"></span><span>skills: ${state.loaded_skills.map(esc).join(", ")}</span></div>` : ""}
      </div>`;

    const subQueries = state.sub_queries || [];
    const searches = state.searches || [];
    const visited = state.visited || [];

    let html = block("progress", meta);
    if (subQueries.length) {
      html += block(
        "sub-queries",
        `<div class="state-list">${subQueries
          .slice(-6)
          .map((query) => `<div class="state-item"><span class="bullet"></span><span>${esc(short(query, 120))}</span></div>`)
          .join("")}</div>`
      );
    }
    if (searches.length) {
      html += block(
        "search progress",
        `<div class="state-list">${searches
          .slice(-5)
          .map(
            (search) =>
              `<div class="state-item"><span class="bullet"></span><span>${esc(short(search.query, 84))}<small>${esc(search.method)} · ${search.results} results</small></span></div>`
          )
          .join("")}</div>`
      );
    }
    if (visited.length) {
      html += block(
        "visited documents",
        `<div class="state-list">${visited
          .slice(0, 8)
          .map(
            (doc) => `
              <div class="state-item">
                <span class="bullet" style="${doc.opened ? "background:var(--accent)" : ""}"></span>
                <span><button class="doc-id" data-doc="${esc(doc.doc_id)}">${esc(doc.doc_id)}</button>
                <small>${esc(doc.domain || "unknown")}${doc.opened ? " · opened" : " · seen"}</small></span>
              </div>`
          )
          .join("")}</div>`
      );
    }
    if (state.candidate_answer) {
      html += block("candidate", `<div class="candidate">${esc(state.candidate_answer)}</div>`);
    }
    inspector.innerHTML = html;

    const evidence = state.evidence || [];
    $("#evidenceCount").textContent = String(evidence.length);
    $("#evidencePanel").innerHTML = evidence.length
      ? evidence
          .slice(-8)
          .reverse()
          .map(
            (item) => `
              <div class="ev-item">
                <div class="ev-quote">${esc(item.quote)}</div>
                <div class="ev-foot">
                  <button class="doc-id" data-doc="${esc(item.doc_id)}">${esc(item.doc_id)}</button>
                  <span class="ev-origin">${esc(item.origin || "opened")}</span>
                </div>
              </div>`
          )
          .join("")
      : `<p class="soft">Quotes gathered from opened documents appear here.</p>`;
  }

  /* ----------------------------------------------------------------- batch */
  function bindBatch() {
    $("#startBatch").addEventListener("click", startBatch);
    $("#cancelBatch").addEventListener("click", cancelBatch);
    $("#batchDataset").addEventListener("change", () => {
      const isTest = $("#batchDataset").value === "test";
      $("#batchHint").textContent = isTest
        ? "Test runs require the real LLM; predictions have no gold answers."
        : "Runs sequentially to keep API usage predictable.";
    });
    $("#batchBody").addEventListener("click", (event) => {
      const row = event.target.closest("tr[data-id]");
      if (!row) return;
      const result = app.results.get(row.dataset.id);
      if (result && !result.pending) openTrace(result);
    });
  }

  async function startBatch() {
    const dataset = $("#batchDataset").value;
    const limit = Number($("#batchLimit").value) || null;
    const offset = Number($("#batchOffset").value) || 0;
    const button = $("#startBatch");
    button.disabled = true;
    button.textContent = "Starting…";
    try {
      const job = await api("/api/runs", {
        method: "POST",
        body: JSON.stringify({
          dataset,
          limit,
          offset,
          method: $("#batchMethod").value,
          use_skills: $("#batchSkills").checked,
        }),
      });
      attachJob(job, true);
      toast(`Started ${job.id}`);
    } catch (error) {
      toast(error.message, true);
    } finally {
      if (!app.jobES) {
        button.disabled = false;
        button.textContent = "Start run";
      }
    }
  }

  async function cancelBatch() {
    if (!app.job) return;
    try {
      await api(`/api/runs/${app.job.id}/cancel`, { method: "POST" });
      toast("Cancelling after the current question…");
    } catch (error) {
      toast(error.message, true);
    }
  }

  function attachJob(job, reset = false) {
    if (app.jobES) {
      app.jobES.close();
      app.jobES = null;
    }
    app.job = job;
    if (reset) {
      app.results = new Map();
      renderBatchTable();
      $("#batchMetrics").querySelector("#mProgress").textContent = `0 / ${job.total}`;
      $("#mEM").textContent = "—";
      $("#mCalls").textContent = "0";
      $("#mTokens").textContent = "0";
      $("#batchProgress").style.width = "0%";
    }
    $("#downloadPred").href = `/api/runs/${job.id}/download`;
    $("#downloadPred").classList.remove("disabled");
    $("#cancelBatch").classList.remove("hidden");
    $("#cancelBatch").disabled = false;
    $("#startBatch").disabled = true;
    $("#startBatch").textContent = "Running…";
    $("#batchStatus").textContent = `${job.id} · ${job.dataset} · ${job.status}`;
    $("#batchHint").textContent = `${job.options?.llm_mode === "mock" ? "Mock LLM · " : ""}${job.options?.method || "hybrid"} · ${job.options?.max_steps || "?"} max steps`;

    const source = new EventSource(`/api/runs/${job.id}/events?after=0`);
    app.jobES = source;
    source.onmessage = (message) => {
      let event;
      try { event = JSON.parse(message.data); } catch { return; }
      handleJobEvent(event);
    };
    source.onerror = () => {
      if (app.job && ["completed", "failed", "cancelled"].includes(app.job.status)) {
        source.close();
        app.jobES = null;
      } else if (source.readyState === EventSource.CLOSED) {
        $("#batchStatus").textContent = `${app.job.id} · connection closed`;
      }
    };
  }

  function handleJobEvent(event) {
    switch (event.type) {
      case "job_start": {
        if (app.job) {
          app.job.total = event.total;
          app.job.options = event.options || app.job.options;
        }
        $("#batchStatus").textContent = `${event.job_id} · running · ${event.dataset}`;
        break;
      }
      case "question_start": {
        app.results.set(event.id, {
          index: event.index,
          id: event.id,
          question: event.question,
          pending: true,
          answer: "",
          gold: "",
          em: null,
          tool_calls: 0,
          total_tokens: 0,
          skills: [],
        });
        renderBatchTable();
        break;
      }
      case "question_done": {
        app.results.set(event.id, { ...event.result, pending: false });
        renderBatchTable();
        break;
      }
      case "progress": {
        updateBatchMetrics(event);
        break;
      }
      case "job_done": {
        app.job = { ...(app.job || {}), ...(event.job || {}) };
        finishBatch(event.job || app.job, "completed");
        break;
      }
      case "job_error": {
        app.job = { ...(app.job || {}), ...(event.job || {}) };
        finishBatch({ ...(app.job || {}), error: event.message }, "failed");
        toast(event.message || "Batch failed", true);
        break;
      }
      case "ping":
      default:
        break;
    }
  }

  function finishBatch(job, status) {
    $("#batchStatus").textContent = `${job.id} · ${status} · ${job.completed}/${job.total} answered`;
    $("#batchProgress").style.width = `${job.total ? (job.completed / job.total) * 100 : 0}%`;
    $("#cancelBatch").classList.add("hidden");
    $("#startBatch").disabled = false;
    $("#startBatch").textContent = "Start run";
    if (app.jobES) {
      app.jobES.close();
      app.jobES = null;
    }
    renderBatchMetrics(job);
  }

  function updateBatchMetrics(progress) {
    $("#mProgress").textContent = `${progress.completed} / ${progress.total}`;
    $("#mProgressSub").textContent = `${progress.total - progress.completed} remaining`;
    $("#batchProgress").style.width = `${progress.total ? (progress.completed / progress.total) * 100 : 0}%`;
    const isTest = app.job?.dataset === "test";
    $("#mEM").textContent = isTest ? "—" : pct(progress.em);
    $("#mCalls").textContent = fmt(progress.tool_calls);
    $("#mCallsSub").textContent = `avg ${(progress.completed ? progress.tool_calls / progress.completed : 0).toFixed(1)} / q`;
    $("#mTokens").textContent = fmt(progress.total_tokens);
    $("#mTokensSub").textContent = `avg ${fmt(progress.completed ? Math.round(progress.total_tokens / progress.completed) : 0)} / q`;
  }

  function renderBatchMetrics(job) {
    if (!job) return;
    $("#mProgress").textContent = `${job.completed || 0} / ${job.total || 0}`;
    $("#mProgressSub").textContent = job.elapsed_s ? `${job.elapsed_s}s elapsed` : "not started";
    $("#mEM").textContent = job.dataset === "test" || !job.scored ? "—" : pct(job.em);
    $("#mCalls").textContent = fmt(job.tool_calls);
    $("#mCallsSub").textContent = `avg ${job.avg_tool_calls ?? 0} / q`;
    $("#mTokens").textContent = fmt(job.total_tokens);
    $("#mTokensSub").textContent = `avg ${fmt(Math.round(job.avg_tokens || 0))} / q`;
    $("#batchProgress").style.width = `${job.total ? ((job.completed || 0) / job.total) * 100 : 0}%`;
  }

  function renderBatchTable() {
    const body = $("#batchBody");
    const rows = Array.from(app.results.values()).sort((a, b) => a.index - b.index);
    if (!rows.length) {
      body.innerHTML = `<tr class="table-empty"><td colspan="9">Results appear here as the run progresses. Click a row to inspect its trajectory.</td></tr>`;
      return;
    }
    body.innerHTML = rows
      .map((row) => {
        const skillTags = (row.skills || []).map((name) => `<span class="skill-tag">${esc(name)}</span>`).join("");
        return `
          <tr data-id="${esc(row.id)}" class="${row.pending ? "running" : ""}">
            <td>${row.index + 1}</td>
            <td><code style="font-size:10px">${esc(row.id)}</code></td>
            <td class="q-cell"><div class="clamp-2">${esc(row.question)}</div></td>
            <td class="a-cell"><div class="clamp-2">${esc(row.answer || (row.pending ? "running…" : "—"))}</div></td>
            <td><div class="clamp-2">${esc(row.gold || "—")}</div></td>
            <td>${emBadge(row.em, row.pending)}</td>
            <td>${row.tool_calls ?? "—"}</td>
            <td>${fmt(row.total_tokens || 0)}</td>
            <td>${skillTags || "—"}</td>
          </tr>`;
      })
      .join("");
  }

  function emBadge(value, pending) {
    if (pending) return `<span class="em-badge pending">…</span>`;
    if (value === true) return `<span class="em-badge hit">1</span>`;
    if (value === false) return `<span class="em-badge miss">0</span>`;
    return `<span class="em-badge pending">—</span>`;
  }

  async function loadLatestRun() {
    try {
      const data = await api("/api/runs");
      const latest = (data.runs || []).find((run) => ["completed", "failed", "cancelled"].includes(run.status));
      if (!latest) return;
      const detail = await api(`/api/runs/${latest.id}`);
      app.job = latest;
      app.results = new Map();
      for (const result of detail.results || []) {
        app.results.set(result.id, { ...result, pending: false });
      }
      renderBatchTable();
      renderBatchMetrics(latest);
      $("#batchStatus").textContent = `${latest.id} · ${latest.status} · restored`;
      $("#downloadPred").href = `/api/runs/${latest.id}/download`;
      $("#downloadPred").classList.remove("disabled");
      $("#cancelBatch").classList.add("hidden");
    } catch {
      /* no previous runs */
    }
  }

  /* ---------------------------------------------------------------- system */
  function renderSystem() {
    const status = app.status;
    if (!status) return;
    const llm = status.llm || {};
    const retrieval = status.retrieval || {};
    const corpus = retrieval.corpus || {};
    const methods = retrieval.methods || [];
    const available = retrieval.available || [];

    $("#systemHealth").innerHTML = `
      <div class="health-row"><span>LLM</span><span class="${llm.mock ? "health-warn" : "health-ok"}">${esc(llm.mock ? "mock (no key)" : llm.llm_model || "ready")}</span></div>
      <div class="health-row"><span>Corpus</span><span class="${corpus.ready ? "health-ok" : "health-bad"}">${corpus.ready ? fmt(corpus.documents) + " docs" : "not built"}</span></div>
      <div class="health-row"><span>Retrievers</span><span class="${available.length === 3 ? "health-ok" : "health-warn"}">${available.length} / 3</span></div>
      <div class="health-row"><span>Skills</span><span class="health-ok">${(status.skills || []).length} loaded</span></div>
      <div class="health-row"><span>Uptime</span><span>${Math.round(status.app?.uptime_s || 0)}s</span></div>`;

    $("#sysDocs").textContent = corpus.ready ? `${fmt(corpus.documents)} docs` : "not built";
    $("#sysRetrieval").innerHTML = methods
      .map((method) => {
        const detail =
          method.name === "sparse"
            ? method.backend || "SQLite FTS5 / BM25"
            : `${method.model || ""}${method.dim ? ` · ${method.dim}d` : ""}${method.documents ? ` · ${fmt(method.documents)} vectors` : ""}`;
        return `
          <div class="retrieval-row">
            <span class="r-dot ${method.available ? "ok" : ""}"></span>
            <span><strong>${esc(method.label || method.name)}</strong><small>${esc(detail)}</small></span>
          </div>`;
      })
      .join("");

    const tools = status.tools || [];
    $("#sysToolCount").textContent = `${tools.length} tools`;
    $("#sysTools").innerHTML = tools
      .map(
        (tool) => `
          <div class="tool-row">
            <span class="tool-name">${esc(tool.name)}</span>
            <span class="tool-desc">${esc(short(tool.description, 190))}</span>
          </div>`
      )
      .join("");

    const skills = status.skills || [];
    $("#sysSkillCount").textContent = `${skills.length} skills`;
    $("#sysSkills").innerHTML = skills
      .map(
        (skill) => `
          <div class="skill-row">
            <button class="skill-name link-btn" data-skill="${esc(skill.name)}" style="text-align:left;text-decoration:none">${esc(skill.name)}</button>
            <span class="skill-desc">${esc(short(skill.description, 180))}</span>
          </div>`
      )
      .join("");

    $("#sysRuntime").innerHTML = `
      <dl class="kv">
        <dt>model</dt><dd>${esc(llm.llm_model || "—")}</dd>
        <dt>base url</dt><dd>${esc(llm.llm_base_url || "—")}</dd>
        <dt>mode</dt><dd>${esc(llm.llm_mode || "—")}${llm.llm_configured ? " · key present" : " · no key"}</dd>
        <dt>device</dt><dd>${esc(status.runtime?.device || "auto")}</dd>
        <dt>max steps</dt><dd>${esc(llm.max_steps ?? "—")}</dd>
        <dt>top-k</dt><dd>${esc(llm.retrieval_top_k ?? "—")}</dd>
        <dt>context</dt><dd>${fmt(status.runtime?.max_context_chars || 0)} chars · summarise ${status.runtime?.summarize_context ? "on" : "off"}</dd>
      </dl>`;
  }

  /* ---------------------------------------------------------------- modals */
  function bindModals() {
    document.addEventListener("click", (event) => {
      if (event.target.closest("[data-close]")) {
        closeModals();
        return;
      }
      const docButton = event.target.closest("[data-doc]");
      if (docButton) {
        event.preventDefault();
        openDoc(docButton.dataset.doc, Number(docButton.dataset.start || 0));
        return;
      }
      const skillButton = event.target.closest("[data-skill]");
      if (skillButton) {
        event.preventDefault();
        openSkill(skillButton.dataset.skill);
        return;
      }
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeModals();
    });
    $("#docMore").addEventListener("click", () => {
      if (app.doc && app.doc.next_start !== null && app.doc.next_start !== undefined) {
        openDoc(app.doc.doc_id, app.doc.next_start);
      }
    });
  }

  function openModal(id) {
    $(id).classList.remove("hidden");
    document.body.style.overflow = "hidden";
  }

  function closeModals() {
    $$(".modal").forEach((modal) => modal.classList.add("hidden"));
    document.body.style.overflow = "";
  }

  async function openDoc(docId, start = 0) {
    const body = $("#docBody");
    $("#docTitle").textContent = `Document ${docId}`;
    $("#docKicker").textContent = "Corpus document";
    $("#docMeta").textContent = "";
    $("#docSource").classList.add("hidden");
    $("#docMore").classList.add("hidden");
    body.innerHTML = `<p class="soft">Loading document…</p>`;
    openModal("#docModal");
    try {
      const chunk = await api(`/api/documents/${encodeURIComponent(docId)}?start=${start}&max_chars=6000`);
      app.doc = chunk;
      $("#docTitle").textContent = `Document ${chunk.doc_id}`;
      const pre = document.createElement("pre");
      pre.className = "doc-chunk";
      pre.textContent = chunk.text || "";
      body.innerHTML = "";
      body.appendChild(pre);
      if (chunk.url) {
        const source = $("#docSource");
        source.href = chunk.url;
        source.classList.remove("hidden");
      }
      $("#docMeta").textContent = `${chunk.start}–${chunk.end} of ${chunk.total_chars} chars${chunk.has_more ? " · more available" : ""}`;
      $("#docMore").classList.toggle("hidden", !chunk.has_more);
    } catch (error) {
      body.innerHTML = `<p style="color:var(--red)">${esc(error.message)}</p>`;
    }
  }

  async function openSkill(name) {
    const body = $("#docBody");
    $("#docTitle").textContent = name;
    $("#docKicker").textContent = "Agent skill";
    $("#docMeta").textContent = "";
    $("#docSource").classList.add("hidden");
    $("#docMore").classList.add("hidden");
    body.innerHTML = `<p class="soft">Loading skill…</p>`;
    openModal("#docModal");
    try {
      const skill = await api(`/api/skills/${encodeURIComponent(name)}`);
      $("#docTitle").textContent = skill.name;
      $("#docKicker").textContent = "Agent skill · SKILL.md";
      $("#docMeta").textContent = `${(skill.files?.references || []).length} references`;
      const markdown = document.createElement("div");
      markdown.className = "skill-md";
      markdown.textContent = skill.markdown || "";
      body.innerHTML = "";
      body.appendChild(markdown);
      for (const reference of skill.references || []) {
        const details = document.createElement("details");
        details.style.marginTop = "14px";
        const summary = document.createElement("summary");
        summary.className = "micro";
        summary.style.cursor = "pointer";
        summary.textContent = `references/${reference.name}`;
        const pre = document.createElement("pre");
        pre.className = "skill-md";
        pre.style.marginTop = "8px";
        pre.textContent = reference.content || "";
        details.append(summary, pre);
        body.appendChild(details);
      }
    } catch (error) {
      body.innerHTML = `<p style="color:var(--red)">${esc(error.message)}</p>`;
    }
  }

  function openTrace(result) {
    const body = $("#traceBody");
    $("#traceTitle").textContent = short(result.question, 120);
    const chips = [];
    if (result.em !== null && result.em !== undefined) chips.push(emBadge(result.em));
    if (result.gold) chips.push(`<span class="chip">gold: ${esc(short(result.gold, 40))}</span>`);
    if (result.tool_calls !== undefined) chips.push(`<span class="chip">${result.tool_calls} calls</span>`);
    if (result.total_tokens !== undefined) chips.push(`<span class="chip">${fmt(result.total_tokens)} tokens</span>`);
    if (result.duration_s) chips.push(`<span class="chip">${result.duration_s}s</span>`);
    (result.skills || []).forEach((name) => chips.push(`<span class="chip">${esc(name)}</span>`));

    const items = itemsFromTrajectory(result.trajectory || []);
    body.innerHTML = `
      <div class="trace-modal-question">${esc(result.question)}</div>
      <div class="trace-modal-meta">${chips.join("")}</div>
      <div class="modal-trace trace">
        ${items.length ? traceHTML(items) : `<p class="soft">No trajectory recorded.</p>`}
      </div>`;
    openModal("#traceModal");
  }

  function itemsFromTrajectory(trajectory) {
    const items = [];
    for (const entry of trajectory) {
      const kind = entry.kind || entry.type;
      const step = entry.step || 0;
      if (kind === "assistant") {
        if (entry.content && entry.content.trim()) {
          items.push({
            kind: "thought",
            step,
            content: entry.content,
            tokens: entry.tokens || null,
            finalization: Boolean(entry.finalization),
          });
        }
      } else if (kind === "tool_call") {
        items.push({
          kind: "tool",
          step,
          callId: entry.call_id,
          tool: entry.tool,
          args: entry.arguments || {},
          result: null,
          status: "running",
          forced: Boolean(entry.forced),
        });
      } else if (kind === "tool_result") {
        const match = items.find((item) => item.kind === "tool" && item.callId === entry.call_id);
        if (match) {
          match.result = entry.result;
          match.status = "done";
        } else {
          items.push({
            kind: "tool",
            step,
            callId: entry.call_id,
            tool: entry.tool,
            args: {},
            result: entry.result,
            status: "done",
          });
        }
      } else if (kind === "skill") {
        if (entry.name) {
          items.push({
            kind: "skill",
            step,
            name: entry.name,
            reason: entry.reason,
            source: entry.source,
            preview: entry.preview || "",
          });
        }
      } else if (kind === "final") {
        items.push({
          kind: "final",
          step,
          answer: entry.answer || "",
          confidence: entry.confidence,
          reason: entry.reason || "",
        });
      } else if (kind === "error") {
        items.push({ kind: "error", step, message: entry.message || "Error" });
      }
    }
    return items;
  }

  /* ------------------------------------------------------------------ start */
  init();

  $("#copyCommands")?.addEventListener("click", () => copyText($("#sysCommands").textContent));
})();
