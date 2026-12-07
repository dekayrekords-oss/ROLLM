(() => {
  const state = {
    status: null,
    showOccupancy: false,
    attachedImageBase64: null,
    busy: false,
  };

  const els = {
    messages: document.getElementById("chat-messages"),
    form: document.getElementById("chat-form"),
    input: document.getElementById("chat-input"),
    sendBtn: document.getElementById("send-btn"),
    imageInput: document.getElementById("image-input"),
    attachmentBar: document.getElementById("attachment-bar"),
    attachmentName: document.getElementById("attachment-name"),
    clearAttachment: document.getElementById("clear-attachment"),
    canvas: document.getElementById("sim-canvas"),
    toggleOcc: document.getElementById("toggle-occ-btn"),
    resetSim: document.getElementById("reset-sim-btn"),
    improveNow: document.getElementById("improve-now-btn"),
    diagnoseBtn: document.getElementById("diagnose-btn"),
    healDemoBtn: document.getElementById("heal-demo-btn"),
    eurekaBtn: document.getElementById("eureka-btn"),
    faultSelect: document.getElementById("fault-mode-select"),
  };

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderMarkdownLite(text) {
    const escaped = escapeHtml(text);
    const lines = escaped.split("\n");
    let html = "";
    let inList = false;

    for (const rawLine of lines) {
      let line = rawLine
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/`([^`]+)`/g, "<code>$1</code>");
      if (line.trim().startsWith("- ")) {
        if (!inList) {
          html += "<ul>";
          inList = true;
        }
        html += `<li>${line.trim().slice(2)}</li>`;
      } else {
        if (inList) {
          html += "</ul>";
          inList = false;
        }
        if (line.trim().length > 0) {
          html += `<p>${line}</p>`;
        }
      }
    }
    if (inList) html += "</ul>";
    return html;
  }

  function appendUserMessage(text, imageName) {
    const art = document.createElement("article");
    art.className = "msg msg-user";
    art.innerHTML = `
      <div class="msg-meta">
        <span class="msg-author">Operator</span>
        ${imageName ? `<span class="msg-tag">img: ${escapeHtml(imageName)}</span>` : ""}
      </div>
      <div class="msg-body"><p>${escapeHtml(text)}</p></div>
    `;
    els.messages.appendChild(art);
    els.messages.scrollTop = els.messages.scrollHeight;
  }

  function appendAssistantMessage(data) {
    const art = document.createElement("article");
    art.className = "msg msg-assistant";
    const expId = data.experience_id;
    const diffText = data.tool_data && data.tool_data.self_heal && data.tool_data.self_heal.diff
      ? `<div class="diff-block">${escapeHtml(data.tool_data.self_heal.diff)}</div>`
      : "";
    const autoNote = data.auto_weight_update
      ? `<div class="neural-note">Auto-improved weights (${escapeHtml(data.auto_weight_update.trigger)}): v${data.auto_weight_update.version} · LM ${data.auto_weight_update.before.lm_loss} → ${data.auto_weight_update.after.lm_loss} · promoted=${data.auto_weight_update.promoted}</div>`
      : "";

    art.innerHTML = `
      <div class="msg-meta">
        <span class="msg-author">ROLLM · ${escapeHtml(data.model_summary.weight_fingerprint)}</span>
        <span class="msg-tag">${escapeHtml(data.intent)} (${Math.round((data.neural_confidence || 0) * 100)}%)</span>
      </div>
      <div class="msg-body">
        ${renderMarkdownLite(data.reply)}
        ${diffText}
        ${autoNote}
      </div>
      <div class="msg-actions" data-exp-id="${expId}">
        <button type="button" class="fb-btn" data-action="up">Helpful (+reward)</button>
        <button type="button" class="fb-btn" data-action="down">Needs Fix (-reward)</button>
        <button type="button" class="fb-btn" data-action="correct">Teach / Correct</button>
      </div>
    `;

    const actions = art.querySelector(".msg-actions");
    actions.addEventListener("click", async (ev) => {
      const btn = ev.target.closest("button");
      if (!btn) return;
      const action = btn.dataset.action;
      if (action === "up" || action === "down") {
        const rating = action === "up" ? 1 : -1;
        await fetch("/api/feedback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ experience_id: expId, rating, trigger_improve: false }),
        });
        actions.querySelectorAll(".fb-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        refreshStatus();
      } else if (action === "correct") {
        if (art.querySelector(".correction-box")) return;
        const box = document.createElement("div");
        box.className = "correction-box";
        box.innerHTML = `
          <input type="text" placeholder="Enter corrected response to train ROLLM LoRA weights…" />
          <button type="button" class="primary-btn compact">Save &amp; Train</button>
        `;
        art.appendChild(box);
        const inp = box.querySelector("input");
        const saveBtn = box.querySelector("button");
        inp.focus();
        saveBtn.addEventListener("click", async () => {
          const val = inp.value.trim();
          if (!val) return;
          saveBtn.disabled = true;
          saveBtn.textContent = "Training…";
          const resp = await fetch("/api/feedback", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              experience_id: expId,
              rating: 1,
              corrected_response: val,
              trigger_improve: true,
            }),
          });
          const res = await resp.json();
          box.innerHTML = `<span class="badge-ok">Learned &amp; updated weights (promoted=${res.weight_update ? res.weight_update.promoted : false})</span>`;
          refreshStatus();
        });
      }
    });

    els.messages.appendChild(art);
    els.messages.scrollTop = els.messages.scrollHeight;
  }

  function drawSimulator(snapshot) {
    if (!snapshot || !els.canvas) return;
    const ctx = els.canvas.getContext("2d");
    const W = els.canvas.width;
    const H = els.canvas.height;
    const ws = snapshot.world_size || 10.0;
    const toPx = (wx, wy) => [(wx / ws) * W, (1 - wy / ws) * H];

    ctx.fillStyle = "#0b1017";
    ctx.fillRect(0, 0, W, H);

    // Subtle workspace perimeter guides
    ctx.strokeStyle = "rgba(255,255,255,0.06)";
    ctx.lineWidth = 1;
    ctx.strokeRect(8, 8, W - 16, H - 16);

    // Optional nvblox 8x8 occupancy overlay
    if (state.showOccupancy && snapshot.perception && snapshot.perception.occupancy_grid) {
      const grid = snapshot.perception.occupancy_grid;
      const cellW = W / 8;
      const cellH = H / 8;
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
          if (grid[r][c] === 1) {
            ctx.fillStyle = "rgba(245, 158, 11, 0.22)";
            ctx.fillRect(c * cellW, r * cellH, cellW, cellH);
          }
        }
      }
    }

    // Obstacles
    for (const obs of snapshot.obstacles || []) {
      const [px, py] = toPx(obs.x, obs.y);
      const pr = (obs.radius / ws) * W;
      ctx.beginPath();
      ctx.arc(px, py, pr, 0, Math.PI * 2);
      ctx.fillStyle = "#3b4758";
      ctx.fill();
      ctx.strokeStyle = "#64748b";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    // Objects & Drop Bin
    for (const obj of snapshot.objects || []) {
      const [px, py] = toPx(obj.x, obj.y);
      const pr = (obj.radius / ws) * W;
      const [r, g, b] = obj.color || [200, 200, 200];
      ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
      if (obj.name === "green_bin") {
        ctx.fillRect(px - pr, py - pr, pr * 2, pr * 2);
        ctx.strokeStyle = "rgba(255,255,255,0.35)";
        ctx.strokeRect(px - pr, py - pr, pr * 2, pr * 2);
      } else {
        ctx.beginPath();
        ctx.arc(px, py, pr, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = "#cbd5e1";
      ctx.font = "11px JetBrains Mono, monospace";
      ctx.fillText(obj.name, px - pr, py - pr - 5);
    }

    // Robot trail
    const trail = snapshot.trail || [];
    if (trail.length > 1) {
      ctx.beginPath();
      trail.forEach((pt, i) => {
        const [tx, ty] = toPx(pt[0], pt[1]);
        if (i === 0) ctx.moveTo(tx, ty);
        else ctx.lineTo(tx, ty);
      });
      ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    // Target crosshair
    if (snapshot.target) {
      const [tx, ty] = toPx(snapshot.target.x, snapshot.target.y);
      ctx.strokeStyle = "rgba(118, 185, 0, 0.85)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(tx - 7, ty);
      ctx.lineTo(tx + 7, ty);
      ctx.moveTo(tx, ty - 7);
      ctx.lineTo(tx, ty + 7);
      ctx.stroke();
    }

    // Robot body + heading indicator
    const rob = snapshot.robot;
    if (rob) {
      const [rx, ry] = toPx(rob.x, rob.y);
      const rr = (0.46 / ws) * W;
      ctx.beginPath();
      ctx.arc(rx, ry, rr, 0, Math.PI * 2);
      ctx.fillStyle = "#0ea5e9";
      ctx.fill();
      ctx.strokeStyle = "#e0f2fe";
      ctx.lineWidth = 2;
      ctx.stroke();

      const hx = rx + Math.cos(rob.theta) * (rr + 8);
      const hy = ry - Math.sin(rob.theta) * (rr + 8);
      ctx.beginPath();
      ctx.moveTo(rx, ry);
      ctx.lineTo(hx, hy);
      ctx.strokeStyle = "#76b900";
      ctx.lineWidth = 2.5;
      ctx.stroke();
    }
  }

  function renderLossChart(history) {
    const box = document.getElementById("loss-chart");
    if (!history || history.length === 0) {
      box.innerHTML = `<span class="muted mono">No weight versions recorded yet.</span>`;
      return;
    }
    const W = 380;
    const H = 96;
    const pad = 16;
    const losses = history.map((h) => h.new_lm_loss);
    const maxL = Math.max(...losses, 0.5);
    const minL = Math.min(...losses, 0);
    const span = Math.max(maxL - minL, 0.1);

    const pts = history.map((h, i) => {
      const x = history.length === 1 ? W / 2 : pad + (i / (history.length - 1)) * (W - pad * 2);
      const y = H - pad - ((h.new_lm_loss - minL) / span) * (H - pad * 2);
      return [x, y, h];
    });
    const pathD = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
    const dots = pts
      .map(
        ([x, y, h]) =>
          `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.5" fill="${h.promoted ? "#76b900" : "#f59e0b"}"><title>v${h.version}: LM=${h.new_lm_loss}, ActionMSE=${h.new_action_mse}</title></circle>`
      )
      .join("");

    box.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
        <path d="${pathD}" fill="none" stroke="#76b900" stroke-width="2" />
        ${dots}
        <text x="${pad}" y="12" fill="#9aa7b8" font-size="10" font-family="JetBrains Mono">LM max ${maxL.toFixed(2)}</text>
        <text x="${W - 95}" y="12" fill="#76b900" font-size="10" font-family="JetBrains Mono">latest ${losses[losses.length - 1].toFixed(2)}</text>
      </svg>
    `;
  }

  function renderStatus(s) {
    state.status = s;
    const ms = s.model_summary;
    const hist = s.weight_history || [];
    const latestVer = hist.length ? hist[hist.length - 1].version : 1;

    document.getElementById("hdr-device").textContent = s.device;
    document.getElementById("hdr-fingerprint").textContent = ms.weight_fingerprint;
    document.getElementById("hdr-version").textContent = `v${latestVer}`;
    document.getElementById("hdr-lora").textContent = ms.lora_delta_norm.toFixed(3);

    // Tab 1: Robot, Brain & Safety Guard
    drawSimulator(s.snapshot);
    const rob = s.snapshot.robot;
    document.getElementById("sim-pose").textContent = `(${rob.x.toFixed(1)}, ${rob.y.toFixed(1)}) θ=${rob.theta.toFixed(1)}`;
    const bt = s.brain_telemetry || {};
    const hzEl = document.getElementById("brain-hz");
    if (hzEl) {
      hzEl.textContent = bt.motion_ros2_avg_ms
        ? `${bt.motion_ros2_avg_ms.toFixed(2)}ms · ${Math.round(bt.effective_control_hz)}Hz`
        : "ready (<0.5ms)";
    }
    const saf = s.safety_stats || {};
    const safEl = document.getElementById("safety-summary");
    if (safEl) {
      safEl.textContent = `${saf.shielded || 0} shielded · ${saf.e_stops || 0} E-stop`;
    }
    document.getElementById("sim-held").textContent = `${rob.held_object || "none"} · ${(s.snapshot.delivered_objects || []).length} delivered`;

    const detList = document.getElementById("detection-list");
    const objs = (s.snapshot.perception && s.snapshot.perception.objects) || [];
    detList.innerHTML = objs.length
      ? objs
          .map(
            (o) =>
              `<li><span>${escapeHtml(o.label)}</span><span>(${o.world_x.toFixed(1)}, ${o.world_y.toFixed(1)}) · ${Math.round(o.confidence * 100)}%</span></li>`
          )
          .join("")
      : `<li><span>No objects detected</span><span>—</span></li>`;

    // Tab 2: Weights & LoRA
    document.getElementById("w-total-params").textContent = ms.total_params.toLocaleString();
    document.getElementById("w-lora-params").textContent = ms.lora_params.toLocaleString();
    document.getElementById("w-replay-text").textContent = `${s.replay_counts.total_text} (${s.replay_counts.unconsumed_text} new)`;
    document.getElementById("w-replay-traj").textContent = `${s.replay_counts.total_trajectories} (${s.replay_counts.unconsumed_trajectories} new)`;
    renderLossChart(hist);

    const wl = document.getElementById("weight-ledger");
    wl.innerHTML = [...hist]
      .reverse()
      .slice(0, 8)
      .map(
        (h) => `
      <div class="ledger-row">
        <div class="ledger-top">
          <span class="mono">v${h.version} · ${escapeHtml(h.trigger)}</span>
          <span class="${h.promoted ? "badge-ok" : "badge-warn"}">${h.promoted ? "PROMOTED" : "ROLLED BACK"}</span>
        </div>
        <div class="muted mono">LM ${h.prev_lm_loss} → ${h.new_lm_loss} | ActMSE ${h.prev_action_mse} → ${h.new_action_mse} | fp ${escapeHtml(h.weight_fingerprint)}</div>
      </div>`
      )
      .join("");

    // Tab 3: Self-Heal & NITROS
    const hl = document.getElementById("heal-ledger");
    const heals = s.heal_history || [];
    hl.innerHTML = heals.length
      ? heals
          .slice(0, 6)
          .map(
            (ev) => `
          <div class="ledger-row">
            <div class="ledger-top">
              <span class="mono">${escapeHtml(ev.target_file)}</span>
              <span class="${ev.sandbox_passed ? "badge-ok" : "badge-warn"}">${ev.sandbox_passed ? "SANDBOX PASS" : "BLOCKED"}</span>
            </div>
            <div>${escapeHtml(ev.patch_summary)}</div>
          </div>`
          )
          .join("")
      : `<div class="ledger-row muted">No repair events yet. Click "Inject &amp; Heal" to run a live sandboxed repair demo.</div>`;

    document.getElementById("ros-transport").textContent = s.ros_bridge.transport;
    const tbody = document.getElementById("topic-tbody");
    tbody.innerHTML = (s.topics || [])
      .map(
        (t) => `<tr><td>${escapeHtml(t.topic)}</td><td>${t.count}</td><td>${escapeHtml(t.qos)}</td></tr>`
      )
      .join("");
  }

  async function refreshStatus() {
    const resp = await fetch("/api/status");
    const data = await resp.json();
    renderStatus(data);
  }

  async function sendChat(message) {
    if (state.busy || !message.trim()) return;
    state.busy = true;
    els.sendBtn.disabled = true;
    els.sendBtn.textContent = "Thinking…";

    const imgName = state.attachedImageBase64 ? els.attachmentName.textContent : null;
    appendUserMessage(message, imgName);

    const payload = {
      message,
      image_base64: state.attachedImageBase64,
      auto_improve: true,
    };
    state.attachedImageBase64 = null;
    els.attachmentBar.hidden = true;
    els.imageInput.value = "";

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      appendAssistantMessage(data);
      await refreshStatus();
    } catch (err) {
      appendAssistantMessage({
        experience_id: 0,
        intent: "error",
        neural_confidence: 0,
        reply: `Request failed: ${err.message}`,
        model_summary: { weight_fingerprint: "offline" },
        tool_data: {},
      });
    } finally {
      state.busy = false;
      els.sendBtn.disabled = false;
      els.sendBtn.textContent = "Send";
    }
  }

  // Event bindings
  els.form.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = els.input.value.trim();
    if (!text) return;
    els.input.value = "";
    sendChat(text);
  });

  document.querySelectorAll(".prompt-btn").forEach((btn) => {
    btn.addEventListener("click", () => sendChat(btn.dataset.prompt));
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".tab-pane").forEach((p) => {
        p.classList.remove("active");
        p.hidden = true;
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      const pane = document.getElementById(`pane-${btn.dataset.tab}`);
      pane.classList.add("active");
      pane.hidden = false;
    });
  });

  els.imageInput.addEventListener("change", () => {
    const file = els.imageInput.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      state.attachedImageBase64 = reader.result;
      els.attachmentName.textContent = file.name;
      els.attachmentBar.hidden = false;
    };
    reader.readAsDataURL(file);
  });

  els.clearAttachment.addEventListener("click", () => {
    state.attachedImageBase64 = null;
    els.attachmentBar.hidden = true;
    els.imageInput.value = "";
  });

  els.toggleOcc.addEventListener("click", () => {
    state.showOccupancy = !state.showOccupancy;
    els.toggleOcc.textContent = state.showOccupancy ? "Hide Occupancy" : "Occupancy";
    if (state.status) drawSimulator(state.status.snapshot);
  });

  els.resetSim.addEventListener("click", async () => {
    await fetch("/api/sim/reset", { method: "POST" });
    await refreshStatus();
  });

  els.canvas.addEventListener("click", async (ev) => {
    if (!state.status || state.busy) return;
    const rect = els.canvas.getBoundingClientRect();
    const ws = state.status.snapshot.world_size || 10.0;
    const wx = ((ev.clientX - rect.left) / rect.width) * ws;
    const wy = (1 - (ev.clientY - rect.top) / rect.height) * ws;
    sendChat(`navigate to waypoint (${wx.toFixed(1)}, ${wy.toFixed(1)})`);
  });

  els.improveNow.addEventListener("click", async () => {
    els.improveNow.disabled = true;
    els.improveNow.textContent = "Training…";
    try {
      await fetch("/api/weights/improve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ trigger: "ui_button" }),
      });
      await refreshStatus();
    } finally {
      els.improveNow.disabled = false;
      els.improveNow.textContent = "Improve Now";
    }
  });

  els.diagnoseBtn.addEventListener("click", () => sendChat("check and heal your own code for bugs"));
  els.healDemoBtn.addEventListener("click", () => {
    const mode = els.faultSelect.value;
    const phrase =
      mode === "zero_division"
        ? "inject a demo zero division bug and repair yourself automatically"
        : mode === "unclamped_velocity"
        ? "inject a demo velocity clamp bug and repair yourself automatically"
        : "inject a demo bug and repair yourself automatically";
    sendChat(phrase);
  });
  els.eurekaBtn.addEventListener("click", () => sendChat("evolve the robot controller using Eureka"));

  refreshStatus();
})();
