const $ = (id) => document.getElementById(id);
let busy = false;
let currentRequest = null;

async function request(path, data) {
  const options = data === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(data)
  };
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) {
    const error = new Error(body.error || "Request failed");
    error.cancelled = body.cancelled === true;
    throw error;
  }
  return body;
}

function drawChart(rows) {
  const svg = $("chart");
  $("chart-empty").hidden = rows.length > 0;
  svg.toggleAttribute("hidden", rows.length === 0);
  svg.replaceChildren();
  if (!rows.length) return;
  const ns = "http://www.w3.org/2000/svg";
  const maximum = Math.max(1, ...rows.flatMap(r => [r.input_tokens, r.cumulative_input_tokens, r.cumulative_output_tokens]));
  const x = (index) => rows.length === 1 ? 160 : 35 + index * 250 / (rows.length - 1);
  const y = (value) => 120 - value / maximum * 100;
  function element(name, attributes, text) {
    const node = document.createElementNS(ns, name);
    Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    svg.appendChild(node);
  }
  [0, 0.5, 1].forEach(fraction => {
    element("line", {x1: "35", y1: y(maximum * fraction), x2: "285", y2: y(maximum * fraction), stroke: "#32363a"});
    element("text", {x: "30", y: y(maximum * fraction) + 3, "text-anchor": "end"}, String(Math.round(maximum * fraction)));
  });
  [["input_tokens", "#9ee7ae"], ["cumulative_input_tokens", "#e8b979"], ["cumulative_output_tokens", "#93a9ed"]].forEach(([key, color]) => {
    element("polyline", {points: rows.map((r, i) => `${x(i)},${y(r[key])}`).join(" "), fill: "none", stroke: color, "stroke-width": "2"});
    rows.forEach((r, i) => element("circle", {cx: x(i), cy: y(r[key]), r: "2.5", fill: color}));
  });
  element("text", {x: "35", y: "140"}, "1");
  element("text", {x: "285", y: "140", "text-anchor": "end"}, `Turn ${rows.length}`);
}

function render(state) {
  const rows = state.statistics;
  const latest = rows.at(-1);
  $("model-name").textContent = `${state.model_name} · CPU`;
  $("turn-count").textContent = `${rows.length} ${rows.length === 1 ? "TURN" : "TURNS"}`;
  $("total-input").textContent = (latest?.cumulative_input_tokens ?? 0).toLocaleString();
  $("total-output").textContent = (latest?.cumulative_output_tokens ?? 0).toLocaleString();
  $("last-input").textContent = latest ? latest.input_tokens.toLocaleString() : "—";
  $("speed").textContent = latest?.tokens_per_second == null ? "—" : latest.tokens_per_second.toFixed(1);
  drawChart(rows);
  const container = $("conversation");
  const welcome = $("welcome");
  container.querySelectorAll(".message").forEach(node => node.remove());
  welcome.hidden = state.messages.length > 0;
  state.messages.forEach((message, index) => {
    const node = document.createElement("article");
    node.className = `message ${message.role === "user" ? "user" : "assistant"}`;
    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = message.role === "user" ? "Y" : "✳";
    const body = document.createElement("div");
    body.className = "message-body";
    const label = document.createElement("div");
    label.className = "message-label";
    label.textContent = message.role === "user" ? "You" : state.model_name;
    const content = document.createElement("div");
    content.className = "markdown";
    content.innerHTML = message.html;
    body.append(label, content);
    if (message.role === "assistant") {
      const row = rows[Math.floor(index / 2)];
      const meta = document.createElement("div");
      meta.className = "turn-meta";
      const rate = row.tokens_per_second == null ? "n/a" : `${row.tokens_per_second.toFixed(1)} tok/s`;
      meta.textContent = `${row.input_tokens} input · ${row.output_tokens} output · ${rate} · ${row.total_seconds.toFixed(2)}s`;
      body.appendChild(meta);
      if (row.hit_token_limit) {
        const warning = document.createElement("div");
        warning.className = "limit-warning";
        warning.textContent = "Response reached the output token limit and may be incomplete. Increase --max-new-tokens for longer replies.";
        body.appendChild(warning);
      }
    }
    node.append(avatar, body);
    container.appendChild(node);
  });
  container.scrollTop = container.scrollHeight;
}

function setBusy(value) {
  busy = value;
  $("send").disabled = value;
  $("reset").disabled = value;
  $("send").textContent = value ? "…" : "↑";
}

function showError(error) {
  $("error").textContent = error.message;
  $("error").hidden = false;
}

function showPending(text, requestId) {
  const container = $("conversation");
  $("welcome").hidden = true;
  const node = document.createElement("article");
  node.className = "message user pending";
  const avatar = document.createElement("div");
  avatar.className = "avatar";
  avatar.textContent = "Y";
  const body = document.createElement("div");
  body.className = "message-body";
  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = "You";
  const content = document.createElement("div");
  content.className = "pending-content";
  content.textContent = text;
  const status = document.createElement("div");
  status.className = "pending-status";
  const timer = document.createElement("span");
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.className = "cancel";
  cancel.textContent = "Cancel";
  const start = performance.now();
  const updateTimer = () => {
    timer.textContent = `Processing your message for ${Math.floor((performance.now() - start) / 1000)}s`;
  };
  updateTimer();
  const interval = setInterval(updateTimer, 250);
  cancel.addEventListener("click", async () => {
    cancel.disabled = true;
    try {
      await request("/api/cancel", {request_id: requestId});
      timer.textContent = "Cancelling…";
      clearInterval(interval);
    } catch (error) {
      if (currentRequest?.node === node) showError(error);
      cancel.disabled = false;
    }
  });
  status.append(timer, cancel);
  body.append(label, content, status);
  node.append(avatar, body);
  container.append(node);
  container.scrollTop = container.scrollHeight;
  return {node, timer, cancel, interval};
}

$("form").addEventListener("submit", async event => {
  event.preventDefault();
  const text = $("message").value;
  if (busy || !text.trim()) return;
  $("error").hidden = true;
  setBusy(true);
  const requestId = crypto.randomUUID();
  currentRequest = showPending(text, requestId);
  $("message").value = "";
  $("message").style.height = "";
  $("message").focus();
  try {
    render(await request("/api/message", {text, request_id: requestId}));
  } catch (error) {
    currentRequest.timer.textContent = error.cancelled ? "Cancelled · not added to conversation" : "Not sent · not added to conversation";
    currentRequest.cancel.remove();
    if (!error.cancelled) showError(error);
  } finally {
    clearInterval(currentRequest.interval);
    currentRequest = null;
    setBusy(false);
    $("message").focus();
  }
});
$("message").addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("form").requestSubmit();
  }
});
$("message").addEventListener("input", event => {
  event.target.style.height = "auto";
  event.target.style.height = `${Math.min(event.target.scrollHeight, 160)}px`;
});
$("reset").addEventListener("click", async () => {
  if (busy) return;
  $("error").hidden = true;
  setBusy(true);
  try { render(await request("/api/reset", {})); }
  catch (error) { showError(error); }
  finally { setBusy(false); }
});
document.querySelectorAll("[data-prompt]").forEach(button => button.addEventListener("click", () => {
  $("message").value = button.dataset.prompt;
  $("message").focus();
}));
setBusy(true);
request("/api/state").then(render).catch(showError).finally(() => setBusy(false));
