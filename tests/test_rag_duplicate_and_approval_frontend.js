const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const appPath = path.join(__dirname, "..", "web", "app.js");
const source = fs.readFileSync(appPath, "utf8");

function extractFunction(src, signature) {
  const start = src.indexOf(signature);
  assert.notStrictEqual(start, -1, `Could not find ${signature} in web/app.js`);
  const bodyStart = src.indexOf("{", start);
  let depth = 0;
  let i = bodyStart;
  for (; i < src.length; i += 1) {
    if (src[i] === "{") depth += 1;
    else if (src[i] === "}") {
      depth -= 1;
      if (depth === 0) break;
    }
  }
  return src.slice(start, i + 1);
}

// Build a minimal DOM + fetch sandbox to test approval rendering, polling, and duplicate prevention.
function createElement(tag) {
  const listeners = {};
  const classes = new Set();
  const el = {
    tagName: tag.toUpperCase(),
    className: "",
    textContent: "",
    innerHTML: "",
    disabled: false,
    dataset: {},
    children: [],
    parentElement: null,
    classList: {
      add: (c) => classes.add(c),
      remove: (c) => classes.delete(c),
      contains: (c) => classes.has(c),
    },
    setAttribute(k, v) {
      this[k] = v;
    },
    append(...nodes) {
      nodes.forEach((n) => {
        this.children.push(n);
        n.parentElement = this;
      });
    },
    appendChild(n) {
      this.children.push(n);
      n.parentElement = this;
      return n;
    },
    removeChild(child) {
      const idx = this.children.indexOf(child);
      if (idx >= 0) this.children.splice(idx, 1);
      child.parentElement = null;
      return child;
    },
    remove() {
      if (this.parentElement && typeof this.parentElement.removeChild === "function") {
        this.parentElement.removeChild(this);
      }
    },
    addEventListener(evt, fn) {
      listeners[evt] = listeners[evt] || [];
      listeners[evt].push(fn);
    },
    async trigger(evt) {
      for (const fn of listeners[evt] || []) {
        await fn({ preventDefault() {} });
      }
    },
    querySelector(sel) {
      const cls = sel.startsWith(".") ? sel.slice(1) : sel;
      for (const c of this.children) {
        if ((c.className || "").split(/\s+/).includes(cls)) return c;
        if (c.querySelector) {
          const found = c.querySelector(sel);
          if (found) return found;
        }
      }
      return null;
    },
  };
  return el;
}

const snippet = [
  "let ragChatHistory = [];",
  "let ragConversationId = 'conv-test-1';",
  "const renderedBotMessages = [];",
  "function escapeUiHtml(v) { return String(v || ''); }",
  "function appendRagMessage(role, text, sources) {",
  "  const msg = createElement('div');",
  "  msg.role = role; msg.text = text; msg.sources = sources || [];",
  "  msg.className = 'rag-msg';",
  "  renderedBotMessages.push(msg);",
  "  return msg;",
  "}",
  extractFunction(source, "function discoveryStatusLabel("),
  extractFunction(source, "function discoverySourcesLabel("),
  "const ragRenderedApprovalTokens = new Set();",
  "const ragActiveApprovalPolls = new Map();",
  "const ragCompletedApprovalTokens = new Set();",
  extractFunction(source, "function resetRagApprovalTracking("),
  extractFunction(source, "function getLastBotAnswerText("),
  extractFunction(source, "function ragApprovalBelongsToCurrentConversation("),
  extractFunction(source, "function updateRagAnswerMessage("),
  extractFunction(source, "async function pollDiscoveryApproval("),
  extractFunction(source, "function renderDiscoveryApproval("),
  extractFunction(source, "function appendYoutubeDiscoveryResults("),
  "module.exports = { discoveryStatusLabel, renderDiscoveryApproval, pollDiscoveryApproval, appendYoutubeDiscoveryResults, resetRagApprovalTracking, renderedBotMessages, getHistory: () => ragChatHistory, setHistory: (h) => { ragChatHistory = h; }, setConversationId: (id) => { ragConversationId = id; } };",
].join("\n\n");

async function runTests() {
  let fetchCalls = [];
  let statusQueue = [];

  const sandbox = {
    module: { exports: {} },
    createElement,
    document: { createElement },
    setTimeout: (fn) => { fn(); return 0; },
    fetch: async (url, opts) => {
      fetchCalls.push({ url, opts });
      if (url === "/api/rag/discovery/approve") {
        return { ok: true, json: async () => ({ approval: { status: "approved" } }) };
      }
      if (url === "/api/rag/discovery/decline") {
        return { ok: true, json: async () => ({ approval: { status: "declined" } }) };
      }
      if (url.startsWith("/api/rag/discovery/status")) {
        const next = statusQueue.shift() || { approval: { status: "completed", response: { answer: "", sources: [] } } };
        return { ok: true, json: async () => next };
      }
      return { ok: false, json: async () => ({}) };
    },
  };

  vm.runInNewContext(snippet, sandbox);
  const api = sandbox.module.exports;

  // 1. Idempotent approval rendering: same token never renders twice; attaches to host message
  const host1 = createElement("div");
  host1.className = "rag-msg rag-msg-bot";
  const bubble1 = createElement("div");
  bubble1.className = "rag-bubble";
  host1.appendChild(bubble1);
  const hostMsg = host1;
  const approval = { token: "tok-dup-1", status: "pending", discovery_sources: ["newspaper", "youtube"] };
  const card1 = api.renderDiscoveryApproval(approval, hostMsg);
  const card2 = api.renderDiscoveryApproval(approval, hostMsg);
  assert.ok(card1, "First approval card should render");
  assert.strictEqual(card2, null, "Duplicate token must not render a second approval card");
  assert.strictEqual(hostMsg.children.length, 2, "Approval card should attach once inside the existing answer message");
  assert.strictEqual(api.renderedBotMessages.length, 0, "Should not append a redundant extra bot bubble");
  assert.strictEqual(
    fetchCalls.filter((c) => c.url.startsWith("/api/rag/discovery/status")).length,
    0,
    "Rendering a pending approval must not start completion polling before user action"
  );

  // 2. Rapid double-click on Approve sends ONLY ONE approve request & appends completed answer ONCE
  const approveBtn = card1.querySelector(".rag-discovery-approve");
  const statusEl = card1.querySelector(".rag-discovery-approval-status");
  assert.ok(approveBtn && statusEl);

  statusQueue = [
    { approval: { status: "processing" } },
    {
      approval: {
        status: "completed",
        response: {
          answer: "تم العثور على تغطية لحريق الوراق [1].",
          sources: [{ source_type: "youtube", title: "حريق الوراق", evidence_start_ms: 15000 }],
          evidence_found: true,
          insufficient_evidence: false,
        },
      },
    },
  ];

  await Promise.all([approveBtn.trigger("click"), approveBtn.trigger("click")]);
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  const approveCalls = fetchCalls.filter((c) => c.url === "/api/rag/discovery/approve");
  assert.strictEqual(approveCalls.length, 1, "Double-click Approve must only POST once");
  assert.strictEqual(api.renderedBotMessages.length, 0, "Completion must update the existing answer, not append a second bot bubble");
  assert.ok(String(bubble1.innerHTML).includes("تم العثور على تغطية لحريق الوراق"), "The original answer bubble must receive the completed answer");
  assert.ok(statusEl.textContent.includes("أدلة جديدة"), "Status must honestly indicate evidence was found");
  assert.strictEqual(
    hostMsg.children.length,
    1,
    "Completed approval card must be removed so the final message does not still ask for approval"
  );
  assert.strictEqual(
    hostMsg.querySelector(".rag-discovery-approval"),
    null,
    "No stale 'موافقة مطلوبة' card may remain next to the completed answer"
  );

  // 3. Re-polling an already completed token must be a complete no-op (no duplicate render)
  await api.pollDiscoveryApproval("tok-dup-1", card1, statusEl, approveBtn, card1.querySelector(".rag-discovery-decline"));
  assert.strictEqual(api.renderedBotMessages.length, 0, "Re-polling completed token must never append duplicates");

  // 4. Discovery completed WITHOUT sufficient evidence must NOT say "اكتمل البحث والفهرسة" or repeat verbatim answer
  api.resetRagApprovalTracking();
  fetchCalls = [];
  api.renderedBotMessages.length = 0;
  const initialInsufficient = "عذرًا، لم أجد دليلًا كافيًا.";
  api.setHistory([{ role: "assistant", content: initialInsufficient }]);

  const host2 = createElement("div");
  host2.className = "rag-msg rag-msg-bot";
  const bubble2 = createElement("div");
  bubble2.className = "rag-bubble";
  host2.appendChild(bubble2);
  const cardInsuff = api.renderDiscoveryApproval({ token: "tok-insuff-2", status: "pending" }, host2);
  const approveBtn2 = cardInsuff.querySelector(".rag-discovery-approve");
  const statusEl2 = cardInsuff.querySelector(".rag-discovery-approval-status");

  statusQueue = [
    {
      approval: {
        status: "completed",
        response: {
          answer: initialInsufficient, // identical verbatim repeat should be suppressed
          sources: [],
          evidence_found: false,
          insufficient_evidence: true,
        },
      },
    },
  ];
  await approveBtn2.trigger("click");
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.ok(
    statusEl2.textContent.includes("دون العثور على أدلة كافية"),
    `Status must honestly report insufficient evidence, got: ${statusEl2.textContent}`
  );
  assert.strictEqual(api.renderedBotMessages.length, 0, "Verbatim duplicate insufficient-evidence message must not be re-appended");
  assert.ok(String(bubble2.innerHTML).includes(initialInsufficient), "The original answer bubble must be updated in place");
  assert.strictEqual(
    host2.querySelector(".rag-discovery-approval"),
    null,
    "Completed-without-evidence must also remove the stale approval card"
  );

  // 5. Decline cancels cleanly and never polls
  api.resetRagApprovalTracking();
  fetchCalls = [];
  const host3 = createElement("div");
  const cardDecline = api.renderDiscoveryApproval({ token: "tok-decline-3", status: "pending" }, host3);
  const declineBtn3 = cardDecline.querySelector(".rag-discovery-decline");
  const statusEl3 = cardDecline.querySelector(".rag-discovery-approval-status");
  await declineBtn3.trigger("click");
  assert.strictEqual(fetchCalls.filter((c) => c.url === "/api/rag/discovery/decline").length, 1);
  assert.strictEqual(fetchCalls.filter((c) => c.url.startsWith("/api/rag/discovery/status")).length, 0);
  assert.ok(statusEl3.textContent.includes("تم إلغاء البحث"));

  // 6. A completion belonging to an older conversation must never mutate the
  // current conversation's answer bubble.
  api.resetRagApprovalTracking();
  fetchCalls = [];
  api.renderedBotMessages.length = 0;
  api.setConversationId("conv-current");
  const staleHost = createElement("div");
  staleHost.className = "rag-msg rag-msg-bot";
  const staleBubble = createElement("div");
  staleBubble.className = "rag-bubble";
  staleBubble.innerHTML = "الإجابة الحالية للمحادثة الجديدة";
  staleHost.appendChild(staleBubble);
  const staleCard = api.renderDiscoveryApproval(
    { token: "tok-stale-6", status: "pending", conversation_id: "conv-old" },
    staleHost
  );
  const staleStatusEl = staleCard.querySelector(".rag-discovery-approval-status");
  statusQueue = [
    {
      approval: {
        status: "completed",
        conversation_id: "conv-old",
        response: {
          answer: "إجابة محادثة قديمة يجب ألا تظهر",
          sources: [],
          evidence_found: false,
          insufficient_evidence: true,
        },
      },
    },
  ];
  await staleCard.querySelector(".rag-discovery-approve").trigger("click");
  await new Promise((r) => setImmediate(r));
  const staleContent = String(staleBubble.innerHTML);
  assert.ok(!staleContent.includes("إجابة محادثة قديمة"), "Stale completion must not replace the current answer");
  assert.ok(staleContent.includes("الإجابة الحالية"), "Current conversation answer must remain intact");
  assert.strictEqual(api.renderedBotMessages.length, 0, "Stale completion must not append a message");

  // 7. The same completion polled repeatedly updates one answer exactly once.
  api.resetRagApprovalTracking();
  fetchCalls = [];
  api.renderedBotMessages.length = 0;
  api.setConversationId("conv-test-1");
  const singleHost = createElement("div");
  singleHost.className = "rag-msg rag-msg-bot";
  const singleBubble = createElement("div");
  singleBubble.className = "rag-bubble";
  singleHost.appendChild(singleBubble);
  const singleCard = api.renderDiscoveryApproval(
    { token: "tok-single-7", status: "pending", conversation_id: "conv-test-1" },
    singleHost
  );
  const singleStatusEl = singleCard.querySelector(".rag-discovery-approval-status");
  statusQueue = [
    {
      approval: {
        status: "completed",
        conversation_id: "conv-test-1",
        response: {
          answer: "إجابة نهائية واحدة فقط [1].",
          sources: [{ source_type: "newspaper", title: "مصدر", canonical_url: "https://paper.example.invalid/1" }],
          evidence_found: true,
          insufficient_evidence: false,
        },
      },
    },
  ];
  await Promise.all([
    singleCard.querySelector(".rag-discovery-approve").trigger("click"),
    singleCard.querySelector(".rag-discovery-approve").trigger("click"),
  ]);
  await new Promise((r) => setImmediate(r));
  await api.pollDiscoveryApproval("tok-single-7", singleCard, singleStatusEl, singleCard.querySelector(".rag-discovery-approve"), singleCard.querySelector(".rag-discovery-decline"));
  assert.ok(String(singleBubble.innerHTML).includes("إجابة نهائية واحدة فقط"), "Completion must update the original bubble");
  assert.strictEqual(api.renderedBotMessages.length, 0, "Repeated polls must never append duplicate answer bubbles");

  // 8. When the approval card created its own host message, completion must
  // replace the "موافقة مطلوبة" header text with the final answer and remove
  // the card, leaving exactly one result message.
  api.resetRagApprovalTracking();
  fetchCalls = [];
  api.renderedBotMessages.length = 0;
  api.setConversationId("conv-test-1");
  const standaloneCard = api.renderDiscoveryApproval(
    { token: "tok-standalone-8", status: "pending", conversation_id: "conv-test-1" }
  );
  assert.ok(standaloneCard, "Standalone approval card should render");
  assert.strictEqual(api.renderedBotMessages.length, 1, "Standalone approval gets one host message");
  const standaloneHost = standaloneCard.__ragHostMessage;
  assert.ok(String(standaloneHost.text).includes("موافقة مطلوبة"), "Host starts as an approval request");
  statusQueue = [
    {
      approval: {
        status: "completed",
        conversation_id: "conv-test-1",
        response: {
          answer: "إجابة ما بعد الموافقة [1].",
          sources: [{ source_type: "newspaper", title: "مصدر", canonical_url: "https://paper.example.invalid/1" }],
          evidence_found: true,
          insufficient_evidence: false,
        },
      },
    },
  ];
  await standaloneCard.querySelector(".rag-discovery-approve").trigger("click");
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.ok(
    String(standaloneHost.innerHTML).includes("إجابة ما بعد الموافقة"),
    "Completion must replace the approval header with the final answer"
  );
  assert.ok(
    !String(standaloneHost.innerHTML).includes("موافقة مطلوبة"),
    "The completed message must not retain the approval-required header"
  );
  assert.strictEqual(
    standaloneHost.querySelector(".rag-discovery-approval"),
    null,
    "Standalone completed message must not retain the approval card"
  );
  assert.strictEqual(api.renderedBotMessages.length, 1, "Completion must not append a second result message");

  console.log("Frontend duplicate-prevention & approval-polling regression tests passed.");
}

runTests().catch((err) => {
  console.error(err);
  process.exit(1);
});
