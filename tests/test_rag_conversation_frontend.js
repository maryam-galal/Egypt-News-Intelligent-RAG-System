const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const source = fs.readFileSync("web/app.js", "utf8");
const appStateEnd = source.indexOf("// Map coordinate projection:");
const newConversationStart = source.indexOf("async function startNewRagConversation() {");
const appendMessageStart = source.indexOf("function appendRagMessage(", newConversationStart);
assert.ok(appStateEnd > 0 && newConversationStart > 0 && appendMessageStart > newConversationStart);

function harness({ storedId = null, states = {}, createState } = {}) {
  const elements = new Map();
  for (const id of ["rag-question-counter", "rag-new-conversation-btn", "rag-messages"]) {
    elements.set(id, { textContent: "", dataset: {}, disabled: false, innerHTML: "old transcript" });
  }
  const stored = new Map();
  if (storedId) stored.set("egyptNewsRagConversationId", storedId);
  const calls = [];
  const context = {
    console,
    document: { getElementById: (id) => elements.get(id) || null },
    localStorage: {
      getItem: (key) => stored.get(key) || null,
      setItem: (key, value) => stored.set(key, value),
    },
    crypto: { randomUUID: () => "request-id" },
    appendRagMessage: (...args) => calls.push(args),
    fetch: async (url, options = {}) => {
      calls.push([url, options]);
      if (url.startsWith("/api/rag/conversations/") && states[url.split("/").pop()]) {
        return { ok: true, json: async () => states[url.split("/").pop()] };
      }
      if (url === "/api/rag/conversations") {
        return { ok: true, json: async () => createState };
      }
      return { ok: false, json: async () => ({}) };
    },
  };
  vm.createContext(context);
  vm.runInContext(source.slice(0, appStateEnd), context);
  vm.runInContext(source.slice(newConversationStart, appendMessageStart), context);
  return { context, elements, stored, calls };
}

(async () => {
  const existing = harness({
    storedId: "existing-id",
    states: { "existing-id": { conversation_id: "existing-id", question_count: 3, remaining_questions: 1, question_limit: 4 } },
  });
  await existing.context.ensureRagConversation();
  assert.equal(existing.elements.get("rag-question-counter").textContent, "متبقي لك سؤال واحد من أصل 4");
  assert.equal(existing.stored.get("egyptNewsRagConversationId"), "existing-id");
  existing.context.renderRagQuestionCounter({ conversation_id: "existing-id", question_count: 1, remaining_questions: 3, question_limit: 4 });
  assert.equal(existing.elements.get("rag-question-counter").textContent, "متبقي لك 3 أسئلة من أصل 4");
  existing.context.renderRagQuestionCounter({ conversation_id: "existing-id", question_count: 4, remaining_questions: 0, question_limit: 4 });
  assert.match(existing.elements.get("rag-question-counter").textContent, /استخدمت الأسئلة الأربعة/);

  const fresh = harness({
    storedId: "old-id",
    createState: { conversation_id: "new-id", question_count: 0, remaining_questions: 4, question_limit: 4 },
  });
  await fresh.context.startNewRagConversation();
  assert.equal(fresh.stored.get("egyptNewsRagConversationId"), "new-id");
  assert.equal(fresh.elements.get("rag-question-counter").textContent, "متبقي لك 4 أسئلة من أصل 4");
  assert.match(fresh.elements.get("rag-messages").innerHTML, /محادثة جديدة/);
  assert.ok(fresh.calls.some(([url, options]) => url === "/api/rag/conversations" && options.method === "POST"));

  const clearHandlerStart = source.indexOf('const ragClear = document.getElementById("rag-clear-btn");');
  const clearHandlerEnd = source.indexOf('document.querySelectorAll(".rag-chip")', clearHandlerStart);
  const clearHandler = source.slice(clearHandlerStart, clearHandlerEnd);
  assert.doesNotMatch(clearHandler, /createRagConversation|localStorage|ragConversationId\s*=/);
  console.log("Frontend conversation state tests passed.");
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
