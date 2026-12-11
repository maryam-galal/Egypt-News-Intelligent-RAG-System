const assert = require("node:assert/strict");
const fs = require("node:fs");

const source = fs.readFileSync("web/app.js", "utf8");
assert.match(source, /let ragChatHistory = \[\];/);
assert.match(source, /ragConversationReady = Promise\.resolve\(state\);\s+ragChatHistory = \[\];/,
  "starting a new conversation clears prior turn context");
assert.match(source, /const history = ragChatHistory\.slice\(-8\);/);
assert.equal((source.match(/^\s+history,$/gm) || []).length, 2,
  "standard and streaming request payloads both include conversation history");
assert.equal((source.match(/ragChatHistory = \[\.\.\.history, \{ role: "user", content: q \}, \{ role: "assistant"/g) || []).length, 2,
  "successful standard and streaming answers are retained for the next follow-up");

console.log("Frontend follow-up history and reset tests passed.");
