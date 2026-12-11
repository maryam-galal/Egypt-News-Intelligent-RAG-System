const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const source = fs.readFileSync("web/app.js", "utf8");
const start = source.indexOf("function youtubeVideoIsPending");
const end = source.indexOf("function appendYoutubeDiscoveryResults", start);
assert.ok(start >= 0 && end > start, "YouTube processing helpers and suggestion renderer must exist");
const appSlice = source.slice(start, end);

const appended = [];
const message = {
  child: null,
  appendChild(node) {
    this.child = node;
  },
};

function makeElement(tag) {
  return {
    tag,
    className: "",
    href: "",
    target: "",
    rel: "",
    style: {},
    children: [],
    textContent: "",
    append(...nodes) {
      this.children.push(...nodes);
    },
    appendChild(node) {
      this.children.push(node);
    },
  };
}

const context = {
  document: { createElement: makeElement },
  appendRagMessage(role, html) {
    appended.push({ role, html });
    return message;
  },
  ytLabel(value, labels) {
    const key = String(value || "").trim();
    if (labels && labels[key]) return labels[key];
    if (!/[A-Za-z0-9]/.test(key)) return key;
    if (/[\u0600-\u06FF]/.test(key)) return key;
    return "غير مصنف";
  },
  Array,
  Boolean,
  Number,
  String,
};
vm.createContext(context);
vm.runInContext(appSlice, context);

const METADATA_ONLY_VIDEO = {
  title: "سفارة فلسطين بالقاهرة ووقف إطلاق النار في غزة",
  url: "https://www.youtube.com/watch?v=AZ35RgiBq7Y",
  channel_title: "eXtra news",
  published_at: "2026-11-29T10:08:26Z",
  metadata_only: true,
};

context.renderSuggestedYoutubeVideos([METADATA_ONLY_VIDEO]);
assert.equal(appended.length, 0, "metadata-only YouTube candidates must not surface in the chatbot response");

const INDEXED_VIDEO = {
  title: "فيديو مفهرس",
  url: "https://www.youtube.com/watch?v=indexed-video",
  channel_title: "eXtra news",
  published_at: "2026-11-29T10:08:26Z",
  rag_available: true,
};

context.renderSuggestedYoutubeVideos([INDEXED_VIDEO]);
assert.equal(appended.length, 1);
assert.equal(appended[0].role, "bot");
assert.ok(appended[0].html.includes("لم تُستخدم كدليل"));
assert.ok(message.child);
assert.ok(message.child.className.includes("rag-suggestions"));
assert.equal(message.child.children.length, 1);

const link = message.child.children[0];
assert.equal(link.href, "https://www.youtube.com/watch?v=indexed-video");
assert.equal(link.target, "_blank");
assert.equal(link.rel, "noopener noreferrer");
assert.equal(link.children[0].textContent, "فيديو مفهرس");
assert.equal(link.children.length, 3);
assert.ok(link.children[2].textContent.includes("حُلل النص"));

console.log("YouTube suggestion rendering tests passed");
