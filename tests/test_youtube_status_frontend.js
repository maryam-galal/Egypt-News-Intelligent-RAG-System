const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const source = fs.readFileSync("web/app.js", "utf8");
const prefixStart = source.indexOf("const YT_METHOD_LABELS");
const prefixEnd = source.indexOf('document.addEventListener("DOMContentLoaded"', prefixStart);
const statusStart = source.indexOf("function youtubeVideoIsPending");
const statusEnd = source.indexOf("function renderSuggestedYoutubeVideos", statusStart);
assert.ok(prefixStart >= 0 && prefixEnd > prefixStart, "YouTube label helpers must exist");
assert.ok(statusStart >= 0 && statusEnd > statusStart, "YouTube processing-status renderer must exist");
const appSlice = `${source.slice(prefixStart, prefixEnd)}\n${source.slice(statusStart, statusEnd)}`;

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

const READY_VIDEO = {
  video_id: "indexed-video",
  title: "فيديو مفهرس",
  url: "https://www.youtube.com/watch?v=indexed-video",
  channel_title: "eXtra news",
  published_at: "2026-11-29T10:00:00Z",
  language: "ar",
  provenance: "youtube_auto_caption",
  rag_available: true,
  reused: true,
  segment_count: 17,
  chunks_indexed: 17,
  timestamps_available: true,
};

const PENDING_VIDEO = {
  video_id: "pending-video",
  title: "فيديو قيد المعالجة",
  url: "https://www.youtube.com/watch?v=pending-video",
  channel_title: "قناة تجريبية",
  published_at: "2026-11-29T10:00:00Z",
  language: "ar",
  provenance: "youtube_auto_caption",
  rag_available: false,
  status: "transcription_required",
  status_reason: "cohere_transcription_disabled",
};

const FAILED_VIDEO = {
  video_id: "failed-video",
  title: "فيديو تعذر تحليله",
  url: "https://www.youtube.com/watch?v=failed-video",
  channel_title: "قناة تجريبية",
  published_at: "2026-11-29T10:00:00Z",
  language: "ar",
  provenance: "youtube_auto_caption",
  rag_available: false,
  status: "rejected",
  status_reason: "acquired transcript contains no usable speech",
  error: "acquired transcript contains no usable speech",
};

const METADATA_ONLY_VIDEO = {
  video_id: "metadata-only-video",
  title: "فيديو بيانات وصفية",
  url: "https://www.youtube.com/watch?v=metadata-only-video",
  channel_title: "قناة تجريبية",
  published_at: "2026-11-29T10:00:00Z",
  language: "ar",
  metadata_only: true,
  rag_available: false,
};

context.renderYoutubeProcessingVideos([READY_VIDEO, PENDING_VIDEO, FAILED_VIDEO]);

assert.equal(appended.length, 1);
assert.ok(appended[0].html.includes("حالة معالجة فيديوهات يوتيوب"));
assert.ok(appended[0].html.includes("ليست استشهادات"));
assert.ok(message.child);
assert.ok(message.child.className.includes("rag-youtube-status"));
// Videos without a transcript that was actually indexed/retrieved must not be
// surfaced as chatbot answer content; only the evidence-backed video is rendered.
assert.equal(message.child.children.length, 1);

const [ready] = message.child.children;
assert.ok(ready.className.includes("rag-youtube-status-ok"));
assert.ok(!ready.className.includes("rag-youtube-status-error"));
assert.equal(ready.href, "https://www.youtube.com/watch?v=indexed-video");
assert.ok(ready.children[3].textContent.includes("أُعيد استخدام نص مفهرس سابقًا"));
assert.equal(ready.children[3].className, "rag-youtube-status-ok-text");

appended.length = 0;
message.child = null;
context.renderYoutubeProcessingVideos([METADATA_ONLY_VIDEO]);
assert.equal(appended.length, 0);

console.log("Frontend YouTube acquisition-success and acquisition-failure status tests passed.");
