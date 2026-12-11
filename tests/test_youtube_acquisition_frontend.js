const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const source = fs.readFileSync("web/app.js", "utf8");

const start = source.indexOf("const YT_COHERE_BLOCK_LABELS");
const end = source.indexOf("function ytRenderFunnel(", start);
assert.ok(start >= 0 && end > start, "YouTube inspection helpers must exist");

const boxes = {};
const document = {
  getElementById(id) {
    if (!boxes[id]) boxes[id] = { innerHTML: "", style: {} };
    return boxes[id];
  },
  querySelectorAll() {
    return [];
  },
};
const context = { document, encodeURIComponent, Number, String, Array, Math, console };
vm.createContext(context);
vm.runInContext(source.slice(start, end), context);

assert.equal(context.ytFormatMs(36900), "00:36");
assert.equal(context.ytFormatMs(3723000), "01:02:03");
assert.equal(
  context.ytReasonText("public_transcript_indexed"),
  "فُهرس النص العام وأُتيح للاسترجاع.",
);
assert.match(
  context.ytReasonText("acquired transcript is degenerate: 'ukd' repeated 32 times"),
  /تكرار «ukd» 32 مرة/,
);
assert.equal(
  context.ytReasonText("unmapped technical failure"),
  "تعذر إكمال المعالجة لسبب فني غير مصنف.",
);

context.ytRenderInspection("7lCnSmQBrD4", {
  title: "الهلال الأحمر <script>alert(1)</script>",
  provenance: "youtube_auto_caption",
  transcript_language: "ar",
  acquisition_method: "youtube_caption",
  provider: "youtube_transcript_api",
  model: "",
  rag_available: true,
  segment_count: 17,
  active_chunk_count: 17,
  embedded_chunk_count: 17,
  timestamps_available: true,
  segments: [
    { sequence: 0, start_ms: 36900, end_ms: 43500, segment_text: "تواصل فرق الهلال الأحمر" },
  ],
  acquisition: {
    status: "indexed",
    status_label_ar: "مفهرس وجاهز للاسترجاع",
    status_reason: "public_transcript_indexed",
    attempts: [{ method: "youtube_caption", outcome: "succeeded", reason: "transcript_acquired" }],
  },
});

const inspection = boxes["yt-inspect-7lCnSmQBrD4"].innerHTML;
assert.match(inspection, /data-provenance="youtube_auto_caption"/);
assert.match(inspection, /ترجمة يوتيوب التلقائية/);
assert.match(inspection, /youtube_transcript_api/);
assert.match(inspection, /متاح للاسترجاع/);
assert.match(inspection, /https:\/\/www\.youtube\.com\/watch\?v=7lCnSmQBrD4&t=36s/);
assert.match(inspection, /00:36/);
assert.match(inspection, /محاولات الاستحواذ/);
assert.match(inspection, /نجحت/);
assert.match(inspection, /اكتمل استخراج النص/);
assert.match(inspection, /فُهرس النص العام وأُتيح للاسترجاع/);
assert.match(inspection, /تواصل فرق الهلال الأحمر/);
assert.doesNotMatch(inspection, /<script>alert/);
assert.match(inspection, /&lt;script&gt;alert/);

console.log("Frontend YouTube inspection, provenance, status, and timestamp tests passed.");
