const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const source = fs.readFileSync("web/app.js", "utf8");
const helperStart = source.indexOf("function escapeRagCitationHtml(");
const helperEnd = source.indexOf("function appendRagMessage(", helperStart);
assert.ok(helperStart >= 0 && helperEnd > helperStart);

let selectedSource = "";
const context = {
  URL,
  document: { getElementById: (id) => id === "rag-source-filter" ? { value: selectedSource } : null },
};
vm.createContext(context);
vm.runInContext(source.slice(helperStart, helperEnd), context);
const sourceFilterStart = source.indexOf("function getSelectedRagSourceTypes(");
const sourceFilterEnd = source.indexOf("\n}", sourceFilterStart) + 2;
vm.runInContext(source.slice(sourceFilterStart, sourceFilterEnd), context);

const youtube = {
  ref_index: 1,
  source_type: "youtube",
  transcript_provenance: "public_youtube_transcript_ui",
  title: "Waaraq report & response",
  source_name: "eXtra news",
  published_at: "2026-11-29T13:22:14Z",
  canonical_url: "https://www.youtube.com/watch?v=7lCnSmQBrD4",
  timestamp_url: "https://www.youtube.com/watch?v=7lCnSmQBrD4&t=9",
  evidence_start_ms: 9000,
  evidence_end_ms: null,
  supporting_quote: "Arabic transcript evidence",
};
const newspaper = {
  ref_index: 2,
  source_type: "newspaper",
  title: "Newspaper article title",
  source_name: "Example newspaper",
  published_at: "2026-11-29T09:00:00Z",
  canonical_url: "https://news.example/article/1",
  supporting_quote: "Newspaper evidence",
};

const videoHtml = context.renderRagSourcesHtml([youtube]);
assert.match(videoHtml, /نص يوتيوب العام/);
assert.match(videoHtml, /public_youtube_transcript_ui/);
assert.match(videoHtml, /Waaraq report &amp; response/);
assert.match(videoHtml, /eXtra news/);
assert.match(videoHtml, /تاريخ النشر:/);
assert.ok(videoHtml.includes(context.formatRagCitationDate(youtube.published_at)));
assert.match(videoHtml, /توقيت المقطع: 0:09/);
assert.match(videoHtml, /href="https:\/\/www\.youtube\.com\/watch\?v=7lCnSmQBrD4&amp;t=9"/);
assert.doesNotMatch(videoHtml, /creator.authorized|publisher.authorized|end timestamp/i);

const newspaperHtml = context.renderRagSourcesHtml([newspaper]);
assert.match(newspaperHtml, /rag-newspaper-citation/);
assert.match(newspaperHtml, /href="https:\/\/news\.example\/article\/1"/);
assert.match(newspaperHtml, /Example newspaper/);
assert.match(newspaperHtml, /Newspaper article title/);
assert.match(newspaperHtml, /Newspaper evidence/);
assert.doesNotMatch(newspaperHtml, /YouTube public transcript|public_youtube_transcript_ui/);
const unsafeNewspaper = context.renderRagSourcesHtml([{ ...newspaper, canonical_url: "javascript:alert(1)" }]);
assert.match(unsafeNewspaper, /href="#"/);

const mixedHtml = context.renderRagSourcesHtml([newspaper, youtube]);
assert.match(mixedHtml, /Example newspaper/);
assert.match(mixedHtml, /نص يوتيوب العام/);

selectedSource = "";
assert.equal(context.getSelectedRagSourceTypes(), null, "empty/default selection preserves shared both-source retrieval");
selectedSource = "newspaper";
assert.deepEqual(Array.from(context.getSelectedRagSourceTypes()), ["newspaper"]);
selectedSource = "youtube";
assert.deepEqual(Array.from(context.getSelectedRagSourceTypes()), ["youtube"]);

const standardPathStart = source.indexOf("function appendRagMessage(");
const standardPathEnd = source.indexOf("function appendYoutubeDiscoveryResults", standardPathStart);
const standardPath = source.slice(standardPathStart, standardPathEnd);
const streamPathStart = source.indexOf("sourcesContainer.innerHTML = renderRagSourcesHtml(finalResult.sources)");
assert.ok(standardPath.includes("renderRagSourcesHtml(sources)"));
assert.ok(streamPathStart >= 0, "streaming and standard responses use the same citation renderer");
assert.equal((source.match(/source_types: sourceTypes/g) || []).length, 2,
  "both streaming and standard requests send the selected source filter");

console.log("Frontend YouTube, newspaper, mixed citation, source filter, and timestamp tests passed.");
