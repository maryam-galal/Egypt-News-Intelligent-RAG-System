/* Egypt News Intelligence — Interactive 3D Holographic Map of Egypt + GSAP Animations */

const RAG_CONVERSATION_STORAGE_KEY = "egyptNewsRagConversationId";
let ragConversationId = null;
let ragConversationState = null;
let ragConversationReady = null;
let ragChatHistory = [];

try {
  ragConversationId = localStorage.getItem(RAG_CONVERSATION_STORAGE_KEY);
} catch (_storageError) {
  // The API remains the source of truth if browser storage is unavailable.
}

function escapeUiHtml(value) {
  return String(value == null ? "" : value).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[ch]);
}

function safeHrefUrl(value) {
  const raw = String(value || "").trim();
  if (/^https?:\/\//i.test(raw)) return escapeUiHtml(raw);
  return "#";
}

function sanitizeBotHtml(rawHtml) {
  const input = String(rawHtml == null ? "" : rawHtml);
  // Strip <script>, <iframe>, <object>, <embed>, <style> blocks completely.
  let cleaned = input.replace(/<\s*(script|iframe|object|embed|style|svg|math)[^>]*>[\s\S]*?<\s*\/\s*\1\s*>/gi, "");
  cleaned = cleaned.replace(/<\s*(script|iframe|object|embed|style|svg|math)[^>]*\/?>/gi, "");
  // Allow only a strict set of benign formatting tags; escape everything else.
  return cleaned.replace(/<(\/?)([a-zA-Z0-9]+)([^>]*)>/g, (match, slash, tagName, attrs) => {
    const tag = tagName.toLowerCase();
    const allowed = new Set(["p", "br", "strong", "b", "em", "small", "ul", "ol", "li", "h3", "h4", "div", "span"]);
    if (!allowed.has(tag)) {
      return escapeUiHtml(match);
    }
    if (slash) return `</${tag}>`;
    if (tag === "br") return "<br/>";
    // Preserve only safe class attributes on span/div (no event handlers or style/href JS).
    const classMatch = attrs.match(/\bclass\s*=\s*(?:"([a-zA-Z0-9 _-]+)"|'([a-zA-Z0-9 _-]+)')/i);
    if (classMatch && (tag === "span" || tag === "div")) {
      const safeClass = escapeUiHtml(classMatch[1] || classMatch[2] || "");
      return `<${tag} class="${safeClass}">`;
    }
    return `<${tag}>`;
  });
}

function renderRagQuestionCounter(state) {
  ragConversationState = state;
  ragConversationId = state.conversation_id;
  try {
    localStorage.setItem(RAG_CONVERSATION_STORAGE_KEY, ragConversationId);
  } catch (_storageError) {
    // The current page still uses the stable ID returned by the API.
  }
  const counter = document.getElementById("rag-question-counter");
  if (!counter) return;
  if (state.remaining_questions === 1) {
    counter.textContent = `متبقي لك سؤال واحد من أصل ${state.question_limit}`;
  } else if (state.remaining_questions === 2) {
    counter.textContent = `متبقي لك سؤالان من أصل ${state.question_limit}`;
  } else if (state.remaining_questions > 0) {
    counter.textContent = `متبقي لك ${state.remaining_questions} أسئلة من أصل ${state.question_limit}`;
  } else {
    counter.textContent = "استخدمت الأسئلة الأربعة. ابدأ محادثة جديدة للمتابعة.";
  }
  counter.dataset.remaining = String(state.remaining_questions);
  const exhausted = Number(state.remaining_questions) <= 0;
  const ragInput = document.getElementById("rag-input");
  const ragSendBtn = document.getElementById("rag-send-btn");
  if (ragInput) ragInput.disabled = exhausted;
  if (ragSendBtn) ragSendBtn.disabled = exhausted;
  if (typeof document.querySelectorAll === "function") {
    document.querySelectorAll(".rag-chip").forEach((chip) => {
      chip.disabled = exhausted;
    });
  }
}

async function createRagConversation() {
  const response = await fetch("/api/rag/conversations", { method: "POST" });
  const state = await response.json();
  if (!response.ok) throw new Error(state.detail?.message || "تعذر بدء محادثة جديدة.");
  renderRagQuestionCounter(state);
  return state;
}

async function ensureRagConversation() {
  if (ragConversationReady) return ragConversationReady;
  ragConversationReady = (async () => {
    if (ragConversationId) {
      const response = await fetch(`/api/rag/conversations/${encodeURIComponent(ragConversationId)}`);
      if (response.ok) {
        renderRagQuestionCounter(await response.json());
        return ragConversationState;
      }
    }
    return createRagConversation();
  })();
  try {
    return await ragConversationReady;
  } catch (error) {
    ragConversationReady = null;
    throw error;
  }
}

function createRagRequestId() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  const bytes = new Uint8Array(16);
  globalThis.crypto.getRandomValues(bytes);
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  return [...bytes].map((byte) => byte.toString(16).padStart(2, "0")).join("")
    .replace(/^(.{8})(.{4})(.{4})(.{4})(.{12})$/, "$1-$2-$3-$4-$5");
}

// Map coordinate projection: lon (24.8..36.8) -> X (-95..95), lat (22.0..31.7) -> Y (-85..85)
function lonLatToMapXY(lon, lat) {
  const x = (lon - 30.8) * 15.5;
  const y = (lat - 26.85) * 17.2;
  return { x, y };
}

// Well-spaced visual coordinates (lon, lat) inside Egypt's map outline so all 27 governorates
// sit in their true geographic zones while Delta neighbors remain crystal-clear & non-overlapping
const EGYPT_MAP_GOVS = {
  "القاهرة":       { lon: 31.35, lat: 30.02 },
  "الجيزة":        { lon: 30.65, lat: 29.85 },
  "القليوبية":     { lon: 31.38, lat: 30.42 },
  "المنوفية":      { lon: 30.78, lat: 30.52 },
  "الغربية":       { lon: 30.98, lat: 30.88 },
  "الدقهلية":      { lon: 31.62, lat: 31.05 },
  "كفر الشيخ":     { lon: 30.82, lat: 31.42 },
  "دمياط":         { lon: 31.88, lat: 31.48 },
  "البحيرة":       { lon: 30.18, lat: 30.78 },
  "الإسكندرية":    { lon: 29.68, lat: 31.18 },
  "مطروح":         { lon: 27.15, lat: 31.15 },
  "الشرقية":       { lon: 31.82, lat: 30.62 },
  "الإسماعيلية":   { lon: 32.38, lat: 30.55 },
  "بورسعيد":       { lon: 32.38, lat: 31.28 },
  "السويس":        { lon: 32.52, lat: 29.92 },
  "شمال سيناء":    { lon: 33.75, lat: 30.85 },
  "جنوب سيناء":    { lon: 33.95, lat: 28.65 },
  "الفيوم":        { lon: 30.42, lat: 29.30 },
  "بني سويف":      { lon: 31.05, lat: 28.95 },
  "المنيا":        { lon: 30.68, lat: 28.10 },
  "أسيوط":         { lon: 31.18, lat: 27.22 },
  "سوهاج":         { lon: 31.70, lat: 26.55 },
  "قنا":           { lon: 32.75, lat: 26.18 },
  "الأقصر":        { lon: 32.62, lat: 25.55 },
  "أسوان":         { lon: 32.90, lat: 24.05 },
  "البحر الأحمر":  { lon: 34.15, lat: 26.55 },
  "الوادي الجديد": { lon: 28.20, lat: 25.35 },
};

// Accurate geographic outline of Egypt (lon, lat)
const EGYPT_OUTLINE_COORDS = [
  [25.0, 31.55], [26.2, 31.45], [27.2, 31.35], [28.5, 31.05], [29.85, 31.20],
  [30.4, 31.45], [31.0, 31.58], [31.85, 31.52], [32.35, 31.26], [33.2, 31.15],
  [34.22, 31.28], [34.88, 29.52], [34.70, 28.70], [34.30, 27.75], [33.72, 28.35],
  [32.55, 29.92], [32.68, 29.20], [33.15, 28.15], [33.82, 27.20], [34.45, 26.10],
  [34.95, 25.00], [35.55, 23.95], [36.65, 22.00], [32.00, 22.00], [28.50, 22.00],
  [25.00, 22.00], [25.00, 25.50], [24.75, 29.20], [25.00, 31.55],
];

function getToneBadge(tone) {
  if (!tone || tone === "غير محدد") return "";
  let cls = "badge-tone";
  if (tone.includes("مثير")) cls = "badge-tone-sensational";
  else if (tone.includes("رأي") || tone.includes("تحليل")) cls = "badge-tone-opinion";
  return `<span class="badge ${cls}">${tone}</span>`;
}

const NEWS_CATEGORY_LABELS = {
  youtube: "يوتيوب",
};

const NEWS_EVENT_TYPE_LABELS = {
  economy: "اقتصاد",
  economic: "اقتصادي",
  politics: "سياسة",
  policy: "سياسات",
  society: "مجتمع",
  social: "اجتماعي",
  sports: "رياضة",
  sport: "رياضة",
  education: "تعليم",
  infrastructure: "بنية تحتية",
  security: "أمن",
  healthcare: "صحة",
  health: "صحة",
  crime: "جرائم",
  other: "أخرى",
  accident: "حوادث",
  event: "حدث عام",
  fire: "حريق",
  construction: "إنشاءات",
  employment: "توظيف",
  technology: "تكنولوجيا",
  environment: "بيئة",
  tourism: "سياحة",
  agriculture: "زراعة",
  energy: "طاقة",
  transport: "نقل",
  culture: "ثقافة",
  judiciary: "قضاء",
};

const NEWS_EVENT_STATUS_LABELS = {
  ongoing: "مستمر",
  completed: "مكتمل",
  reported: "مُبلّغ عنه",
  announced: "مُعلن",
  preparation: "قيد الإعداد",
  planned: "مخطط",
  cancelled: "ملغى",
  postponed: "مؤجل",
  proposed: "مقترح",
};

const NEWS_EVENT_ACTION_LABELS = {
  other: "إجراء آخر",
  arrest: "ضبط",
  regulation: "تنظيم",
  announcement: "إعلان",
  committee_formation: "تشكيل لجنة",
  inspection: "تفتيش",
  repair: "إصلاح",
  opening: "افتتاح",
  reported: "إبلاغ",
  announced: "إعلان",
  service_restoration: "استعادة خدمة",
  signing_protocol: "توقيع بروتوكول",
  construction: "بناء",
  launch: "إطلاق",
  investigation: "تحقيق",
  closure: "إغلاق",
  meeting: "اجتماع",
  decision: "قرار",
  approval: "موافقة",
  funding: "تمويل",
  appointment: "تعيين",
  dismissal: "إقالة",
  evacuation: "إخلاء",
  rescue: "إنقاذ",
  seizure: "ضبط",
  trial: "محاكمة",
  verdict: "حكم",
  agreement: "اتفاق",
  cooperation: "تعاون",
  training: "تدريب",
  awareness: "توعية",
  maintenance: "صيانة",
  upgrade: "تطوير",
  expansion: "توسعة",
  distribution: "توزيع",
  supply: "توريد",
  subsidy: "دعم",
  loan: "قرض",
  investment: "استثمار",
  export: "تصدير",
  import: "استيراد",
  production: "إنتاج",
  sale: "بيع",
  purchase: "شراء",
  merger: "اندماج",
  bankruptcy: "إفلاس",
  strike: "إضراب",
  protest: "احتجاج",
  election: "انتخابات",
  referendum: "استفتاء",
  legislation: "تشريع",
  amendment: "تعديل",
  ratification: "تصديق",
  implementation: "تنفيذ",
  review: "مراجعة",
  study: "دراسة",
  report: "تقرير",
  warning: "تحذير",
  alert: "إنذار",
};

const NEWS_SOURCE_STATUS_LABELS = {
  healthy: "سحب مستقر",
  stale: "سحب متأخر",
  failing: "سحب متعثر",
  broken: "سحب معطل",
  unknown: "حالة غير معروفة",
};

function newsLabel(value, labels) {
  const raw = String(value === null || value === undefined ? "" : value).trim();
  if (!raw) return "";
  if (labels && labels[raw]) return labels[raw];
  if (/[\u0600-\u06FF]/.test(raw)) return raw.replace(/_/g, " ");
  return "غير مصنف";
}

// Point-in-polygon check so holographic grid dots fill ONLY Egypt's real territory
function isInsideEgypt(lon, lat) {
  let inside = false;
  for (let i = 0, j = EGYPT_OUTLINE_COORDS.length - 1; i < EGYPT_OUTLINE_COORDS.length; j = i++) {
    const xi = EGYPT_OUTLINE_COORDS[i][0], yi = EGYPT_OUTLINE_COORDS[i][1];
    const xj = EGYPT_OUTLINE_COORDS[j][0], yj = EGYPT_OUTLINE_COORDS[j][1];
    const intersect = yi > lat !== yj > lat && lon < ((xj - xi) * (lat - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

let scene, camera, renderer, mapGroup;
let govMarkers = [];
let labelElements = [];
let pulseRings = [];
let signalArcs = [];
let nileParticles = [];
let nileMainCurve = null;
let raycaster, mouse;
let isDragging = false;
let dragDistance = 0;
let prevPointer = { x: 0, y: 0 };
let targetTilt = { x: -0.28, y: 0.0 };
let heroVisible = true;
let reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
let canvasW = 800;
let canvasH = 560;
let currentGovData = null;
let currentTab = "articles";
let youtubeRegistryLoaded = false;
let governoratesList = [];

const THEME_STORAGE_KEY = "egyptNewsTheme";
const mapThemeMaterials = [];

function currentThemeName() {
  return document.documentElement.dataset.theme === "light" ? "light" : "dark";
}

function mapPalette() {
  if (currentThemeName() === "light") {
    return {
      ring: 0x5eead4,
      outlineTop: 0x0f766e,
      outlineBottom: 0x14b8a6,
      dots: 0x0d9488,
      nile: 0x0284c7,
      nileDot: 0x075985,
      active: 0x0f766e,
      issue: 0xbe123c,
      idle: 0x0284c7,
      arcActive: 0x0d9488,
      arcIssue: 0xbe123c,
      pinWhite: 0xffffff,
    };
  }
  return {
    ring: 0x115e59,
    outlineTop: 0x5eead4,
    outlineBottom: 0x0f766e,
    dots: 0x2dd4bf,
    nile: 0x38bdf8,
    nileDot: 0xbae6fd,
    active: 0x5eead4,
    issue: 0xfb7185,
    idle: 0x38bdf8,
    arcActive: 0x2dd4bf,
    arcIssue: 0xfb7185,
    pinWhite: 0xffffff,
  };
}

function trackMapMaterial(material, key) {
  if (material && material.color) mapThemeMaterials.push({ material, key });
  return material;
}

function refreshMapTheme() {
  if (typeof mapGroup === "undefined" || !mapGroup) return;
  const palette = mapPalette();
  mapThemeMaterials.forEach(({ material, key }) => {
    if (material && material.color && palette[key] != null) material.color.setHex(palette[key]);
  });
}

function applyTheme(theme, persist = true) {
  const normalized = theme === "light" ? "light" : "dark";
  const isLight = normalized === "light";
  document.documentElement.dataset.theme = normalized;
  const button = document.getElementById("btn-toggle-theme");
  if (button) {
    button.setAttribute("aria-pressed", isLight ? "true" : "false");
    button.setAttribute("aria-label", isLight ? "التبديل إلى الوضع الداكن" : "التبديل إلى الوضع الفاتح");
    button.title = isLight ? "التبديل إلى الوضع الداكن" : "التبديل إلى الوضع الفاتح";
    const icon = button.querySelector(".theme-icon");
    if (icon) icon.textContent = isLight ? "☾" : "☀";
  }
  if (persist) {
    try { localStorage.setItem(THEME_STORAGE_KEY, normalized); } catch (_error) { /* storage may be blocked */ }
  }
  refreshMapTheme();
}

function initThemeControls() {
  applyTheme(currentThemeName(), false);
  const button = document.getElementById("btn-toggle-theme");
  if (button) {
    button.addEventListener("click", () => {
      applyTheme(currentThemeName() === "dark" ? "light" : "dark");
    });
  }
  if (window.matchMedia) {
    const media = window.matchMedia("(prefers-color-scheme: light)");
    const onChange = (event) => {
      try {
        if (!localStorage.getItem(THEME_STORAGE_KEY)) applyTheme(event.matches ? "light" : "dark", false);
      } catch (_error) {
        applyTheme(event.matches ? "light" : "dark", false);
      }
    };
    if (media.addEventListener) media.addEventListener("change", onChange);
  }
}


const _worldPos = typeof THREE !== "undefined" ? new THREE.Vector3() : null;
const _projected = typeof THREE !== "undefined" ? new THREE.Vector3() : null;

function initEgyptMap() {
  if (typeof THREE === "undefined") {
    const wrap = document.getElementById("globe-canvas-wrap");
    if (wrap) {
      wrap.innerHTML = `<div class="loading-msg">تعذر تحميل مكتبة العرض ثلاثي الأبعاد. يمكنك تصفح المحافظات من القائمة والبحث الذكي.</div>`;
    }
    return;
  }
  const canvas = document.getElementById("globe-canvas");
  const wrap = document.getElementById("globe-canvas-wrap");
  if (!canvas || !wrap) return;
  canvasW = wrap.clientWidth;
  canvasH = wrap.clientHeight;
  const palette = mapPalette();

  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(38, canvasW / canvasH, 1, 1200);
  camera.position.set(0, -18, 255);
  camera.lookAt(0, 0, 0);

  try {
    renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
  } catch (_webglErr) {
    wrap.innerHTML = `<div class="loading-msg">خريطة مصر التفاعلية ثلاثية الأبعاد غير مدعومة في هذا المتصفح (WebGL). يمكنك اختيار المحافظة من القائمة.</div>`;
    return;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  renderer.setSize(canvasW, canvasH);

  raycaster = new THREE.Raycaster();
  mouse = new THREE.Vector2();

  mapGroup = new THREE.Group();
  // Slight 3D holographic perspective tilt
  mapGroup.rotation.x = targetTilt.x;
  mapGroup.rotation.y = targetTilt.y;
  scene.add(mapGroup);

  // 1. Subtle Holographic Radar Base Rings behind Egypt
  [65, 95, 125].forEach((r, idx) => {
    const ringGeo = new THREE.RingGeometry(r - 0.35, r, 64);
    const ringMat = new THREE.MeshBasicMaterial({
      color: palette.ring,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.16 - idx * 0.03,
    });
    trackMapMaterial(ringMat, "ring");
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.position.z = -3;
    mapGroup.add(ring);
  });

  // 2. Glowing 3D Egypt Border Outline (Double Layer for 3D Depth)
  const borderPtsTop = [];
  const borderPtsBottom = [];
  EGYPT_OUTLINE_COORDS.forEach(([lon, lat]) => {
    const { x, y } = lonLatToMapXY(lon, lat);
    borderPtsTop.push(new THREE.Vector3(x, y, 1.5));
    borderPtsBottom.push(new THREE.Vector3(x, y, -2.0));
  });

  const topOutlineGeo = new THREE.BufferGeometry().setFromPoints(borderPtsTop);
  const topOutlineMat = trackMapMaterial(
    new THREE.LineBasicMaterial({ color: palette.outlineTop, transparent: true, opacity: 0.92 }),
    "outlineTop"
  );
  mapGroup.add(new THREE.Line(topOutlineGeo, topOutlineMat));

  const botOutlineGeo = new THREE.BufferGeometry().setFromPoints(borderPtsBottom);
  const botOutlineMat = trackMapMaterial(
    new THREE.LineBasicMaterial({ color: palette.outlineBottom, transparent: true, opacity: 0.45 }),
    "outlineBottom"
  );
  mapGroup.add(new THREE.Line(botOutlineGeo, botOutlineMat));

  // 3. Holographic Dotted Interior Matrix strictly inside Egypt's borders
  const interiorDots = [];
  for (let lon = 24.9; lon <= 36.6; lon += 0.23) {
    for (let lat = 22.1; lat <= 31.6; lat += 0.21) {
      if (isInsideEgypt(lon, lat)) {
        const { x, y } = lonLatToMapXY(lon, lat);
        interiorDots.push(x, y, 0);
      }
    }
  }
  const dotsGeo = new THREE.BufferGeometry();
  dotsGeo.setAttribute("position", new THREE.Float32BufferAttribute(interiorDots, 3));
  const dotsMat = trackMapMaterial(
    new THREE.PointsMaterial({ color: palette.dots, size: 1.95, transparent: true, opacity: 0.62 }),
    "dots"
  );
  mapGroup.add(new THREE.Points(dotsGeo, dotsMat));

  // 4. Glowing Nile River + Delta Branches (Rosetta & Damietta) + Animated Flowing Particles
  const nileCoords = [
    [31.5, 22.2], [32.6, 23.1], [32.9, 24.08], [32.64, 25.68], [32.71, 26.15],
    [31.70, 26.55], [31.18, 27.18], [30.76, 28.08], [31.09, 29.06], [31.20, 29.85],
    [31.24, 30.05],
  ];
  const nileVecs = nileCoords.map(([lon, lat]) => {
    const { x, y } = lonLatToMapXY(lon, lat);
    return new THREE.Vector3(x, y, 1.8);
  });
  nileMainCurve = new THREE.CatmullRomCurve3(nileVecs);
  const nileGeo = new THREE.BufferGeometry().setFromPoints(nileMainCurve.getPoints(70));
  const nileMat = trackMapMaterial(
    new THREE.LineBasicMaterial({ color: palette.nile, transparent: true, opacity: 0.95 }),
    "nile"
  );
  mapGroup.add(new THREE.Line(nileGeo, nileMat));

  // Rosetta Branch (فرع رشيد) & Damietta Branch (فرع دمياط)
  const rosettaPts = [[31.24, 30.05], [30.85, 30.65], [30.45, 31.42]].map(([lon, lat]) => {
    const { x, y } = lonLatToMapXY(lon, lat);
    return new THREE.Vector3(x, y, 1.8);
  });
  const damiettaPts = [[31.24, 30.05], [31.38, 30.70], [31.82, 31.48]].map(([lon, lat]) => {
    const { x, y } = lonLatToMapXY(lon, lat);
    return new THREE.Vector3(x, y, 1.8);
  });
  [rosettaPts, damiettaPts].forEach((branch) => {
    const c = new THREE.CatmullRomCurve3(branch);
    const g = new THREE.BufferGeometry().setFromPoints(c.getPoints(24));
    const branchMat = trackMapMaterial(
      new THREE.LineBasicMaterial({ color: palette.nile, transparent: true, opacity: 0.85 }),
      "nile"
    );
    mapGroup.add(new THREE.Line(g, branchMat));
  });

  // Animated flowing light particles along the Nile River
  const nileDotGeo = new THREE.SphereGeometry(0.95, 8, 8);
  const nileDotMat = trackMapMaterial(new THREE.MeshBasicMaterial({ color: palette.nileDot }), "nileDot");
  for (let i = 0; i < 6; i++) {
    const pMesh = new THREE.Mesh(nileDotGeo, nileDotMat);
    mapGroup.add(pMesh);
    nileParticles.push({ mesh: pMesh, t: i / 6 });
  }

  // Pause rendering when scrolled off-screen
  const heroSection = document.getElementById("globe-command");
  const observer = new IntersectionObserver(
    (entries) => {
      heroVisible = entries[0].isIntersecting;
    },
    { threshold: 0.05 }
  );
  observer.observe(heroSection);

  // Interactive Tilt / Pan / Parallax
  wrap.addEventListener(
    "pointerdown",
    (e) => {
      isDragging = true;
      dragDistance = 0;
      prevPointer.x = e.clientX;
      prevPointer.y = e.clientY;
    },
    { passive: true }
  );
  window.addEventListener("pointerup", () => {
    isDragging = false;
  });
  wrap.addEventListener(
    "pointermove",
    (e) => {
      const rect = wrap.getBoundingClientRect();
      const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      if (isDragging) {
        const dx = e.clientX - prevPointer.x;
        const dy = e.clientY - prevPointer.y;
        dragDistance += Math.abs(dx) + Math.abs(dy);
        targetTilt.y = Math.max(-0.55, Math.min(0.55, targetTilt.y + dx * 0.0045));
        targetTilt.x = Math.max(-0.65, Math.min(0.25, targetTilt.x + dy * 0.0045));
        prevPointer.x = e.clientX;
        prevPointer.y = e.clientY;
      } else {
        // Subtle holographic mouse parallax
        targetTilt.y = nx * 0.14;
        targetTilt.x = -0.26 - ny * 0.1;
      }
    },
    { passive: true }
  );
  wrap.addEventListener("click", (e) => {
    if (dragDistance < 8) handleMapClick(e);
  });

  window.addEventListener("resize", () => {
    canvasW = wrap.clientWidth;
    canvasH = wrap.clientHeight;
    camera.aspect = canvasW / canvasH;
    camera.updateProjectionMatrix();
    renderer.setSize(canvasW, canvasH);
  });

  animate();
}

function addGovernorateMarkers(govs) {
  const labelsContainer = document.getElementById("globe-labels");
  labelsContainer.innerHTML = "";
  const palette = mapPalette();
  govMarkers = [];
  labelElements = [];
  pulseRings = [];
  signalArcs = [];

  const cairoCoord = EGYPT_MAP_GOVS["القاهرة"];
  const cairoXY = lonLatToMapXY(cairoCoord.lon, cairoCoord.lat);
  const cairoVec = new THREE.Vector3(cairoXY.x, cairoXY.y, 2.5);

  const sharedPinGeo = new THREE.SphereGeometry(1, 12, 12);
  const sharedDotGeo = new THREE.SphereGeometry(0.95, 8, 8);
  const sharedDotMat = trackMapMaterial(new THREE.MeshBasicMaterial({ color: palette.pinWhite }), "pinWhite");

  govs.forEach((g, idx) => {
    const mc = EGYPT_MAP_GOVS[g.name] || { lon: g.lon, lat: g.lat };
    const { x, y } = lonLatToMapXY(mc.lon, mc.lat);
    g.mapX = x;
    g.mapY = y;

    const pos = new THREE.Vector3(x, y, 2.5);
    const hasActivity = g.articles_count > 0 || g.events_count > 0 || g.issues_count > 0;
    const size = hasActivity ? Math.min(2.8, 1.35 + Math.log1p(g.articles_count) * 0.28) : 1.15;
    const colorKey = g.issues_count > 0 ? "issue" : hasActivity ? "active" : "idle";
    const color = palette[colorKey];

    const meshMaterial = trackMapMaterial(new THREE.MeshBasicMaterial({ color }), colorKey);
    const mesh = new THREE.Mesh(sharedPinGeo, meshMaterial);
    mesh.scale.setScalar(size);
    mesh.position.copy(pos);
    mesh.userData = g;
    mapGroup.add(mesh);
    govMarkers.push(mesh);

    // Expanding radar ring on the map plane
    if (hasActivity) {
      const ringGeo = new THREE.RingGeometry(size * 1.25, size * 1.7, 24);
      const ringMat = new THREE.MeshBasicMaterial({
        color,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.7,
      });
      trackMapMaterial(ringMat, colorKey);
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.position.set(x, y, 2.2);
      mapGroup.add(ring);
      pulseRings.push({ ring, phase: idx * 0.6 });
    }

    // 3D Curved Signal Arcs arching above Egypt from Cairo to active governorates
    if (g.name !== "القاهرة" && hasActivity && signalArcs.length < 14) {
      const dist = pos.distanceTo(cairoVec);
      const mid = new THREE.Vector3((cairoVec.x + x) * 0.5, (cairoVec.y + y) * 0.5, 14 + dist * 0.22);
      const curve = new THREE.QuadraticBezierCurve3(cairoVec, mid, pos);
      const arcGeo = new THREE.BufferGeometry().setFromPoints(curve.getPoints(28));
      const arcKey = g.issues_count > 0 ? "arcIssue" : "arcActive";
      const arcMat = new THREE.LineBasicMaterial({
        color: palette[arcKey],
        transparent: true,
        opacity: 0.42,
      });
      trackMapMaterial(arcMat, arcKey);
      mapGroup.add(new THREE.Line(arcGeo, arcMat));

      const dot = new THREE.Mesh(sharedDotGeo, sharedDotMat);
      mapGroup.add(dot);
      signalArcs.push({ curve, dot, t: (idx * 0.14) % 1 });
    }

    // Floating Arabic Governorate Label directly over its pin on the Egypt Map
    const lbl = document.createElement("div");
    lbl.className = "globe-gov-label" + (g.issues_count > 0 ? " has-issue" : "");
    lbl.dataset.gov = g.name;
    lbl.setAttribute("role", "button");
    lbl.setAttribute("tabindex", "0");
    lbl.setAttribute("aria-label", `محافظة ${g.name} (${g.articles_count} مقال، ${g.events_count} حدث، ${g.issues_count} مشكلة)`);
    lbl.innerHTML = `<span class="lbl-dot"></span><span>${g.name}</span>${g.articles_count > 0 ? `<span class="lbl-cnt">${g.articles_count}</span>` : ""}`;
    lbl.addEventListener("click", (ev) => {
      ev.stopPropagation();
      selectGovernorate(g.name);
    });
    lbl.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        selectGovernorate(g.name);
      }
    });
    labelsContainer.appendChild(lbl);
    labelElements.push({ el: lbl, localPos: pos.clone() });
  });
}

function updateFloatingLabels() {
  const len = labelElements.length;
  if (!len) return;
  const matWorld = mapGroup.matrixWorld;

  for (let i = 0; i < len; i++) {
    const item = labelElements[i];
    _worldPos.copy(item.localPos).applyMatrix4(matWorld);
    _projected.copy(_worldPos).project(camera);
    const x = (_projected.x * 0.5 + 0.5) * canvasW;
    const y = (-(_projected.y * 0.5) + 0.5) * canvasH;
    item.el.style.transform = `translate3d(${x.toFixed(0)}px, ${(y - 8).toFixed(0)}px, 0) translate(-50%, -100%)`;
  }
}

function handleMapClick(e) {
  const wrap = document.getElementById("globe-canvas-wrap");
  const rect = wrap.getBoundingClientRect();
  mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(mouse, camera);
  const hits = raycaster.intersectObjects(govMarkers);
  if (hits.length > 0) {
    selectGovernorate(hits[0].object.userData.name);
  }
}

function animate() {
  requestAnimationFrame(animate);
  if (!heroVisible) return;

  if (!reducedMotion) {
    mapGroup.rotation.x += (targetTilt.x - mapGroup.rotation.x) * 0.08;
    mapGroup.rotation.y += (targetTilt.y - mapGroup.rotation.y) * 0.08;

    const tNow = performance.now() * 0.0035;
    for (let i = 0; i < pulseRings.length; i++) {
      const p = pulseRings[i];
      const s = 1 + 0.45 * Math.sin(tNow + p.phase);
      p.ring.scale.set(s, s, 1);
      p.ring.material.opacity = 0.72 - 0.35 * Math.sin(tNow + p.phase);
    }

    for (let i = 0; i < signalArcs.length; i++) {
      const a = signalArcs[i];
      a.t = (a.t + 0.0065) % 1;
      a.curve.getPointAt(a.t, a.dot.position);
    }

    if (nileMainCurve) {
      for (let i = 0; i < nileParticles.length; i++) {
        const np = nileParticles[i];
        np.t = (np.t + 0.0035) % 1;
        nileMainCurve.getPointAt(np.t, np.mesh.position);
      }
    }
  }

  renderer.render(scene, camera);
  updateFloatingLabels();
}

function renderStateBox(containerEl, type, title, desc, retryFn = null) {
  if (!containerEl) return;
  containerEl.innerHTML = `
    <div class="state-box ${type === "error" ? "error-box" : ""}" role="${type === "error" ? "alert" : "status"}">
      <h4>${title}</h4>
      <p>${desc}</p>
      ${retryFn ? `<button class="btn-primary state-retry-btn">إعادة المحاولة ↻</button>` : ""}
    </div>
  `;
  if (retryFn) {
    const btn = containerEl.querySelector(".state-retry-btn");
    if (btn) btn.addEventListener("click", retryFn);
  }
}

// --- API & UI Rendering ---
async function loadOverview() {
  const res = await fetch("/api/overview");
  const data = await res.json();
  const c = data.counts || {};
  animateNumber("kpi-articles", c.total_articles || 0);
  animateNumber("kpi-alerts", c.total_alerts || 0);
  animateNumber("kpi-events", c.total_events || 0);
  animateNumber("kpi-issues", c.total_issues || 0);
  const clEl = document.getElementById("kpi-clusters");
  if (clEl) clEl.textContent = (c.multi_source_clusters || 0).toLocaleString("ar-EG");
  renderDailyDigest(data.latest_digest);
}

function renderDailyDigest(digestRow) {
  if (!digestRow || !digestRow.digest_payload) return;
  const p = digestRow.digest_payload;
  const meta = document.getElementById("digest-meta");
  if (meta) {
    meta.textContent = `تم تقييم ${digestRow.articles_evaluated || 0} مقال خلال آخر ${digestRow.window_hours || 24} ساعة`;
  }

  const catsEl = document.getElementById("digest-categories");
  if (catsEl && p.category_breakdown) {
    catsEl.innerHTML = Object.entries(p.category_breakdown)
      .sort((a, b) => b[1] - a[1])
      .map(([cat, cnt]) => `<div class="digest-cat-pill"><span>${newsLabel(cat, NEWS_CATEGORY_LABELS)}</span><strong>${cnt}</strong></div>`)
      .join("");
  }

  const renderList = (items, isPos) =>
    (items || [])
      .map(
        (it) => `
      <article class="alert-card">
        <div class="badges-row">
          <span class="badge ${isPos ? "badge-pos" : "badge-neg"}">${isPos ? "إيجابي" : "سلبي"}</span>
          <span class="badge">${newsLabel(it.category, NEWS_CATEGORY_LABELS)}</span>
          <span class="badge">${it.source_name || ""}</span>
          ${getToneBadge(it.tone)}
        </div>
        <h3>${it.title}</h3>
        <p class="alert-rationale">${it.summary || it.rationale || ""}</p>
        <div class="card-foot">
          <span>${it.rationale || ""}</span>
          <a href="${it.canonical_url}" target="_blank" rel="noopener">المصدر ↗</a>
        </div>
      </article>`
      )
      .join("");

  const posEl = document.getElementById("digest-pos-list");
  const negEl = document.getElementById("digest-neg-list");
  if (posEl) posEl.innerHTML = renderList(p.top_positive_for_egypt, true);
  if (negEl) negEl.innerHTML = renderList(p.top_negative_for_egypt, false);
}

function animateNumber(id, target) {
  const el = document.getElementById(id);
  if (!el) return;
  const obj = { val: 0 };
  gsap.to(obj, {
    val: target,
    duration: 1.1,
    ease: "power2.out",
    onUpdate: () => {
      el.textContent = Math.round(obj.val).toLocaleString("ar-EG");
    },
  });
}

function renderGovPills(filterText = "") {
  const pills = document.getElementById("gov-pills");
  const q = filterText.trim();
  const filtered = q ? governoratesList.filter((g) => g.name.includes(q)) : governoratesList;
  pills.innerHTML = filtered
    .map(
      (g) => `
      <button class="gov-pill" data-gov="${g.name}">
        <span>${g.name}</span>
        <span class="cnt">${g.articles_count}</span>
      </button>`
    )
    .join("");

  pills.querySelectorAll(".gov-pill").forEach((btn) => {
    btn.addEventListener("click", () => selectGovernorate(btn.dataset.gov));
  });
}

async function loadGovernorates() {
  try {
    const res = await fetch("/api/governorates");
    if (!res.ok) throw new Error(`تعذر الاتصال بالخادم (رمز الحالة ${res.status}).`);
    const data = await res.json();
    governoratesList = data.governorates || [];
    addGovernorateMarkers(governoratesList);
    renderGovPills();

    const sel = document.getElementById("gov-mobile-select");
    if (sel) {
      sel.innerHTML =
        `<option value="">-- اختر من القائمة (${governoratesList.length}) --</option>` +
        governoratesList
          .map((g) => `<option value="${g.name}">${g.name} (${g.articles_count} مقال)</option>`)
          .join("");
    }
    const ragGovSel = document.getElementById("rag-gov-filter");
    if (ragGovSel) {
      ragGovSel.innerHTML =
        `<option value="">📍 كل محافظات مصر</option>` +
        governoratesList.map((g) => `<option value="${g.name}">📍 ${g.name}</option>`).join("");
    }
    const personalGovSel = document.getElementById("personal-gov-filter");
    if (personalGovSel) {
      const current = personalGovSel.value;
      personalGovSel.innerHTML =
        `<option value="">كل المحافظات</option>` +
        governoratesList.map((g) => `<option value="${g.name}">${g.name}</option>`).join("");
      if (current) personalGovSel.value = current;
    }
  } catch (err) {
    renderStateBox(
      document.getElementById("gov-pills"),
      "error",
      "تعذر تحميل قائمة المحافظات",
      "تأكد من اتصال الخادم بقاعدة البيانات.",
      () => loadGovernorates()
    );
  }
}

async function selectGovernorate(govName) {
  const govObj = governoratesList.find((g) => g.name === govName);
  const gx = govObj && govObj.mapX !== undefined ? govObj.mapX : 0;
  const gy = govObj && govObj.mapY !== undefined ? govObj.mapY : 0;

  // Smooth GSAP camera fly-to over the selected governorate on the 3D Egypt Map
  gsap.to(mapGroup.position, {
    x: -gx + (canvasW > 700 ? 45 : 0),
    y: -gy * 0.75,
    duration: 1.05,
    ease: "power3.inOut",
  });
  gsap.to(camera.position, {
    x: 0,
    y: -12,
    z: 165,
    duration: 1.1,
    ease: "power3.inOut",
  });

  document.querySelectorAll(".gov-pill, .globe-gov-label").forEach((b) => {
    b.classList.toggle("active", b.dataset.gov === govName);
  });

  const drawer = document.getElementById("gov-drawer");
  drawer.classList.remove("hidden");
  gsap.fromTo(drawer, { x: -24, opacity: 0 }, { x: 0, opacity: 1, duration: 0.3, ease: "power2.out" });

  document.getElementById("drawer-gov-name").textContent = govName;
  document.getElementById("drawer-body").innerHTML = `<div class="loading-msg">جارٍ تحميل أخبار وأحداث ${escapeUiHtml(govName)}...</div>`;

  try {
    const res = await fetch(`/api/governorates/${encodeURIComponent(govName)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    currentGovData = await res.json();
    document.getElementById("d-articles-cnt").textContent = (currentGovData.articles || []).length;
    document.getElementById("d-events-cnt").textContent = (currentGovData.events || []).length;
    document.getElementById("d-issues-cnt").textContent = (currentGovData.issues || []).length;
    renderDrawerTab(currentTab);
  } catch (_govErr) {
    document.getElementById("drawer-body").innerHTML = `<div class="loading-msg">تعذر تحميل بيانات محافظة ${escapeUiHtml(govName)}. يرجى المحاولة مرة أخرى.</div>`;
  }
}

function resetMapView() {
  closeDrawer();
  gsap.to(mapGroup.position, { x: 0, y: 0, duration: 1.0, ease: "power3.inOut" });
  gsap.to(camera.position, { x: 0, y: -18, z: 255, duration: 1.05, ease: "power3.inOut" });
}

function renderPaginatedList(items, gridEl, moreWrapEl, renderCardFn, pageSize = 36) {
  let shown = 0;
  gridEl.innerHTML = "";
  if (moreWrapEl) moreWrapEl.innerHTML = "";

  function showNext(batchSize) {
    const slice = items.slice(shown, shown + batchSize);
    gridEl.insertAdjacentHTML("beforeend", slice.map(renderCardFn).join(""));
    shown += slice.length;
    if (!moreWrapEl) return;
    const rem = items.length - shown;
    if (rem > 0) {
      moreWrapEl.innerHTML = `
        <button class="btn-primary btn-more">عرض المزيد (${Math.min(pageSize, rem)} من أصل ${rem} متبقي)</button>
        <button class="btn-outline btn-all">عرض الكل (${items.length})</button>
      `;
      moreWrapEl.querySelector(".btn-more").addEventListener("click", () => showNext(pageSize));
      moreWrapEl.querySelector(".btn-all").addEventListener("click", () => showNext(rem));
    } else {
      moreWrapEl.innerHTML = "";
    }
  }

  showNext(pageSize);
}

function renderDrawerTab(tab, showAll = false) {
  currentTab = tab;
  document.querySelectorAll(".dtab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  const body = document.getElementById("drawer-body");
  if (!currentGovData) return;

  const limit = showAll ? 5000 : 40;

  if (tab === "articles") {
    const list = currentGovData.articles || [];
    if (!list.length) {
      body.innerHTML = `<div class="loading-msg">لا توجد مقالات مسجلة لهذه المحافظة بعد.</div>`;
      return;
    }
    const rem = list.length - limit;
    body.innerHTML =
      list
        .slice(0, limit)
        .map(
          (a) => `
        <div class="drawer-item">
          <div class="badges-row" style="margin-bottom:6px">
            <span class="badge">${escapeUiHtml(newsLabel(a.category, NEWS_CATEGORY_LABELS))}</span>
            <span class="badge">${escapeUiHtml(a.source_name || "")}</span>
            ${a.impact_label ? `<span class="badge ${String(a.impact_label).includes("إيجابي") ? "badge-pos" : String(a.impact_label).includes("سلبي") ? "badge-neg" : ""}">${escapeUiHtml(a.impact_label)}</span>` : ""}
          </div>
          <h4>${escapeUiHtml(a.title)}</h4>
          <p>${escapeUiHtml(a.summary_generated || "")}</p>
          <a href="${safeHrefUrl(a.canonical_url)}" target="_blank" rel="noopener">اقرأ الخبر الأصلي ↗</a>
        </div>`
        )
        .join("") +
      (rem > 0
        ? `<button id="drawer-show-all" class="btn-primary" style="width:100%;margin-top:8px;">عرض كل الأخبار (${list.length})</button>`
        : "");
  } else if (tab === "events") {
    const list = currentGovData.events || [];
    if (!list.length) {
      body.innerHTML = `<div class="loading-msg">لا توجد أحداث مستخرجة لهذه المحافظة بعد.</div>`;
      return;
    }
    const rem = list.length - limit;
    body.innerHTML =
      list
        .slice(0, limit)
        .map(
          (ev) => `
        <div class="drawer-item">
          <div class="badges-row" style="margin-bottom:6px">
            <span class="badge">${escapeUiHtml(newsLabel(ev.event_type, NEWS_EVENT_TYPE_LABELS))}</span>
            <span class="badge badge-amber">${escapeUiHtml(newsLabel(ev.event_status, NEWS_EVENT_STATUS_LABELS))}</span>
            ${ev.city ? `<span class="badge">${escapeUiHtml(ev.city)}</span>` : ""}
          </div>
          <h4>${escapeUiHtml(ev.event_title)}</h4>
          <p>${escapeUiHtml(ev.event_description)}</p>
          <a href="${safeHrefUrl(ev.canonical_url)}" target="_blank" rel="noopener">المصدر: ${escapeUiHtml(ev.source_name)} ↗</a>
        </div>`
        )
        .join("") +
      (rem > 0
        ? `<button id="drawer-show-all" class="btn-primary" style="width:100%;margin-top:8px;">عرض كل الأحداث (${list.length})</button>`
        : "");
  } else {
    const list = currentGovData.issues || [];
    if (!list.length) {
      body.innerHTML = `<div class="loading-msg">لا توجد مشكلات مرصودة لهذه المحافظة بعد.</div>`;
      return;
    }
    const rem = list.length - limit;
    body.innerHTML =
      list
        .slice(0, limit)
        .map(
          (iss) => `
        <div class="drawer-item">
          <div class="badges-row" style="margin-bottom:6px">
            <span class="badge badge-neg">${escapeUiHtml(iss.severity)}</span>
            <span class="badge">${escapeUiHtml(iss.sector || "")}</span>
            <span class="badge">${escapeUiHtml(newsLabel(iss.issue_type))}</span>
          </div>
          <h4>${escapeUiHtml(iss.issue_description)}</h4>
          ${iss.evidence ? `<p>"${escapeUiHtml(iss.evidence)}"</p>` : ""}
          <a href="${safeHrefUrl(iss.canonical_url)}" target="_blank" rel="noopener">المصدر: ${escapeUiHtml(iss.source_name)} ↗</a>
        </div>`
        )
        .join("") +
      (rem > 0
        ? `<button id="drawer-show-all" class="btn-primary" style="width:100%;margin-top:8px;">عرض كل المشكلات (${list.length})</button>`
        : "");
  }

  const allBtn = document.getElementById("drawer-show-all");
  if (allBtn) {
    allBtn.addEventListener("click", () => renderDrawerTab(tab, true));
  }
}

function closeDrawer() {
  document.getElementById("gov-drawer").classList.add("hidden");
  document.querySelectorAll(".gov-pill, .globe-gov-label").forEach((b) => b.classList.remove("active"));
  gsap.to(mapGroup.position, { x: 0, y: 0, duration: 0.9, ease: "power2.out" });
  gsap.to(camera.position, { x: 0, y: -18, z: 255, duration: 0.95, ease: "power2.out" });
}

async function loadHighImpact(filter = "new") {
  let url = "/api/high-impact?limit=2000";
  if (filter === "new") url += "&only_new_logic=true";
  if (filter === "pos") url += "&label=" + encodeURIComponent("إيجابي محتمل");
  if (filter === "neg") url += "&label=" + encodeURIComponent("سلبي محتمل");

  const grid = document.getElementById("high-impact-grid");
  const moreWrap = document.getElementById("impact-more-wrap");
  grid.innerHTML = `<div class="loading-msg">جارٍ تحميل الأخبار عالية الأثر...</div>`;
  if (moreWrap) moreWrap.innerHTML = "";

  const res = await fetch(url);
  const data = await res.json();
  if (!data.alerts.length) {
    grid.innerHTML = `<div class="loading-msg">لا توجد تنبيهات مطابقة لهذا الفلتر حاليًا.</div>`;
    return;
  }
  renderPaginatedList(
    data.alerts,
    grid,
    moreWrap,
    (al) => `
      <article class="alert-card">
        <div class="badges-row">
          <span class="badge ${al.impact_label.includes("إيجابي") ? "badge-pos" : "badge-neg"}">${al.impact_label}</span>
          ${al.impact_level ? `<span class="badge badge-amber">${al.impact_level} ${al.impact_scope ? "• " + al.impact_scope : ""}</span>` : ""}
          <span class="badge">${newsLabel(al.category, NEWS_CATEGORY_LABELS)}</span>
          ${getToneBadge(al.tone)}
          ${al.alert_reason ? `<span class="badge">${al.alert_reason}</span>` : ""}
        </div>
        <h3>${al.title}</h3>
        <p class="alert-rationale">${al.rationale || ""}</p>
        ${al.evidence ? `<div class="alert-evidence">"${al.evidence}"</div>` : ""}
        <div class="card-foot">
          <span>${al.source_name}</span>
          <a href="${al.canonical_url}" target="_blank" rel="noopener">قراءة المقال ↗</a>
        </div>
      </article>`
  );
}

async function loadIssues(severity = "") {
  let url = "/api/issues?limit=2000";
  if (severity) url += "&severity=" + encodeURIComponent(severity);
  const grid = document.getElementById("issues-grid");
  const moreWrap = document.getElementById("issues-more-wrap");
  const res = await fetch(url);
  const data = await res.json();
  if (!data.issues || !data.issues.length) {
    grid.innerHTML = `<div class="loading-msg">لا توجد مشكلات مطابقة لهذا الفلتر.</div>`;
    if (moreWrap) moreWrap.innerHTML = "";
    return;
  }
  renderPaginatedList(
    data.issues,
    grid,
    moreWrap,
    (iss) => `
      <article class="alert-card">
        <div class="badges-row">
          <span class="badge ${iss.severity === "حرج" || iss.severity === "مرتفع" ? "badge-neg" : "badge-amber"}">${iss.severity}</span>
          ${iss.sector ? `<span class="badge">${iss.sector}</span>` : ""}
          <span class="badge">${iss.issue_type}</span>
          ${iss.governorate_name ? `<span class="badge">📍 ${iss.governorate_name}</span>` : ""}
        </div>
        <h3>${iss.issue_description}</h3>
        <p class="alert-rationale">${iss.title}</p>
        ${iss.evidence ? `<div class="alert-evidence">"${iss.evidence}"</div>` : ""}
        <div class="card-foot">
          <span>${iss.source_name}</span>
          <a href="${iss.canonical_url}" target="_blank" rel="noopener">قراءة الخبر ↗</a>
        </div>
      </article>`
  );
}

async function loadEvents(status = "") {
  let url = "/api/events?limit=2000";
  if (status) url += "&status=" + encodeURIComponent(status);
  const grid = document.getElementById("events-grid");
  const moreWrap = document.getElementById("events-more-wrap");
  const res = await fetch(url);
  const data = await res.json();
  if (!data.events || !data.events.length) {
    grid.innerHTML = `<div class="loading-msg">لا توجد أحداث مطابقة لهذه المرحلة.</div>`;
    if (moreWrap) moreWrap.innerHTML = "";
    return;
  }
  renderPaginatedList(
    data.events,
    grid,
    moreWrap,
    (ev) => `
      <article class="alert-card">
        <div class="badges-row">
          <span class="badge badge-amber">${newsLabel(ev.event_status, NEWS_EVENT_STATUS_LABELS)}</span>
          <span class="badge">${newsLabel(ev.event_type, NEWS_EVENT_TYPE_LABELS)}</span>
          <span class="badge">${newsLabel(ev.action, NEWS_EVENT_ACTION_LABELS)}</span>
          ${ev.locations_label ? `<span class="badge">📍 ${ev.locations_label}</span>` : ""}
        </div>
        <h3>${ev.event_title}</h3>
        <p class="alert-rationale">${ev.event_description}</p>
        ${ev.expected_outcome ? `<div class="alert-evidence">النتيجة المتوقعة: ${ev.expected_outcome}</div>` : ""}
        <div class="card-foot">
          <span>${ev.source_name} ${ev.event_date ? "• " + ev.event_date : ""}</span>
          <button class="btn-outline event-timeline-open" type="button" data-event-id="${ev.id}">خط زمني وتغطيات</button>
          <a href="${ev.canonical_url}" target="_blank" rel="noopener">المصدر ↗</a>
        </div>
      </article>`
  );
}

// --- Personal feed (browser-owned preferences) and event timeline ---
function loadPersonalPreferences() {
  try {
    return JSON.parse(localStorage.getItem("egypt-news-personal-feed") || "{}");
  } catch (_error) {
    return {};
  }
}

let personalFeedFirstLoad = true;

async function loadPersonalFeed(silent = false) {
  const grid = document.getElementById("personal-feed-grid");
  const status = document.getElementById("personal-feed-status");
  if (!grid) return;
  const prefs = loadPersonalPreferences();
  const governorate = document.getElementById("personal-gov-filter")?.value ?? prefs.governorate ?? "";
  const category = document.getElementById("personal-category-filter")?.value ?? prefs.category ?? "";
  const days = document.getElementById("personal-days-filter")?.value ?? prefs.days ?? "1";
  const params = new URLSearchParams({ days, limit: "40" });
  if (governorate) params.set("governorate", governorate);
  if (category) params.set("category", category);
  if (!silent) grid.innerHTML = `<div class="loading-msg">جارٍ تجهيز نشرتك…</div>`;
  try {
    const res = await fetch("/api/personalized-feed?" + params.toString());
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const articles = data.articles || [];
    const knownKey = "egypt-news-personal-seen";
    let known = [];
    try { known = JSON.parse(localStorage.getItem(knownKey) || "[]"); } catch (_error) { known = []; }
    const knownSet = new Set(known.map(String));
    const fresh = articles.filter((a) => !knownSet.has(String(a.id)));
    const notifEnabled = localStorage.getItem("egypt-news-browser-notifications") === "true";
    if (!personalFeedFirstLoad && notifEnabled && "Notification" in window && Notification.permission === "granted") {
      fresh.slice(0, 3).forEach((article) => {
        const notification = new Notification("خبر جديد يطابق اهتماماتك", {
          body: article.title,
          tag: "egypt-news-" + article.id,
        });
        notification.onclick = () => {
          window.open(article.canonical_url, "_blank", "noopener");
          notification.close();
        };
      });
    }
    personalFeedFirstLoad = false;
    localStorage.setItem(knownKey, JSON.stringify(articles.map((a) => a.id).slice(0, 100)));
    if (status) {
      status.textContent = `${articles.length} خبر ضمن تفضيلاتك` +
        (fresh.length && !notifEnabled ? ` • ${fresh.length} جديد منذ آخر زيارة` : "") +
        ". تغطية المصادر تعكس الأرشيف ولا تثبت صحة الخبر.";
    }
    if (!articles.length) {
      grid.innerHTML = `<div class="loading-msg">لا توجد أخبار مطابقة للفترة والاهتمامات المختارة.</div>`;
      return;
    }
    grid.innerHTML = articles.map((a) => {
      const coverage = Number(a.source_coverage || 1);
      return `<article class="alert-card personal-feed-card">
        <div class="badges-row">
          <span class="badge">${escapeUiHtml(newsLabel(a.category, NEWS_CATEGORY_LABELS))}</span>
          <span class="badge">${escapeUiHtml(a.source_name)}</span>
          <span class="evidence-signal ${coverage < 2 ? "single" : ""}">${escapeUiHtml(a.coverage_label)}</span>
          ${a.has_explicit_event_date ? `<span class="badge">تاريخ الحدث: ${escapeUiHtml(String(a.event_date).slice(0, 10))}</span>` : ""}
        </div>
        <h3>${escapeUiHtml(a.title)}</h3>
        <p class="alert-rationale">${escapeUiHtml(a.summary_generated)}</p>
        <div class="card-foot">
          <span>تاريخ النشر: ${escapeUiHtml(a.published_at ? String(a.published_at).slice(0, 10) : "غير متاح")}</span>
          <a href="${safeHrefUrl(a.canonical_url)}" target="_blank" rel="noopener">المصدر ↗</a>
        </div>
      </article>`;
    }).join("");
  } catch (error) {
    if (!silent) grid.innerHTML = `<div class="loading-msg">تعذر تحميل النشرة المخصصة. حاول مرة أخرى.</div>`;
    console.error("Personalized feed failed:", error);
  }
}

async function openEventTimeline(eventId) {
  const modal = document.getElementById("event-timeline-modal");
  const content = document.getElementById("event-timeline-content");
  if (!modal || !content) return;
  modal.classList.remove("hidden");
  content.innerHTML = `<div class="loading-msg">جارٍ تحميل الخط الزمني للتغطيات…</div>`;
  try {
    const res = await fetch("/api/events/" + encodeURIComponent(eventId));
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (!data.event) throw new Error("الحدث غير موجود");
    const e = data.event;
    const timeline = (data.timeline || []).map((t) => `<article class="timeline-entry">
      <strong>${escapeUiHtml(t.source_name || "مصدر")}</strong>
      <div class="timeline-dates">
        ${t.published_at ? `<span>تاريخ النشر: ${escapeUiHtml(String(t.published_at).slice(0, 16).replace("T", " "))}</span>` : ""}
        ${t.event_date ? `<span>تاريخ الحدث المذكور: ${escapeUiHtml(String(t.event_date).slice(0, 10))}</span>` : ""}
      </div>
      <p>${escapeUiHtml(t.title)}</p>
      ${t.summary_generated ? `<p>${escapeUiHtml(t.summary_generated)}</p>` : ""}
      <a href="${safeHrefUrl(t.canonical_url)}" target="_blank" rel="noopener">افتح المصدر الأصلي ↗</a>
    </article>`).join("");
    content.innerHTML = `
      <span class="badge">${escapeUiHtml(newsLabel(e.event_type, NEWS_EVENT_TYPE_LABELS) || "حدث")}</span>
      <span class="badge badge-amber">${escapeUiHtml(newsLabel(e.event_status, NEWS_EVENT_STATUS_LABELS))}</span>
      <h2 id="event-timeline-title">${escapeUiHtml(e.event_title)}</h2>
      <p class="alert-rationale">${escapeUiHtml(e.event_description)}</p>
      <div class="timeline-dates">
        <span>📍 ${escapeUiHtml(e.locations_label || "الموقع غير محدد")}</span>
        ${e.event_date
          ? `<span>تاريخ وقوع الحدث: ${escapeUiHtml(String(e.event_date).slice(0, 10))}</span>`
          : `<span>تاريخ وقوع الحدث غير محدد في البيانات</span>`}
      </div>
      <h3 style="margin-top:22px;">تسلسل التغطيات الصحفية</h3>
      <div class="timeline-list">${timeline}</div>
      <p class="panel-sub">قد لا تذكر بعض التغطيات تاريخ وقوع الحدث صراحة.</p>`;
  } catch (error) {
    content.innerHTML = `<div class="loading-msg">تعذر تحميل تفاصيل الحدث. ${escapeUiHtml(error.message)}</div>`;
  }
}

function initPersonalFeed() {
  const prefs = loadPersonalPreferences();
  const govSel = document.getElementById("personal-gov-filter");
  const catSel = document.getElementById("personal-category-filter");
  const daysSel = document.getElementById("personal-days-filter");
  if (govSel && prefs.governorate) govSel.value = prefs.governorate;
  if (catSel && prefs.category) catSel.value = prefs.category;
  if (daysSel && prefs.days) daysSel.value = prefs.days;

  document.getElementById("personal-feed-save")?.addEventListener("click", () => {
    const nextPrefs = {
      governorate: govSel?.value || "",
      category: catSel?.value || "",
      days: daysSel?.value || "1",
    };
    localStorage.setItem("egypt-news-personal-feed", JSON.stringify(nextPrefs));
    loadPersonalFeed();
  });

  document.getElementById("personal-notifications-toggle")?.addEventListener("click", async (event) => {
    const button = event.currentTarget;
    if (localStorage.getItem("egypt-news-browser-notifications") === "true") {
      localStorage.setItem("egypt-news-browser-notifications", "false");
      button.textContent = "تفعيل تنبيهات المتصفح";
      return;
    }
    if (!("Notification" in window)) return;
    const permission = await Notification.requestPermission();
    const enabled = permission === "granted";
    localStorage.setItem("egypt-news-browser-notifications", enabled ? "true" : "false");
    button.textContent = enabled ? "إيقاف تنبيهات المتصفح" : "تفعيل تنبيهات المتصفح";
  });

  if (localStorage.getItem("egypt-news-browser-notifications") === "true" &&
      "Notification" in window && Notification.permission === "granted") {
    const notifyBtn = document.getElementById("personal-notifications-toggle");
    if (notifyBtn) notifyBtn.textContent = "إيقاف تنبيهات المتصفح";
  }

  document.getElementById("event-timeline-close")?.addEventListener("click", () => {
    document.getElementById("event-timeline-modal")?.classList.add("hidden");
  });
  document.getElementById("event-timeline-modal")?.addEventListener("click", (event) => {
    if (event.target.id === "event-timeline-modal") event.currentTarget.classList.add("hidden");
  });
  document.addEventListener("click", (event) => {
    const button = event.target.closest(".event-timeline-open");
    if (button) openEventTimeline(button.dataset.eventId);
  });

  loadPersonalFeed(true);
}

async function loadEntities(etype = "") {
  let url = "/api/entities/top?limit=18";
  if (etype) url += "&entity_type=" + encodeURIComponent(etype);
  const cloud = document.getElementById("entities-cloud");
  const res = await fetch(url);
  const data = await res.json();
  if (!data.entities || !data.entities.length) {
    cloud.innerHTML = `<div class="loading-msg">لا توجد كيانات مطابقة.</div>`;
    return;
  }
  cloud.innerHTML = data.entities
    .map(
      (e) => `
      <button class="entity-chip" data-ename="${e.entity_name}">
        <span>${e.entity_name}</span>
        <span class="ent-type">(${e.entity_type})</span>
        <span class="ent-cnt">${e.mentions_count}</span>
      </button>`
    )
    .join("");

  cloud.querySelectorAll(".entity-chip").forEach((btn) => {
    btn.addEventListener("click", () => selectEntity(btn.dataset.ename, btn));
  });
}

async function selectEntity(entityName, btnEl) {
  document.querySelectorAll(".entity-chip").forEach((b) => b.classList.remove("active"));
  if (btnEl) btnEl.classList.add("active");

  const box = document.getElementById("entity-articles-box");
  const list = document.getElementById("entity-articles-list");
  document.getElementById("entity-box-title").textContent = `الأخبار المرتبطة بـ: ${entityName}`;
  box.classList.remove("hidden");
  list.innerHTML = `<div class="loading-msg">جارٍ تحميل الأخبار...</div>`;

  const res = await fetch(`/api/entities/${encodeURIComponent(entityName)}/articles?limit=500`);
  const data = await res.json();
  renderPaginatedList(
    data.articles || [],
    list,
    null,
    (a) => `
      <article class="alert-card">
        <div class="badges-row">
          <span class="badge">${newsLabel(a.category, NEWS_CATEGORY_LABELS)}</span>
          <span class="badge">${a.source_name || ""}</span>
          ${getToneBadge(a.tone)}
          ${a.impact_label ? `<span class="badge">${a.impact_label}</span>` : ""}
        </div>
        <h3>${a.title}</h3>
        <p class="alert-rationale">${a.summary_generated || ""}</p>
        <div class="card-foot">
          <span>${a.source_name}</span>
          <a href="${a.canonical_url}" target="_blank" rel="noopener">قراءة الخبر ↗</a>
        </div>
      </article>`,
    500
  );
}

async function loadClusters() {
  const res = await fetch("/api/clusters?limit=500");
  const data = await res.json();
  const grid = document.getElementById("clusters-grid");
  const moreWrap = document.getElementById("clusters-more-wrap");
  if (!data.clusters.length) {
    grid.innerHTML = `<div class="loading-msg">لا توجد قصص متعددة المصادر بعد.</div>`;
    if (moreWrap) moreWrap.innerHTML = "";
    return;
  }
  renderPaginatedList(
    data.clusters,
    grid,
    moreWrap,
    (cl) => `
      <article class="alert-card">
        <div class="badges-row">
          <span class="badge badge-amber">${cl.unique_media_count} صحف غطّت الحدث</span>
          <span class="badge">${newsLabel(cl.category, NEWS_CATEGORY_LABELS)}</span>
          <span class="badge ${cl.egypt_impact_label.includes("إيجابي") ? "badge-pos" : cl.egypt_impact_label.includes("سلبي") ? "badge-neg" : ""}">${cl.egypt_impact_label}</span>
        </div>
        <h3>${cl.main_title}</h3>
        <p class="alert-rationale">${cl.summary}</p>
        <div class="cluster-sources" style="display:flex;flex-direction:column;gap:8px;margin-top:10px;">
          ${(cl.sources || [])
            .map(
              (s) => `
            <div style="background:var(--panel-soft);border:1px solid rgba(var(--slate-rgb),0.16);border-radius:10px;padding:10px 12px;">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:4px;flex-wrap:wrap;">
                <strong style="color:var(--sky);font-size:13px;">${s.source_name}</strong>
                <div style="display:flex;gap:6px;align-items:center;font-size:11px;color:var(--text-muted);">
                  ${s.tone ? `<span class="badge" style="font-size:10.5px;padding:2px 7px;">${s.tone}</span>` : ""}
                  ${s.event_date ? `<span>تاريخ الحدث: ${String(s.event_date).slice(0, 10)}</span>` : ""}
                  ${s.published_at ? `<span>النشر: ${String(s.published_at).slice(0, 16).replace("T", " ")}</span>` : ""}
                </div>
              </div>
              <div style="font-weight:700;font-size:13.5px;color:var(--text);margin-bottom:4px;">${s.title}</div>
              ${s.summary_generated ? `<div style="font-size:12.5px;color:var(--text-muted);line-height:1.55;margin-bottom:6px;">${s.summary_generated.slice(0, 190)}${s.summary_generated.length > 190 ? "..." : ""}</div>` : ""}
              <a href="${s.canonical_url}" target="_blank" rel="noopener" style="font-size:12px;color:var(--teal-bright);text-decoration:none;font-weight:600;">فتح تغطية ${s.source_name} ↗</a>
            </div>`
            )
            .join("")}
        </div>
      </article>`,
    18
  );
}

async function loadDataQuality() {
  const overallBox = document.getElementById("quality-overall-box");
  const grid = document.getElementById("quality-sources-grid");
  if (!overallBox || !grid) return;

  try {
    const res = await fetch("/api/data-quality");
    const data = await res.json();
    const ov = data.overall || {};
    overallBox.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:14px;">
        <div>
          <h4 class="bento-box-title" style="margin-bottom:4px;">ملخص اكتمال قاعدة البيانات (${(ov.total_articles || 0).toLocaleString("ar-EG")} مقال)</h4>
          <span style="font-size:12.5px;color:var(--text-muted);">آخر دورة سحب: ${data.last_scrape_cairo || "متصل"}</span>
        </div>
        <div style="display:flex;gap:14px;flex-wrap:wrap;">
          <span class="badge badge-pos">اكتمال التواريخ: ${ov.date_completeness_pct ?? 100}%</span>
          <span class="badge badge-pos">اكتمال الملخصات: ${ov.summary_completeness_pct ?? 100}%</span>
          <span class="badge badge-amber">نجاح التحليل: ${ov.llm_success_rate_pct ?? 100}% (الأعطال: ${ov.llm_failures_total ?? 0})</span>
          <span class="badge">تغطية التضمينات: ${ov.rag_embedding_coverage_pct ?? 100}%</span>
        </div>
      </div>
    `;

    grid.innerHTML = (data.sources || [])
      .map(
        (s) => `
      <article class="alert-card">
        <div class="badges-row">
          <span class="badge ${s.extraction_status === "healthy" ? "badge-pos" : "badge-amber"}">${newsLabel(s.extraction_status, NEWS_SOURCE_STATUS_LABELS)}</span>
          <span class="badge">${s.analyzed_total.toLocaleString("ar-EG")} مقال محلل</span>
        </div>
        <h3>${s.source_name}</h3>
        <div style="display:flex;flex-direction:column;gap:6px;font-size:13px;color:var(--text-muted);margin:8px 0;">
          <div>• وجود تاريخ نشر صالح: <strong>${s.date_completeness_pct}%</strong></div>
          <div>• وجود ملخص كافٍ (≥ 60 حرف): <strong>${s.summary_completeness_pct}%</strong></div>
          <div>• متوسط طول الخبر: <strong>${s.avg_word_count || "—"} كلمة</strong></div>
          <div>• أخبار مرتبطة بتاريخ حدث صريح: <strong>${s.explicit_event_date_count}</strong></div>
          <div>• فشل التحليل المسجل: <strong>${s.llm_failures_count} (${s.llm_failure_rate_pct}%)</strong></div>
        </div>
      </article>`
      )
      .join("");
  } catch (err) {
    grid.innerHTML = `<div class="loading-msg">تعذر تحميل مؤشرات الجودة.</div>`;
  }
}

let currentArticlesCategory = "";
async function loadAllArticles(q = "", category = currentArticlesCategory) {
  currentArticlesCategory = category;
  let url = `/api/articles?limit=3000`;
  if (q.trim()) url += `&q=${encodeURIComponent(q.trim())}`;
  if (category) url += `&category=${encodeURIComponent(category)}`;

  const grid = document.getElementById("all-articles-grid");
  const moreWrap = document.getElementById("all-articles-more-wrap");
  const totalEl = document.getElementById("all-articles-total");
  grid.innerHTML = `<div class="loading-msg">جارٍ تحميل كل الأخبار...</div>`;
  if (moreWrap) moreWrap.innerHTML = "";

  const res = await fetch(url);
  const data = await res.json();
  if (totalEl) totalEl.textContent = (data.total || 0).toLocaleString("ar-EG");

  if (!data.articles || !data.articles.length) {
    grid.innerHTML = `<div class="loading-msg">لا توجد مقالات مطابقة للبحث.</div>`;
    return;
  }

  renderPaginatedList(
    data.articles,
    grid,
    moreWrap,
    (a) => `
      <article class="alert-card">
        <div class="badges-row">
          <span class="badge">${newsLabel(a.category, NEWS_CATEGORY_LABELS)}</span>
          <span class="badge">${a.source_name || ""}</span>
          ${getToneBadge(a.tone)}
          ${a.impact_label ? `<span class="badge ${a.impact_label.includes("إيجابي") ? "badge-pos" : a.impact_label.includes("سلبي") ? "badge-neg" : ""}">${a.impact_label}</span>` : ""}
          ${a.impact_level ? `<span class="badge badge-amber">${a.impact_level}</span>` : ""}
        </div>
        <h3>${a.title}</h3>
        <p class="alert-rationale">${a.summary_generated || ""}</p>
        <div class="card-foot">
          <span>${a.source_name}</span>
          <a href="${a.canonical_url}" target="_blank" rel="noopener">قراءة المقال ↗</a>
        </div>
      </article>`,
    36
  );
}

function switchWorkspaceTab(targetId) {
  document.querySelectorAll(".wtab").forEach((t) => {
    const isAct = t.dataset.target === targetId;
    t.classList.toggle("active", isAct);
    t.setAttribute("aria-selected", isAct ? "true" : "false");
  });
  document.querySelectorAll(".wpanel").forEach((p) => {
    p.classList.toggle("active", p.id === targetId);
  });
  const activeTab = document.querySelector(`.wtab[data-target="${targetId}"]`);
  const nav = activeTab ? activeTab.closest(".workspace-nav") : null;
  if (activeTab && nav && nav.scrollWidth > nav.clientWidth) {
    activeTab.scrollIntoView({
      block: "nearest",
      inline: "center",
      behavior: reducedMotion ? "auto" : "smooth",
    });
  }
}

// --- Telegram public channels ------------------------------------------------
let telegramNewsLoaded = false;
let telegramNewsSearchTimer = null;

async function loadTelegramSources() {
  const strip = document.getElementById("telegram-sources-strip");
  if (!strip) return;
  try {
    const res = await fetch("/api/telegram/sources");
    if (!res.ok) throw new Error(`تعذر تحميل قنوات تليجرام (${res.status}).`);
    const data = await res.json();
    const channels = data.channels || [];
    if (!channels.length) {
      strip.innerHTML = `<span class="panel-sub">لا توجد قنوات تليجرام مُعرّفة بعد.</span>`;
      return;
    }
    strip.innerHTML = channels
      .map(
        (ch) => `
        <span class="telegram-source-chip" title="@${escapeUiHtml(ch.handle)}">
          <span>${escapeUiHtml(ch.source_name)}</span>
          <strong>${Number(ch.ingested_count || 0).toLocaleString("ar-EG")}</strong>
        </span>`
      )
      .join("");
  } catch (error) {
    strip.innerHTML = `<span class="panel-sub">${escapeUiHtml(error.message || "تعذر تحميل القنوات.")}</span>`;
  }
}

async function loadTelegramNews(query = "") {
  const grid = document.getElementById("telegram-grid");
  const moreWrap = document.getElementById("telegram-more-wrap");
  const meta = document.getElementById("telegram-meta");
  if (!grid) return;
  try {
    let url = "/api/telegram?limit=300";
    if (query.trim()) url += "&q=" + encodeURIComponent(query.trim());
    const res = await fetch(url);
    if (!res.ok) throw new Error(`تعذر تحميل منشورات تليجرام (${res.status}).`);
    const data = await res.json();
    const posts = data.posts || [];
    const kpi = document.getElementById("kpi-telegram");
    if (kpi) kpi.textContent = Number(data.total || 0).toLocaleString("ar-EG");
    if (meta) {
      meta.textContent = posts.length
        ? `آخر ${posts.length.toLocaleString("ar-EG")} منشور من أصل ${Number(data.total || 0).toLocaleString("ar-EG")} منشور مُفهرس.`
        : "لا توجد منشورات تليجرام مطابقة بعد.";
    }
    if (!posts.length) {
      grid.innerHTML = `<div class="loading-msg">لم تُجمع أي منشورات تليجرام بعد. شغّل جامع تليجرام أو انتظر دورة Airflow القادمة.</div>`;
      if (moreWrap) moreWrap.innerHTML = "";
      return;
    }
    renderPaginatedList(
      posts,
      grid,
      moreWrap,
      (post) => `
        <article class="alert-card telegram-card">
          <div class="badges-row">
            <span class="badge badge-sky">تليجرام</span>
            <span class="badge">${escapeUiHtml(post.source_name || "")}</span>
            ${post.category ? `<span class="badge">${newsLabel(post.category, NEWS_CATEGORY_LABELS)}</span>` : ""}
            ${getToneBadge(post.tone)}
          </div>
          <h3>${escapeUiHtml(post.title || "")}</h3>
          <p class="alert-rationale">${escapeUiHtml(post.summary_generated || "")}</p>
          <div class="card-foot">
            <span>${post.published_at ? String(post.published_at).slice(0, 16).replace("T", " ") : ""}</span>
            <a href="${safeHrefUrl(post.canonical_url)}" target="_blank" rel="noopener">فتح المنشور ↗</a>
          </div>
        </article>`,
      36
    );
  } catch (error) {
    grid.innerHTML = `<div class="loading-msg">${escapeUiHtml(error.message || "تعذر تحميل منشورات تليجرام.")}</div>`;
    if (moreWrap) moreWrap.innerHTML = "";
  }
}

function initTelegramWorkspace() {
  if (telegramNewsLoaded) return;
  telegramNewsLoaded = true;
  loadTelegramNews();
  loadTelegramSources();
}

// --- YouTube registry / acquisition workspace (read-only) ---
const YT_GAP_LABELS = {
  identity_verification_gap: "فجوة التحقق من الهوية",
  egyptian_verified_depth: "عمق القنوات المصرية الموثقة",
  local_and_independent_gap: "القنوات المحلية والمستقلة",
  upper_egypt_gap: "تغطية الصعيد",
  alexandria_gap: "تغطية الإسكندرية",
  business_specialist_gap: "التخصص الاقتصادي",
  original_reporting_gap: "التقارير الأصلية",
  transcript_evidence_gap: "أدلة النصوص والتفريغ",
};

const YT_CRITERION_LABELS = {
  egypt_relevance: "الصلة بمصر",
  credibility: "المصداقية والموثوقية",
  publishing_activity: "النشاط والنشر",
  arabic_relevance: "الصلة بالعربية",
  diversity: "التنوع الجغرافي والموضوعي",
  original_reporting: "التقارير الأصلية",
  transcript_availability: "توافر النص",
};

const YT_CONFIDENCE_LABELS = {
  high: "عالية",
  medium: "متوسطة",
  low: "منخفضة",
};

const YT_COHERE_BLOCK_LABELS = {
  transcript_already_acquired: "النص مُحصّل بالفعل؛ لا حاجة لتفريغ جديد",
  no_local_media: "لا توجد وسائط محلية",
  media_not_authorized: "الوسائط غير مصرح بها",
  job_not_approved: "مهمة التفريغ غير معتمدة",
  service_not_approved: "خدمة المعالجة غير معتمدة",
  usage_policy_not_active: "سياسة الاستخدام غير نشطة",
  usage_denied: "استخدام المصدر مرفوض",
};

function ytText(value) {
  return String(value == null ? "" : value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[character]);
}

function ytNumber(value, digits = 0) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric.toFixed(digits) : "—";
}

function ytTierLabel(channel) {
  if (channel.verification_tier === "channel_id_verified") return "تحقق بمعرّف القناة";
  if (channel.verification_tier === "publisher_linked_url") return "رابط من موقع الناشر";
  if (channel.verification_tier === "research_verified") return "مراجعة بحثية";
  if (channel.verification_tier === "conflict") return "تعارض هوية";
  return "بحث أولي فقط";
}

function ytStatusClass(status) {
  if (status === "ready_for_rag" || status === "indexed") return "";
  if (status === "rejected") return "bad";
  return "warn";
}

function ytRenderSummary(summary) {
  const box = document.getElementById("yt-summary");
  if (!box) return;
  const stats = [
    ["إجمالي المرشحين", summary.total],
    ["هوية مؤكدة", summary.verified],
    ["تحقق بمعرّف القناة", summary.exact_id],
    ["رابط من موقع الناشر", summary.publisher_linked],
    ["قيد التحقق", summary.provisional],
    ["مستبعدة", summary.excluded],
    ["مصرية", summary.egyptian],
    ["إقليمية عربية", summary.regional_arabic],
    ["دولية عربية", summary.international_arabic],
  ];
  box.innerHTML = stats.map(([label, value]) => `
    <div class="yt-stat">
      <span class="yt-stat-value">${ytNumber(value)}</span>
      <span class="yt-stat-label">${ytText(label)}</span>
    </div>`).join("");
}

function ytRenderGaps(gaps) {
  const box = document.getElementById("yt-gaps");
  if (!box) return;
  if (!gaps || !gaps.length) {
    box.innerHTML = `<div class="yt-gap">لا توجد فجوات مسجلة في السجل الحالي.</div>`;
    return;
  }
  box.innerHTML = gaps.map((gap) => `
    <div class="yt-gap ${ytText(gap.severity)}">
      <code>${ytText(YT_GAP_LABELS[gap.code] || gap.code)}</code>
      ${ytText(gap.description)}
    </div>`).join("");
}

function ytRenderChannel(channel, showRank = true) {
  const score = Math.max(0, Math.min(100, Number(channel.ranking_score || 0)));
  const coverage = Number(channel.score_breakdown?.evidence_coverage ?? 1);
  const missing = channel.score_breakdown?.missing_criteria || channel.missing_criteria || [];
  const criteria = channel.score_breakdown?.criteria || {};
  const weights = channel.score_breakdown?.weights || {};
  const rank = channel.verified ? channel.verified_ranking_position : channel.ranking_position;
  const confidence = YT_CONFIDENCE_LABELS[channel.score_confidence] || channel.score_confidence || "—";
  const missingLabels = missing.map((key) => YT_CRITERION_LABELS[key] || key);
  const official = channel.official_channel_url
    ? `<a href="${ytText(channel.official_channel_url)}" target="_blank" rel="noopener">${ytText(channel.official_channel_url)}</a>`
    : "—";
  const evidence = channel.identity_evidence_url
    ? `<div class="yt-evidence">دليل الهوية: <a href="${ytText(channel.identity_evidence_url)}" target="_blank" rel="noopener">${ytText(channel.identity_evidence_url)}</a><br>${ytText(channel.identity_evidence_note || "")}</div>`
    : "";
  const criterionRows = Object.entries(criteria).map(([key, value]) => {
    const evidenceUrl = (value.evidence_urls || [])[0];
    const weight = value.weight ?? weights[key];
    return `<div class="yt-criterion">
      <div class="yt-row-head">
        <span class="yt-name">${ytText(YT_CRITERION_LABELS[key] || key)}</span>
        <span class="yt-score">${ytNumber(value.score, 1)}</span>
      </div>
      <div class="yt-meta">الوزن ${ytNumber(Number(weight) * 100)}% · الثقة ${ytText(YT_CONFIDENCE_LABELS[value.confidence] || value.confidence || "—")}</div>
      <div class="yt-meta">${ytText(value.rationale || "لا يوجد تفسير مسجل.")}</div>
      ${evidenceUrl ? `<div class="yt-meta"><a href="${ytText(evidenceUrl)}" target="_blank" rel="noopener">${ytText(evidenceUrl)}</a></div>` : ""}
    </div>`;
  }).join("");
  const breakdown = criterionRows
    ? `<details class="yt-details"><summary>تفصيل الدرجات والأدلة (${Object.keys(criteria).length}/7)</summary>${criterionRows}</details>`
    : "";
  return `<div class="yt-row">
    <div class="yt-row-head">
      <div>
        <div class="yt-name">${showRank && rank ? `#${ytNumber(rank)} · ` : ""}${ytText(channel.channel_name)}</div>
        <div class="yt-meta">${ytText(channel.organization_country || "—")} · ${ytText(channel.classification || "—")} · ${ytText(ytTierLabel(channel))}${channel.channel_id ? ` · ${ytText(channel.channel_id)}` : ""}</div>
        <div class="yt-meta">القناة الرسمية: ${official}</div>
      </div>
      <div style="text-align:left">
        <div class="yt-score">${ytNumber(score, 2)}</div>
        <div class="yt-meta">درجة /100</div>
      </div>
    </div>
    <div class="yt-bar"><span style="width:${score}%"></span></div>
    <div class="yt-meta">تغطية الأدلة ${ytNumber(coverage * 100)}% · الثقة ${ytText(confidence)}${missingLabels.length ? ` · غير مقاس: ${ytText(missingLabels.join("، "))}` : ""}${channel.research_provisional_score != null ? ` · درجة البحث المؤقتة (منفصلة): ${ytNumber(channel.research_provisional_score, 2)}` : ""}</div>
    ${evidence}
    ${breakdown}
  </div>`;
}

function ytRenderChannelList(targetId, channels, showRank = true) {
  const box = document.getElementById(targetId);
  if (!box) return;
  if (!channels || !channels.length) {
    box.innerHTML = `<div class="yt-empty">لا توجد قنوات مطابقة.</div>`;
    return;
  }
  box.innerHTML = channels.map((channel) => ytRenderChannel(channel, showRank)).join("");
}

function ytRenderPilotStatus(pilot) {
  const box = document.getElementById("yt-pilot-status");
  if (!box) return;
  if (!pilot) {
    box.innerHTML = `<h4>المسار التجريبي الحقيقي: حريق الوراق — eXtra News</h4>
      <div class="yt-empty">تعذر تحميل حالة المسار التجريبي.</div>`;
    return;
  }
  const video = pilot.video || {};
  const report = pilot.quality_report || {};
  const stages = (pilot.stages || []).map((stage) => `
    <div class="yt-stage ${ytText(stage.state || "missing")}">
      <span class="yt-stage-label">${ytText(stage.label_ar)}</span>
      <span class="yt-stage-detail">${ytText(stage.detail || "")}</span>
    </div>`).join("");
  const blockerItems = (Array.isArray(pilot.blockers_ar) && pilot.blockers_ar.length)
    ? pilot.blockers_ar
    : (pilot.blockers || []).map((item) => YT_PILOT_BLOCKER_LABELS[item] || "شرط استخدام غير مكتمل؛ راجع تفاصيل السياسة.");
  const blockers = blockerItems.length
    ? `<ul class="yt-blockers">${blockerItems.map((item) => `<li>${ytText(item)}</li>`).join("")}</ul>`
    : "";
  const synthetic = pilot.synthetic_policy_ignored
    ? `<div class="yt-meta">تم تجاهل سياسة العرض التجريبي الاصطناعية؛ لا تُعد إذنًا حقيقيًا.</div>`
    : "";
  box.innerHTML = `
    <h4>المسار التجريبي الحقيقي: حريق الوراق — eXtra News</h4>
    <p class="panel-sub">${ytText(pilot.notice_ar || "")}</p>
    <div class="yt-row">
      <div class="yt-row-head">
        <div>
          <div class="yt-name">${ytText(video.title || "—")}</div>
          <div class="yt-meta">${ytText(video.channel_name || "—")} · ${ytText(video.video_id || "")} · ${ytText(ytLabel(pilot.provenance || "", YT_METHOD_LABELS))}</div>
          <div class="yt-meta"><a href="${ytText(video.url || "#")}" target="_blank" rel="noopener">${ytText(video.url || "")}</a></div>
        </div>
        <span class="yt-badge ${ytStatusClass(pilot.status)}">${ytText(pilot.status_label_ar || pilot.status)}</span>
      </div>
      <div class="yt-meta">المقاطع: ${ytNumber(report.segment_count)} · المدة الممثلة: ${ytNumber(report.duration_represented_ms)} مللي ثانية · البدايات فقط: ${report.timestamps_available ? "نعم" : "لا"} · نهايات مُختلقة: ${ytNumber(report.missing_end_timestamps)}</div>
      <div class="yt-stages">${stages}</div>
      ${blockers}
      ${synthetic}
    </div>`;
}

function ytFormatMs(value) {
  const ms = Number(value);
  if (!Number.isFinite(ms) || ms < 0) return "—";
  const total = Math.floor(ms / 1000);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = total % 60;
  const prefix = hours ? `${String(hours).padStart(2, "0")}:` : "";
  return `${prefix}${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
}

function ytAttemptsHtml(attempts) {
  if (!Array.isArray(attempts) || !attempts.length) return "";
  return `<details class="yt-details"><summary>محاولات الاستحواذ (${attempts.length})</summary>${
    attempts.map((attempt) => `<div class="yt-meta">${ytText(ytLabel(attempt.method || "—", YT_METHOD_LABELS))} · ${ytText(ytLabel(attempt.outcome || "—", YT_ATTEMPT_OUTCOME_LABELS))} · ${ytText(ytAttemptReasonText(attempt.reason))}${attempt.retryable ? " · قابلة لإعادة المحاولة" : ""}</div>`).join("")
  }</details>`;
}

function ytRenderInspection(videoId, inspection) {
  const box = document.getElementById(`yt-inspect-${videoId}`);
  if (!box) return;
  if (!inspection) {
    box.innerHTML = `<div class="yt-empty">لم يتم العثور على نص مخزن لهذا الفيديو.</div>`;
    return;
  }
  const acquisition = inspection.acquisition || {};
  const segments = (inspection.segments || []).slice(0, 8);
  const segmentRows = segments.map((segment) => {
    const start = segment.start_ms != null ? ytFormatMs(segment.start_ms) : "بدون وقت";
    const end = segment.end_ms != null ? ytFormatMs(segment.end_ms) : "—";
    const sec = segment.start_ms != null ? Math.floor(Number(segment.start_ms) / 1000) : null;
    const cleanVid = String(videoId || "").trim();
    const safeVid = /^[A-Za-z0-9_-]{11}$/.test(cleanVid) ? cleanVid : "";
    const link = sec != null
      ? `<a href="https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}&t=${sec}s" target="_blank" rel="noopener">${ytText(start)}</a>${safeVid ? ` <button type="button" class="yt-seek-btn" data-yt-seek-video="${safeVid}" data-yt-seek-sec="${sec}" title="تشغيل من هذه اللحظة">▶</button>` : ""}`
      : ytText(start);
    return `<div class="yt-meta">[${link} – ${ytText(end)}] ${ytText(segment.segment_text || "")}</div>`;
  }).join("");
  box.innerHTML = `
    <div class="yt-row">
      <div class="yt-row-head">
        <div>
          <div class="yt-name">${ytText(inspection.title || videoId)}</div>
          <div class="yt-meta" data-provenance="${ytText(inspection.provenance || "")}">${ytText(ytLabel(inspection.provenance || "—", YT_METHOD_LABELS))} · ${ytText(inspection.transcript_language || inspection.language || "—")} · ${ytText(ytLabel(inspection.acquisition_method || acquisition.acquisition_method || "—", YT_METHOD_LABELS))}</div>
          <div class="yt-meta">المزود: ${ytText(inspection.provider || acquisition.provider || "—")} · النموذج: ${ytText(inspection.model || acquisition.model || "—")}</div>
        </div>
        <span class="yt-badge ${inspection.rag_available ? "" : "warn"}">${inspection.rag_available ? "متاح للاسترجاع" : "غير متاح للاسترجاع"}</span>
      </div>
      <div class="yt-meta">المقاطع: ${ytNumber(inspection.segment_count)} · مقاطع RAG النشطة: ${ytNumber(inspection.active_chunk_count)} · منها مضمّن: ${ytNumber(inspection.embedded_chunk_count)} · الطوابع الزمنية: ${inspection.timestamps_available ? "نعم" : "لا"}</div>
      <div class="yt-meta">الحالة: ${ytText(acquisition.status_label_ar || ytLabel(acquisition.status || "—"))} · ${ytText(ytReasonText(acquisition.status_reason))}</div>
      ${acquisition.last_error ? `<div class="yt-meta">الخطأ: ${ytText(ytReasonText(acquisition.last_error))}</div>` : ""}
      ${acquisition.audio_retained ? `<div class="yt-meta">الصوت محفوظ على الخادم لإعادة المحاولة.</div>` : ""}
      ${segmentRows ? `<div class="yt-meta"><strong>أول ${segments.length} مقاطع:</strong></div>${segmentRows}` : ""}
      ${ytAttemptsHtml(acquisition.attempts)}
    </div>`;
  box.style.display = "";
}

async function ytInspectTranscript(videoId) {
  const box = document.getElementById(`yt-inspect-${videoId}`);
  if (box) {
    box.style.display = "";
    box.innerHTML = `<div class="yt-empty">جارٍ تحميل النص المخزن…</div>`;
  }
  try {
    const response = await fetch(`/api/youtube/acquisition/${encodeURIComponent(videoId)}/transcript`);
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.detail || `تعذر تحميل النص (رمز الحالة ${response.status}).`);
    }
    ytRenderInspection(videoId, await response.json());
  } catch (error) {
    if (box) box.innerHTML = `<div class="yt-empty">${ytText(error.message || "تعذر تحميل النص.")}</div>`;
  }
}

async function ytAcquireTranscript(videoId, button) {
  if (button) {
    button.disabled = true;
    button.textContent = "جارٍ الاستحواذ…";
  }
  const box = document.getElementById(`yt-inspect-${videoId}`);
  if (box) {
    box.style.display = "";
    box.innerHTML = `<div class="yt-empty">جارٍ تنفيذ سلسلة الاستحواذ العامة (نص الناشر ← ترجمة يوتيوب ← واجهة النص ← صوت وتفريغ عبر Cohere)…</div>`;
  }
  try {
    const response = await fetch(`/api/youtube/acquisition/${encodeURIComponent(videoId)}/acquire?allow_cohere=true`, {
      method: "POST",
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(payload.detail || `تعذر تنفيذ الاستحواذ (رمز الحالة ${response.status}).`);
    if (box) {
      const attempts = (payload.attempts || [])
        .map((attempt) => `${ytLabel(attempt.method, YT_METHOD_LABELS)}: ${ytLabel(attempt.outcome, YT_ATTEMPT_OUTCOME_LABELS)} — ${ytAttemptReasonText(attempt.reason)}`)
        .join("\n");
      box.innerHTML = `<div class="yt-row">
        <div class="yt-row-head">
          <div>
            <div class="yt-name">${ytText(payload.status_label_ar || ytLabel(payload.status))}</div>
            <div class="yt-meta">${ytText(ytLabel(payload.method, YT_METHOD_LABELS))} · ${ytText(payload.provider || "—")} · ${ytText(payload.model || "—")}</div>
          </div>
          <span class="yt-badge ${payload.rag_available ? "" : "warn"}">${payload.rag_available ? "مفهرس للاسترجاع" : "غير مفهرس"}</span>
        </div>
        <div class="yt-meta">المقاطع: ${ytNumber(payload.segment_count)} · مقاطع الاسترجاع: ${ytNumber(payload.chunks_indexed)} · المضمّنة: ${ytNumber(payload.embedded_chunks)} · المصدر: ${ytNumber(payload.source_document_id)}</div>
        ${payload.error ? `<div class="yt-meta">الخطأ: ${ytText(ytReasonText(payload.error))}</div>` : ""}
        ${attempts ? `<div class="yt-meta" style="white-space:pre-wrap">${ytText(attempts)}</div>` : ""}
      </div>`;
    }
    await ytInspectTranscript(videoId);
    loadYoutubeRegistry();
  } catch (error) {
    if (box) box.innerHTML = `<div class="yt-empty">${ytText(error.message || "تعذر تنفيذ الاستحواذ.")}</div>`;
  } finally {
    if (button) {
      button.disabled = false;
      button.textContent = "إعادة تشغيل الاستحواذ";
    }
  }
}

function ytRenderPolicies(policies) {
  const box = document.getElementById("yt-policies-list");
  if (!box) return;
  if (!policies || !policies.length) {
    box.innerHTML = `<div class="yt-empty">لا توجد سياسات مصادر مسجلة. لا يُعد غياب السياسة إذنًا بإعادة استخدام النصوص.</div>`;
    return;
  }
  box.innerHTML = policies.map((policy) => `
    <div class="yt-row">
      <div class="yt-row-head">
        <div>
          <div class="yt-name">${ytText(policy.policy_reference)}</div>
          <div class="yt-meta">${ytText(policy.channel_name)} · ${ytText(policy.policy_scope)} · ${ytText(policy.authorization_basis)}</div>
        </div>
        <span class="yt-badge ${policy.is_active ? "" : "warn"}">${ytText(policy.status)}${policy.is_active ? " · نشطة" : ""}</span>
      </div>
      <div class="yt-meta">${ytText(policy.notes || "")}</div>
      ${policy.evidence_url ? `<div class="yt-meta">الدليل: <a href="${ytText(policy.evidence_url)}" target="_blank" rel="noopener">${ytText(policy.evidence_url)}</a></div>` : ""}
      ${policy.expires_at ? `<div class="yt-meta">ينتهي: ${ytText(policy.expires_at)}</div>` : ""}
    </div>`).join("");
}

const YT_STATUS_LABELS = {
  metadata_only: "بيانات وصفية فقط",
  transcript_available: "نص متاح",
  transcription_required: "يحتاج تفريغًا صوتيًا",
  awaiting_media_permission: "بانتظار إذن الوسائط",
  awaiting_processing_approval: "بانتظار اعتماد المعالجة",
  awaiting_usage_review: "بانتظار مراجعة الاستخدام",
  ready_for_rag: "جاهز للاسترجاع",
  indexed: "مفهرس وقابل للاسترجاع",
  rejected: "مرفوض بعد فحص الجودة",
  registered: "مرشح مسجل",
  skipped: "مستبعد",
  failed: "فشل",
  pending: "بانتظار الموافقة",
  approved: "تمت الموافقة",
  processing: "قيد المعالجة",
  completed: "مكتمل",
  declined: "مرفوض",
  expired: "منتهي الصلاحية",
  discovering: "قيد الاكتشاف",
  running: "قيد التشغيل",
  queued: "في قائمة الانتظار",
  downloading: "قيد تنزيل الصوت",
  transcribing: "قيد التفريغ الصوتي",
  captions_pending: "بانتظار الترجمة",
  audio_pending: "بانتظار الصوت",
  transcript_acquired: "اكتمل استخراج النص",
  public_audio_acquired: "اكتمل الحصول على الصوت العام",
};

const YT_METHOD_LABELS = {
  youtube_caption: "ترجمة يوتيوب",
  publisher_transcript: "نص الناشر",
  youtube_public_transcript_ui: "واجهة النص العامة",
  public_youtube_transcript_ui: "نص من واجهة يوتيوب العامة",
  youtube_auto_caption: "ترجمة يوتيوب التلقائية",
  youtube_manual_caption: "ترجمة يوتيوب اليدوية",
  cohere: "تفريغ صوتي عبر Cohere",
  local_whisper: "تفريغ صوتي محلي (Whisper)",
  asr_local_whisper: "تفريغ صوتي محلي (Whisper)",
  asr_from_public_audio: "تفريغ صوتي",
  validation: "فحص جودة النص",
  metadata_only: "بيانات وصفية فقط",
};

const YT_REASON_LABELS = {
  public_transcript_indexed: "فُهرس النص العام وأُتيح للاسترجاع.",
  cohere_transcription_disabled: "تفريغ الصوت عبر Cohere غير مفعّل في الإعدادات الحالية.",
  "acquired transcript is neither Arabic nor English": "النص المستخرج ليس بالعربية أو الإنجليزية، لذلك لم يُفهرس.",
  "acquired transcript contains no usable speech": "النص المستخرج لا يحتوي كلامًا صالحًا للاستخدام.",
  "Cohere returned no transcript text": "لم تُعد خدمة Cohere أي نص قابل للاستخدام.",
  max_acquisitions: "تجاوز الحد الأقصى للاستحواذ في هذه الدورة.",
  cooldown: "لم يحن موعد إعادة المحاولة بعد.",
  below_min_relevance: "درجة الصلة أقل من الحد المطلوب للاستحواذ.",
  reused_active_transcript: "أُعيد استخدام نص مفهرس سابقًا.",
};

const YT_RUN_MODE_LABELS = {
  incremental: "تحديث تزايدي",
  historical: "استكمال تاريخي",
  manual: "تشغيل يدوي",
};

const YT_RUN_STATUS_LABELS = {
  discovering: "قيد الاكتشاف",
  running: "قيد التشغيل",
  completed: "مكتملة",
  failed: "فاشلة",
  pending: "بالانتظار",
  interrupted: "غير مكتملة",
};

const YT_ATTEMPT_OUTCOME_LABELS = {
  succeeded: "نجحت",
  failed: "فشلت",
  skipped: "تخطّيت",
};

const YT_PILOT_BLOCKER_LABELS = {
  "no genuinely reviewed, active eXtra News source policy or document permission applies": "لا توجد سياسة حقوق نشطة ومراجعة فعليًا لقناة eXtra News، ولا إذن مستندي ساري.",
  "authorization_status must be 'authorized' with revoked_at NULL": "يجب أن تكون حالة الإذن «مُصرحًا به» دون سجل إلغاء.",
  "grant_reference, granted_by, authorization_basis, license_reference, retention_policy are required": "يلزم استكمال مرجع الإذن والجهة المانحة وأساس التصريح ومرجع الترخيص وسياسة الاحتفاظ.",
  "reviewed_by and reviewed_at must identify a real reviewer": "يلزم تحديد مراجع فعلي وتاريخ مراجعة موثق.",
  "authorization_evidence_url must be an HTTPS evidence URL": "يلزم رابط دليل HTTPS يوثق الإذن.",
  "allowed_operations must include retain, embed, retrieve, display, aggregate": "يجب أن يشمل الإذن عمليات الاحتفاظ والتضمين والاسترجاع والعرض والتجميع.",
  "expiry and retention dates must be in the future": "يجب أن يكون تاريخا الانتهاء والاحتفاظ في المستقبل.",
  "authorized transcript is not ingested or indexed in production RAG": "النص المصرح به لم يُدخل أو يُفهرس في بيئة الإنتاج.",
};

function ytLabel(value, labels = YT_STATUS_LABELS) {
  const key = String(value || "").trim();
  if (!key) return "غير محدد";
  if (labels[key]) return labels[key];
  if (!/[A-Za-z0-9]/.test(key)) return key;
  if (/[\u0600-\u06FF]/.test(key)) return key;
  return "غير مصنف";
}

function ytReasonText(value) {
  const raw = String(value || "").trim();
  if (!raw) return "";
  if (YT_REASON_LABELS[raw]) return YT_REASON_LABELS[raw];
  const degenerate = raw.match(/^acquired transcript is degenerate: '(.+)' repeated (\d+) times$/);
  if (degenerate) {
    return `النص المستخرج غير صالح: تكرار «${degenerate[1]}» ${degenerate[2]} مرة.`;
  }
  if (/[\u0600-\u06FF]/.test(raw)) return raw;
  return "تعذر إكمال المعالجة لسبب فني غير مصنف.";
}

function ytRunTitle(runId) {
  const raw = String(runId || "");
  if (raw.startsWith("scheduled__")) {
    const started = new Date(raw.slice("scheduled__".length));
    if (!Number.isNaN(started.getTime())) {
      return `دورة مجدولة · ${started.toLocaleString("ar-EG", { dateStyle: "medium", timeStyle: "short" })}`;
    }
    return "دورة مجدولة";
  }
  if (raw.startsWith("manual")) return "دورة يدوية";
  return "دورة اكتشاف";
}

function ytAttemptReasonText(value) {
  const raw = String(value || "").trim();
  if (!raw) return "—";
  if (YT_REASON_LABELS[raw]) return YT_REASON_LABELS[raw];
  if (raw === "transcript_acquired") return "اكتمل استخراج النص.";
  if (raw === "public_audio_acquired") return "اكتمل الحصول على الصوت العام.";
  if (/TranscriptsDisabled|Subtitles are disabled/i.test(raw)) return "الترجمة غير متاحة أو معطلة لهذا الفيديو.";
  if (/public watch page exposes no transcript/i.test(raw)) return "صفحة الفيديو لا تعرض نصًا أو ترجمة متاحة.";
  if (/publisher transcript is not configured/i.test(raw)) return "نص الناشر غير مهيأ لهذا الفيديو.";
  if (/ConnectionError|RemoteDisconnected|timed out|Timeout/i.test(raw)) return "تعذر الاتصال بمصدر النص مؤقتًا.";
  const degenerate = raw.match(/acquired transcript is degenerate: '(.+)' repeated (\d+) times/);
  if (degenerate) return `النص المستخرج غير صالح: تكرار «${degenerate[1]}» ${degenerate[2]} مرة.`;
  if (/[\u0600-\u06FF]/.test(raw)) return raw;
  return "تعذر إكمال المحاولة لسبب فني غير مصنف.";
}

function ytDateText(value) {
  if (!value) return "غير متاح";
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? String(value) : parsed.toLocaleString("ar-EG", {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

function ytRenderFunnel(funnel) {
  const box = document.getElementById("yt-funnel");
  if (!box) return;
  const stages = [
    {
      label: "مرشح مكتشف",
      value: funnel.candidates,
      help: "فيديو ظهر في البحث أو الاكتشاف المجدول، ولم يُفحص نصه بعد.",
    },
    {
      label: "سجل استحواذ",
      value: funnel.acquisition_records,
      help: "فيديو خُصص له سجل لمتابعة الترجمة أو الصوت وحالة المعالجة.",
    },
    {
      label: "نص مستخرج",
      value: funnel.transcripts_acquired,
      help: "اكتمل الحصول على النص من ترجمة أو تفريغ صوتي.",
    },
    {
      label: "نص مفهرس",
      value: funnel.indexed,
      help: "قُسم النص إلى أجزاء وفُهرس في قاعدة البيانات.",
    },
    {
      label: "قابل للاسترجاع",
      value: funnel.retrievable,
      help: "توجد أجزاء نشطة مضمّنة يستطيع المساعد الاستشهاد بها.",
    },
  ];
  box.innerHTML = stages.map((stage, index) => `
    <div class="yt-funnel-step" title="${ytText(stage.help)}">
      <span class="yt-funnel-index">${ytNumber(index + 1)}</span>
      <span class="yt-funnel-value">${ytNumber(stage.value)}</span>
      <span class="yt-funnel-label">${ytText(stage.label)}</span>
      <small>${ytText(stage.help)}</small>
    </div>`).join("");
}

function ytRenderTranscriptStats(transcripts) {
  const box = document.getElementById("yt-transcript-stats");
  if (!box) return;
  const stats = [
    ["النصوص النشطة", transcripts.active],
    ["ترجمات يوتيوب", transcripts.captions],
    ["التفريغات الصوتية", transcripts.audio_asr],
    ["الطوابع الزمنية", transcripts.with_timestamps],
    ["الأجزاء النشطة", transcripts.active_chunks],
    ["الأجزاء المضمّنة", transcripts.embedded_chunks],
  ];
  box.innerHTML = stats.map(([label, value]) => `
    <div class="yt-stat">
      <span class="yt-stat-value">${ytNumber(value)}</span>
      <span class="yt-stat-label">${ytText(label)}</span>
    </div>`).join("");
}

function ytRenderTopChannels(channels) {
  const box = document.getElementById("yt-top-channels");
  if (!box) return;
  if (!channels || !channels.length) {
    box.innerHTML = `<div class="yt-empty">لا توجد قنوات مسجلة بعد.</div>`;
    return;
  }
  box.innerHTML = channels.map((channel) => `
    <div class="yt-row yt-channel-row">
      <div class="yt-row-head">
        <div>
          <div class="yt-name">${ytText(channel.channel_name)}</div>
          <div class="yt-meta">إجمالي السجلات: ${ytNumber(channel.total)} · نصوص مستخرجة: ${ytNumber(channel.transcripts)} · مفهرسة: ${ytNumber(channel.indexed)}</div>
        </div>
        <span class="yt-badge ${Number(channel.indexed) > 0 ? "" : "warn"}">${Number(channel.indexed) > 0 ? "قابلة للاسترجاع" : "بدون فهرسة"}</span>
      </div>
      <div class="yt-meta">آخر تحديث: ${ytText(ytDateText(channel.last_seen_at))}</div>
    </div>`).join("");
}

function ytRenderNotices(notices) {
  const box = document.getElementById("yt-notices");
  if (!box) return;
  if (!Array.isArray(notices) || !notices.length) {
    box.innerHTML = "";
    return;
  }
  box.innerHTML = notices.map((notice) => `<div class="yt-gap">${ytText(notice)}</div>`).join("");
}

function ytVideoStages(video) {
  const stages = [
    { key: "record", label: "سجل", done: true },
    { key: "transcript", label: "نص", done: Boolean(video.transcript_acquired) },
    { key: "indexed", label: "فهرسة", done: Boolean(video.transcript_indexed || video.rag_indexed) },
    { key: "retrievable", label: "استرجاع", done: Boolean(video.rag_indexed) },
  ];
  return `<span class="yt-stage-chips">${stages.map((stage) => `
    <span class="yt-chip ${stage.done ? "done" : "todo"}">${ytText(stage.label)}</span>`).join("")}</span>`;
}

function ytSafeVideoId(value) {
  const clean = String(value || "").trim();
  return /^[A-Za-z0-9_-]{11}$/.test(clean) ? clean : "";
}

function ytIsShortVideo(video) {
  if (!video) return false;
  if (String(video.video_type || "").toLowerCase() === "short") return true;
  const url = String(video.video_url || video.canonical_url || "").toLowerCase();
  if (url.includes("/shorts/")) return true;
  const dur = Number(video.duration_seconds);
  return Number.isFinite(dur) && dur > 0 && dur <= 75;
}

function ytMountInlinePlayer(box, videoId, startSec = 0) {
  const safeVid = ytSafeVideoId(videoId);
  if (!box || !safeVid) return;
  const isShort = box.dataset.ytVtype === "short";
  box.dataset.loaded = "1";
  box.classList.add("is-playing");
  if (isShort) {
    box.style.aspectRatio = "9 / 14";
    box.style.maxHeight = "380px";
  } else {
    box.style.aspectRatio = "16 / 9";
  }
  const startParam = Number.isFinite(Number(startSec)) && Number(startSec) > 0
    ? `&start=${Math.floor(Number(startSec))}`
    : "";
  box.innerHTML = `<iframe src="https://www.youtube.com/embed/${encodeURIComponent(safeVid)}?autoplay=1${startParam}" title="YouTube Video" class="yt-embed-frame" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>`;
}

function ytVideoMatches(video, query, status, videoType = "") {
  if (status === "indexed" && !video.rag_indexed) return false;
  if (status === "transcript" && !video.transcript_acquired) return false;
  if (status === "metadata" && video.transcript_acquired) return false;
  if (status === "rejected" && video.status !== "rejected") return false;
  if (videoType === "short" && !ytIsShortVideo(video)) return false;
  if (videoType === "video" && ytIsShortVideo(video)) return false;
  if (!query) return true;
  const haystack = `${video.title || ""} ${video.channel_name || ""} ${video.video_id || ""}`.toLowerCase();
  return haystack.includes(query.toLowerCase());
}

function ytRenderVideos(videos) {
  const box = document.getElementById("yt-video-list");
  if (!box) return;
  const query = (document.getElementById("yt-video-search") || {}).value || "";
  const status = (document.getElementById("yt-video-status") || {}).value || "";
  const videoType = (document.getElementById("yt-video-type") || {}).value || "";
  const filtered = (videos || []).filter((video) => ytVideoMatches(video, query, status, videoType));
  const count = document.getElementById("yt-video-count");
  if (count) count.textContent = `عدد النتائج: ${ytNumber(filtered.length)} من ${ytNumber((videos || []).length)}`;
  if (!filtered.length) {
    box.innerHTML = `<div class="yt-empty">لا توجد فيديوهات مطابقة للتصفية الحالية.</div>`;
    return;
  }
  box.innerHTML = filtered.map((video) => {
    const videoId = String(video.video_id || "");
    const safeVid = ytSafeVideoId(videoId);
    const isShort = ytIsShortVideo(video);
    const method = ytLabel(video.acquisition_method, YT_METHOD_LABELS);
    const statusText = video.status_label_ar || ytLabel(video.status);
    const watchUrl = safeVid
      ? (isShort ? `https://www.youtube.com/shorts/${safeVid}` : `https://www.youtube.com/watch?v=${safeVid}`)
      : "";
    const thumbHtml = safeVid
      ? `<div class="yt-thumb-box" id="yt-player-${safeVid}" data-yt-play="${safeVid}" data-yt-vtype="${isShort ? "short" : "video"}" role="button" tabindex="0" title="اضغط لتشغيل الفيديو داخل الصفحة">
          <img src="https://i.ytimg.com/vi/${safeVid}/hqdefault.jpg" alt="${ytText(video.title || safeVid)}" loading="lazy" />
          <span class="yt-play-overlay" aria-hidden="true"><span class="yt-play-btn">▶</span></span>
          <span class="yt-type-badge ${isShort ? "yt-type-short" : "yt-type-long"}">${isShort ? "▶ شورتس" : "📺 فيديو"}</span>
        </div>`
      : "";
    return `<div class="yt-row yt-video-row yt-video-card">
      ${thumbHtml}
      <div class="yt-row-head">
        <div>
          <div class="yt-name">${ytText(video.title || videoId)}</div>
          <div class="yt-meta">${ytText(video.channel_name || "قناة غير محددة")} · ${ytText(ytDateText(video.published_at))} · <bdi dir="ltr">${ytText(videoId)}</bdi></div>
          <div class="yt-meta">طريقة النص: ${ytText(method)}</div>
        </div>
        <span class="yt-badge ${ytStatusClass(video.status)}">${ytText(statusText)}</span>
      </div>
      <div class="yt-row-foot">
        ${ytVideoStages(video)}
        <div class="yt-video-actions">
          <button type="button" class="fbtn" data-yt-inspect="${ytText(videoId)}">فحص النص المخزن</button>
          ${watchUrl ? `<a class="yt-open-link" href="${watchUrl}" target="_blank" rel="noopener noreferrer">يوتيوب ↗</a>` : ""}
        </div>
      </div>
      ${video.status_reason ? `<div class="yt-meta">${ytText(ytReasonText(video.status_reason))}</div>` : ""}
      <div class="yt-inspect" id="yt-inspect-${ytText(videoId)}" style="display:none"></div>
    </div>`;
  }).join("");
}

function ytRenderRuns(runs) {
  const box = document.getElementById("yt-runs-list");
  if (!box) return;
  if (!runs || !runs.length) {
    box.innerHTML = `<div class="yt-empty">لا توجد دورات اكتشاف مسجلة بعد.</div>`;
    return;
  }
  box.innerHTML = runs.map((run) => {
    const runStatus = run.display_status || run.status;
    return `
    <div class="yt-row">
      <div class="yt-row-head">
        <div>
          <div class="yt-name">${ytText(ytRunTitle(run.run_id))}</div>
          <div class="yt-meta">${ytText(ytLabel(run.mode || "—", YT_RUN_MODE_LABELS))} · ${ytText(ytDateText(run.started_at))} · انتهت: ${ytText(ytDateText(run.finished_at))}</div>
          <div class="yt-meta">كلمات مفتاحية: ${ytNumber(run.keywords_selected)} · طلبات واجهة يوتيوب: ${ytNumber(run.api_requests)} · مرشحون: ${ytNumber(run.candidates_found)} · مسجلون: ${ytNumber(run.candidates_registered)}</div>
          <div class="yt-meta">استحواذ: ${ytNumber(run.acquisitions_attempted)} · مفهرس: ${ytNumber(run.acquisitions_indexed)} · معاد استخدامه: ${ytNumber(run.acquisitions_reused)} · فاشل: ${ytNumber(run.acquisitions_failed)}</div>
        </div>
        <span class="yt-badge ${runStatus === "completed" ? "" : runStatus === "interrupted" ? "bad" : "warn"}">${ytText(ytLabel(runStatus, YT_RUN_STATUS_LABELS))}</span>
      </div>
      ${run.stale ? `<div class="yt-meta">لم تُسجل نهاية لهذه الدورة؛ عُرضت كغير مكتملة. راجع سجلات Airflow قبل إعادة تشغيلها.</div>` : ""}
      ${run.errors && run.errors.length ? `<div class="yt-meta">سُجلت أخطاء فنية في هذه الدورة، ويمكن مراجعتها في سجلات التشغيل.</div>` : ""}
    </div>`;
  }).join("");
}

function ytRenderApprovals(approvals) {
  const box = document.getElementById("yt-approvals-list");
  if (!box) return;
  if (!approvals || !approvals.length) {
    box.innerHTML = `<div class="yt-empty">لا توجد طلبات موافقة مسجلة بعد.</div>`;
    return;
  }
  box.innerHTML = approvals.map((approval) => {
    const windowLabel = approval.date_window && approval.date_window.label_ar
      ? approval.date_window.label_ar
      : "كل الأوقات";
    const approvalStatus = approval.display_status || approval.status;
    return `<div class="yt-row">
      <div class="yt-row-head">
        <div>
          <div class="yt-name">${ytText(String(approval.question || "").slice(0, 110))}</div>
          <div class="yt-meta">أُنشئ: ${ytText(ytDateText(approval.created_at))} · النافذة: ${ytText(windowLabel)}</div>
          ${approval.expired ? `<div class="yt-meta">انتهت صلاحية طلب الموافقة دون قرار؛ لم يبدأ أي بحث أو تنزيل.</div>` : ""}
          ${approval.error ? `<div class="yt-meta">الخطأ: ${ytText(ytReasonText(String(approval.error).slice(0, 240)))}</div>` : ""}
        </div>
        <span class="yt-badge ${approvalStatus === "completed" ? "" : approvalStatus === "failed" || approvalStatus === "declined" || approvalStatus === "expired" ? "bad" : "warn"}">${ytText(ytLabel(approvalStatus))}</span>
      </div>
    </div>`;
  }).join("");
}

function ytRenderCandidates(candidates) {
  const box = document.getElementById("yt-candidates-list");
  if (!box) return;
  if (!candidates || !candidates.length) {
    box.innerHTML = `<div class="yt-empty">لا توجد فيديوهات مرشحة حديثة.</div>`;
    return;
  }
  box.innerHTML = candidates.map((candidate) => `
    <div class="yt-row">
      <div class="yt-row-head">
        <div>
          <div class="yt-name">${ytText(candidate.title || candidate.video_id)}</div>
          <div class="yt-meta">${ytText(candidate.channel_title || "قناة غير محددة")} · ${ytText(ytDateText(candidate.published_at))} · درجة الصلة: ${ytNumber(candidate.relevance_score, 2)}</div>
        </div>
        <span class="yt-badge ${ytStatusClass(candidate.status)}">${ytText(ytLabel(candidate.status))}</span>
      </div>
      ${candidate.status_reason ? `<div class="yt-meta">${ytText(ytReasonText(candidate.status_reason))}</div>` : ""}
    </div>`).join("");
}

function switchYoutubeView(view) {
  document.querySelectorAll(".yt-view-btn").forEach((button) => {
    const isActive = button.dataset.ytView === view;
    button.classList.toggle("active", isActive);
    button.setAttribute("aria-selected", isActive ? "true" : "false");
  });
  document.querySelectorAll(".yt-view").forEach((section) => {
    section.classList.toggle("hidden", section.id !== `yt-view-${view}`);
  });
}

async function loadYoutubeRegistry() {
  const meta = document.getElementById("yt-registry-meta");
  try {
    const [overviewRes, acquisitionRes, summaryRes, registryRes, verifiedRes, policyRes, pilotRes] = await Promise.all([
      fetch("/api/youtube/overview"),
      fetch("/api/youtube/acquisition?limit=200"),
      fetch("/api/youtube/acquisition/summary"),
      fetch("/api/youtube/registry?limit=200"),
      fetch("/api/youtube/registry?verified_only=true&limit=200"),
      fetch("/api/youtube/registry/policies"),
      fetch("/api/youtube/pilot-status").catch(() => null),
    ]);
    if (!overviewRes.ok || !acquisitionRes.ok || !summaryRes.ok || !registryRes.ok || !verifiedRes.ok || !policyRes.ok) {
      throw new Error("تعذر تحميل بيانات مركز عمليات يوتيوب.");
    }
    const overview = await overviewRes.json();
    const acquisition = await acquisitionRes.json();
    const summary = await summaryRes.json();
    const registry = await registryRes.json();
    const verified = await verifiedRes.json();
    const policies = await policyRes.json();
    const pilot = pilotRes && pilotRes.ok ? await pilotRes.json() : null;

    ytRenderFunnel(overview.funnel || {});
    ytRenderTranscriptStats(overview.transcripts || {});
    ytRenderTopChannels(overview.top_channels || []);
    ytRenderNotices(overview.notices || []);
    window.__ytVideos = acquisition.videos || [];
    ytRenderVideos(window.__ytVideos);
    ytRenderRuns(overview.recent_runs || []);
    ytRenderApprovals(overview.recent_approvals || []);
    ytRenderCandidates(overview.recent_candidates || []);
    ytRenderPilotStatus(pilot);
    ytRenderSummary(registry.summary || {});
    ytRenderGaps(registry.gaps?.gaps || []);
    ytRenderChannelList("yt-verified-list", verified.channels || [], true);
    ytRenderChannelList(
      "yt-provisional-list",
      (registry.channels || []).filter((channel) => !channel.verified).slice(0, 12),
      true,
    );
    ytRenderPolicies(policies.policies || []);
    if (meta) {
      const funnel = overview.funnel || {};
      meta.textContent = `آخر تحديث: ${ytDateText(overview.generated_at)} · ${ytNumber(funnel.candidates)} مرشحًا مكتشفًا · ${ytNumber(funnel.acquisition_records)} سجل استحواذ · ${ytNumber(funnel.retrievable)} نصًا قابلًا للاسترجاع.`;
    }
  } catch (error) {
    if (meta) meta.textContent = error.message || "تعذر تحميل بيانات يوتيوب.";
    const box = document.getElementById("yt-video-list");
    if (box) box.innerHTML = `<div class="yt-empty">${ytText(error.message || "تعذر تحميل البيانات.")}</div>`;
  }
}

// --- Wire Up Events ---
document.addEventListener("DOMContentLoaded", () => {
  initThemeControls();
  initEgyptMap();
  loadOverview();
  loadGovernorates();
  loadHighImpact("all");
  loadIssues();
  loadEvents();
  loadEntities();
  loadClusters();
  loadAllArticles();
  initPersonalFeed();

  const motionBtn = document.getElementById("btn-toggle-motion");
  if (motionBtn) {
    const syncMotionLabel = () => {
      motionBtn.textContent = reducedMotion ? "تشغيل الحركة" : "إيقاف الحركة";
      motionBtn.setAttribute("aria-pressed", reducedMotion ? "true" : "false");
    };
    syncMotionLabel();
    motionBtn.addEventListener("click", () => {
      reducedMotion = !reducedMotion;
      syncMotionLabel();
    });
  }

  const menuBtn = document.getElementById("mobile-menu-btn");
  const topNav = document.getElementById("top-nav");
  if (menuBtn && topNav) {
    menuBtn.addEventListener("click", () => {
      const open = topNav.classList.toggle("open");
      menuBtn.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  const govSel = document.getElementById("gov-mobile-select");
  if (govSel) {
    govSel.addEventListener("change", (e) => {
      if (e.target.value) selectGovernorate(e.target.value);
    });
  }

function openRagChat() {
  const panel = document.getElementById("rag-chat-panel");
  if (!panel) return;
  panel.classList.remove("hidden");
  gsap.fromTo(panel, { y: 24, opacity: 0 }, { y: 0, opacity: 1, duration: 0.28, ease: "power2.out" });
  const inp = document.getElementById("rag-input");
  if (inp) inp.focus();
}

function closeRagChat() {
  const panel = document.getElementById("rag-chat-panel");
  if (panel) panel.classList.add("hidden");
}

function getSelectedRagSourceTypes() {
  const selected = (document.getElementById("rag-source-filter") || {}).value || "";
  return selected === "newspaper" || selected === "youtube" ? [selected] : null;
}

async function startNewRagConversation() {
  const button = document.getElementById("rag-new-conversation-btn");
  if (button) button.disabled = true;
  try {
    const state = await createRagConversation();
    ragConversationReady = Promise.resolve(state);
    ragChatHistory = [];
    if (typeof resetRagApprovalTracking === "function") resetRagApprovalTracking();
    const messages = document.getElementById("rag-messages");
    if (messages) {
      messages.innerHTML = '<div class="rag-msg rag-msg-bot"><div class="rag-bubble">بدأت محادثة جديدة. يمكنك طرح أربعة أسئلة.</div></div>';
    }
  } catch (error) {
    appendRagMessage("bot", error.message || "تعذر بدء محادثة جديدة.");
  } finally {
    if (button) button.disabled = false;
  }
}

function escapeRagCitationHtml(value) {
  return String(value == null ? "" : value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[character]);
}

function formatRagCitationDate(value) {
  if (!value) return "تاريخ النشر غير متاح";
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? String(value) : parsed.toLocaleDateString("ar-EG");
}

function formatVideoTimestamp(startMs) {
  const numeric = Number(startMs);
  if (!Number.isFinite(numeric) || numeric < 0) return "";
  const totalSeconds = Math.floor(numeric / 1000);
  const seconds = String(totalSeconds % 60).padStart(2, "0");
  const minutes = Math.floor(totalSeconds / 60);
  if (minutes >= 60) {
    return `${Math.floor(minutes / 60)}:${String(minutes % 60).padStart(2, "0")}:${seconds}`;
  }
  return `${minutes}:${seconds}`;
}

function youtubeTranscriptCitationUrl(source) {
  const original = String(source.canonical_url || source.timestamp_url || "");
  try {
    const url = new URL(original);
    if (url.protocol !== "https:" || !["youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"].includes(url.hostname)) return "#";
    if (source.evidence_start_ms != null) {
      const startMs = Number(source.evidence_start_ms);
      if (Number.isFinite(startMs) && startMs >= 0) url.searchParams.set("t", String(Math.floor(startMs / 1000)));
    }
    return url.toString();
  } catch (_invalidCitationUrl) {
    return "#";
  }
}

function safeNewspaperCitationUrl(value) {
  try {
    const url = new URL(String(value || ""));
    return url.protocol === "http:" || url.protocol === "https:" ? url.toString() : "#";
  } catch (_invalidCitationUrl) {
    return "#";
  }
}

function renderYoutubeTranscriptCitation(source, index) {
  const provenance = source.transcript_provenance || "unavailable";
  const provenanceLabels = {
    public_youtube_transcript_ui: "نص يوتيوب العام",
    youtube_public_transcript_ui: "نص يوتيوب العام",
    youtube_auto_caption: "ترجمة يوتيوب التلقائية",
    youtube_manual_caption: "ترجمة يوتيوب اليدوية",
    publisher_transcript: "نص الناشر",
    publisher_public_transcript: "نص الناشر العام",
    asr_from_public_audio: "تفريغ صوتي (Cohere)",
    asr_local_whisper: "تفريغ صوتي محلي (Whisper)",
    asr_from_authorized_audio: "تفريغ صوتي مصرّح به",
  };
  const label = provenanceLabels[provenance] || "نص يوتيوب";
  const srcUrl = String(source.video_url || source.canonical_url || "").toLowerCase();
  const isShort = String(source.video_type || "").toLowerCase() === "short" || srcUrl.includes("/shorts/");
  const formatBadge = `<span class="rag-yt-format-badge ${isShort ? "is-short" : "is-video"}">${isShort ? "▶ شورتس" : "📺 فيديو"}</span>`;
  const timestamp = source.evidence_start_ms == null ? "" : formatVideoTimestamp(source.evidence_start_ms);
  const quote = source.supporting_quote
    ? `<span class="rag-source-quote">&quot;${escapeRagCitationHtml(source.supporting_quote)}&quot;</span>`
    : "";
  return `<a class="rag-source-item rag-youtube-citation" href="${escapeRagCitationHtml(youtubeTranscriptCitationUrl(source))}" target="_blank" rel="noopener noreferrer">
    <span class="rag-youtube-label">[${escapeRagCitationHtml(source.ref_index || index + 1)}] ${label} ${formatBadge}</span>
    <strong class="rag-source-video-title">${escapeRagCitationHtml(source.title || "فيديو يوتيوب")}</strong>
    <span class="rag-source-metadata">
      <span>القناة: ${escapeRagCitationHtml(source.source_name || "يوتيوب")}</span>
      <span>تاريخ النشر: ${escapeRagCitationHtml(formatRagCitationDate(source.published_at))}</span>
      <span>اللغة: ${escapeRagCitationHtml(source.transcript_language || "غير متاحة")}</span>
      <span>مصدر النص: <span data-provenance="${escapeRagCitationHtml(provenance)}">${escapeRagCitationHtml(label)}</span></span>
      ${timestamp ? `<span>توقيت المقطع: ${escapeRagCitationHtml(timestamp)}</span>` : ""}
    </span>${quote}
  </a>`;
}

function renderRagSourcesHtml(sources) {
  if (!Array.isArray(sources) || !sources.length) return "";
  const citations = sources.map((source, index) => {
    if (source.source_type === "youtube") return renderYoutubeTranscriptCitation(source, index);
    const details = [
      source.source_name || "المصدر",
      formatRagCitationDate(source.published_at),
      source.governorate || "",
      source.tone && source.tone !== "غير محدد" ? source.tone : "",
    ].filter(Boolean).map(escapeRagCitationHtml).join(" • ");
    const quote = source.supporting_quote
      ? `<div class="rag-source-quote">&quot;${escapeRagCitationHtml(source.supporting_quote)}&quot;</div>`
      : "";
    return `<a class="rag-source-item rag-newspaper-citation" href="${escapeRagCitationHtml(safeNewspaperCitationUrl(source.canonical_url))}" target="_blank" rel="noopener noreferrer">
      <span><strong>[${escapeRagCitationHtml(source.ref_index || index + 1)}] ${details}:</strong> ${escapeRagCitationHtml(String(source.title || "").slice(0, 58))}...</span>${quote}
    </a>`;
  }).join("");
  return `<div class="rag-sources"><span class="rag-sources-title">المصادر والأدلة المقتبسة (${sources.length}):</span>${citations}</div>`;
}

function appendRagMessage(role, htmlText, sources = []) {
  const container = document.getElementById("rag-messages");
  if (!container) return null;

  const msg = document.createElement("div");
  msg.className = `rag-msg ${role === "user" ? "rag-msg-user" : "rag-msg-bot"}`;

  const sourcesHtml = renderRagSourcesHtml(sources);
  const safeContent = role === "user"
    ? sanitizeBotHtml(htmlText)
    : sanitizeBotHtml(htmlText);

  msg.innerHTML = `<div class="rag-bubble">${safeContent}</div>${sourcesHtml}`;
  container.appendChild(msg);
  container.scrollTop = container.scrollHeight;
  return msg;
}


function youtubeVideoIsPending(video) {
  if (!video || video.rag_available) return false;
  const status = String(video.status || "").toLowerCase();
  if (video.error) return false;
  return [
    "processing",
    "queued",
    "pending",
    "transcription_required",
    "awaiting_processing_approval",
    "transcript_available",
    "downloading",
    "transcribing",
    "captions_pending",
    "audio_pending",
  ].includes(status);
}

function youtubeVideoStatusText(video) {
  if (video.rag_available) {
    return video.reused
      ? "أُعيد استخدام نص مفهرس سابقًا، وهو متاح للبحث."
      : "حُلل النص وأُتيح للبحث.";
  }
  if (youtubeVideoIsPending(video)) {
    return "قيد المعالجة: لم يكتمل استخراج النص وفهرسته بعد، ولن يظهر كنجاح قبل اكتمال الفهرسة.";
  }
  const reason = ytReasonText(video.status_reason || video.error || video.status || "acquisition_failed");
  return `تعذر الحصول على نص قابل للبحث: ${reason}`;
}

function youtubeVideoIsReady(video) {
  return Boolean(video && video.rag_available);
}

function youtubeVideoHasTranscriptEvidence(video) {
  if (!video) return false;
  if (video.metadata_only) return false;
  if (video.rag_available) return true;
  const status = String(video.status || "").toLowerCase();
  return status === "indexed" || status === "transcript_available";
}

function renderYoutubeProcessingVideos(videos) {
  if (!Array.isArray(videos) || !videos.length) return;
  const displayable = videos.filter((video) => youtubeVideoHasTranscriptEvidence(video));
  if (!displayable.length) return;
  const message = appendRagMessage(
    "bot",
    "<strong>حالة معالجة فيديوهات يوتيوب</strong><br><small>هذه الحالات من محاولات الاستحواذ والفهرسة الفعلية، وليست استشهادات ما لم تظهر ضمن المصادر أعلاه.</small>"
  );
  if (!message) return;

  const list = document.createElement("div");
  list.className = "rag-sources rag-youtube-status";

  displayable.forEach((video) => {
    const url = String(video.url || "");
    if (!url.startsWith("https://www.youtube.com/watch?v=")) return;

    const ready = youtubeVideoIsReady(video);
    const pending = youtubeVideoIsPending(video);
    const link = document.createElement("a");
    link.className = `rag-source-item rag-youtube-status-item ${ready ? "rag-youtube-status-ok" : pending ? "rag-youtube-status-pending" : "rag-youtube-status-error"}`;
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.style.flexDirection = "column";
    link.style.alignItems = "flex-start";
    link.style.gap = "4px";

    const title = document.createElement("strong");
    title.textContent = video.title || "يوتيوب";

    const details = document.createElement("span");
    const date = video.published_at
      ? new Date(video.published_at).toLocaleDateString("ar-EG")
      : "تاريخ النشر غير متاح";
    const language = video.language || "غير محددة";
    const provenance = video.provenance ? ytLabel(video.provenance, YT_METHOD_LABELS) : "غير متاح";
    const acquisitionLabel = ready
      ? (video.reused ? "مُعاد استخدامه" : "مُضاف حديثاً")
      : pending ? "قيد المعالجة" : "فشل";
    details.textContent = `${video.channel_title || "يوتيوب"} • ${date} • اللغة: ${language} • المصدر: ${provenance} • ${acquisitionLabel}`;

    const stats = document.createElement("small");
    const segmentCount = Number(video.segment_count || 0);
    const chunkCount = Number(video.chunks_indexed || 0);
    stats.textContent = ready
      ? `المقاطع: ${segmentCount} • الأجزاء المفهرسة: ${chunkCount} • ${video.timestamps_available ? "توقيتات متاحة" : "بدون توقيتات"}`
      : "";

    const notice = document.createElement("small");
    notice.className = ready
      ? "rag-youtube-status-ok-text"
      : pending ? "rag-youtube-status-pending-text" : "rag-youtube-status-error-text";
    notice.textContent = youtubeVideoStatusText(video);
    if (video.error) notice.textContent += ` (${ytReasonText(video.error)})`;

    link.append(title, details, stats, notice);
    list.appendChild(link);
  });

  if (list.children.length) message.appendChild(list);
}

function renderSuggestedYoutubeVideos(videos) {
  if (!Array.isArray(videos) || !videos.length) return;
  const displayable = videos.filter((video) => youtubeVideoHasTranscriptEvidence(video));
  if (!displayable.length) return;
  const message = appendRagMessage(
    "bot",
    "<strong>فيديوهات يوتيوب لم تُستخدم كدليل في هذه الإجابة</strong><br><small>لم تُستخدم نصوص هذه الفيديوهات كأدلة في الإجابة، ولم تُقتبس منها معلومات.</small>"
  );
  if (!message) return;

  const list = document.createElement("div");
  list.className = "rag-sources rag-suggestions";

  displayable.forEach((video) => {
    const url = String(video.url || "");
    if (!url.startsWith("https://www.youtube.com/watch?v=")) return;

    const link = document.createElement("a");
    link.className = "rag-source-item rag-suggestion-item";
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.style.flexDirection = "column";
    link.style.alignItems = "flex-start";
    link.style.gap = "4px";

    const title = document.createElement("strong");
    title.textContent = video.title || "يوتيوب";

    const details = document.createElement("span");
    const date = video.published_at
      ? new Date(video.published_at).toLocaleDateString("ar-EG")
      : "تاريخ النشر غير متاح";
    details.textContent = `${video.channel_title || "يوتيوب"} • ${date}`;

    const notice = document.createElement("small");
    notice.textContent = youtubeVideoStatusText(video);

    link.append(title, details, notice);
    list.appendChild(link);
  });

  if (list.children.length) message.appendChild(list);
}

function discoveryStatusLabel(status, response = null) {
  if (status === "completed" && response) {
    const hasEvidence = Boolean(
      response.evidence_found === true
      || (Array.isArray(response.sources) && response.sources.length > 0 && !response.insufficient_evidence)
    );
    return hasEvidence
      ? "اكتمل البحث الإضافي وعُثر على أدلة جديدة"
      : "انتهى البحث الإضافي دون العثور على أدلة كافية للإجابة";
  }
  const labels = {
    pending: "بانتظار موافقتك",
    approved: "تمت الموافقة، وجارٍ تهيئة البحث…",
    processing: "جارٍ البحث في المصادر المصرح بها واستخراج النص وفهرسته…",
    completed: "اكتمل البحث الإضافي",
    declined: "تم إلغاء البحث. لن يبدأ أي بحث أو تنزيل.",
    failed: "فشل البحث أو استخراج النص",
    expired: "انتهت صلاحية طلب الموافقة",
  };
  return labels[status] || "جارٍ المعالجة…";
}

function discoverySourcesLabel(approval) {
  const sources = Array.isArray(approval && approval.discovery_sources) && approval.discovery_sources.length
    ? approval.discovery_sources
    : (Array.isArray(approval && approval.source_types) ? approval.source_types : []);
  const hasNewspaper = sources.includes("newspaper");
  const hasYoutube = sources.includes("youtube");
  if (hasNewspaper && hasYoutube) return "المصادر الصحفية ويوتيوب";
  if (hasNewspaper) return "المصادر الصحفية";
  if (hasYoutube) return "يوتيوب";
  // No filter means both archives are eligible.
  return "المصادر الصحفية ويوتيوب";
}

const ragRenderedApprovalTokens = new Set();
const ragActiveApprovalPolls = new Map();
const ragCompletedApprovalTokens = new Set();
let ragRequestInFlight = false;

function resetRagApprovalTracking() {
  ragRenderedApprovalTokens.clear();
  ragActiveApprovalPolls.clear();
  ragCompletedApprovalTokens.clear();
}

function getLastBotAnswerText() {
  for (let idx = ragChatHistory.length - 1; idx >= 0; idx -= 1) {
    if (ragChatHistory[idx] && ragChatHistory[idx].role === "assistant") {
      return String(ragChatHistory[idx].content || "").trim();
    }
  }
  return "";
}

function ragApprovalBelongsToCurrentConversation(approval) {
  const approvalConversation = String((approval && approval.conversation_id) || "");
  if (!approvalConversation) return true;
  if (typeof ragConversationId === "undefined" || !ragConversationId) return true;
  return String(ragConversationId) === approvalConversation;
}

function updateRagAnswerMessage(hostMessage, answerText, sources = []) {
  if (!hostMessage || !answerText) return false;
  const safeHtml = typeof sanitizeBotHtml === "function"
    ? sanitizeBotHtml(answerText)
    : String(answerText);
  const bubble = typeof hostMessage.querySelector === "function"
    ? hostMessage.querySelector(".rag-bubble")
    : null;
  if (bubble) {
    bubble.innerHTML = safeHtml;
  } else {
    hostMessage.innerHTML = safeHtml;
  }
  const previousSources = typeof hostMessage.querySelector === "function"
    ? hostMessage.querySelector(".rag-sources")
    : null;
  if (previousSources && typeof previousSources.remove === "function") {
    previousSources.remove();
  }
  if (
    Array.isArray(sources)
    && sources.length
    && typeof renderRagSourcesHtml === "function"
    && typeof document !== "undefined"
  ) {
    const wrapper = document.createElement("div");
    wrapper.innerHTML = renderRagSourcesHtml(sources);
    const renderedSources = wrapper.firstElementChild || wrapper;
    hostMessage.appendChild(renderedSources);
  }
  return true;
}

async function pollDiscoveryApproval(token, card, statusEl, approveBtn, declineBtn) {
  if (!token || ragCompletedApprovalTokens.has(token)) return;
  if (ragActiveApprovalPolls.has(token)) return ragActiveApprovalPolls.get(token);

  approveBtn.disabled = true;
  declineBtn.disabled = true;
  const pollPromise = (async () => {
    let consecutiveErrors = 0;
    for (let attempt = 0; attempt < 300; attempt += 1) {
      await new Promise((resolve) => setTimeout(resolve, 2000));
      let payload = null;
      try {
        const res = await fetch(`/api/rag/discovery/status?token=${encodeURIComponent(token)}`);
        if (res.ok) {
          payload = await res.json();
        }
      } catch (_error) {
        payload = null;
      }
      if (!payload || !payload.approval) {
        consecutiveErrors += 1;
        if (consecutiveErrors >= 5) {
          card.classList.add("rag-discovery-approval-error");
          statusEl.textContent = "تعذر متابعة حالة البحث. أعد تحميل الصفحة أو أعد السؤال.";
          return;
        }
        continue;
      }
      consecutiveErrors = 0;
      const approval = payload.approval;
      const status = String(approval.status || "");
      const response = approval.response || {};
      statusEl.textContent = discoveryStatusLabel(status, status === "completed" ? response : null);

      if (status === "completed") {
        if (ragCompletedApprovalTokens.has(token)) return;
        ragCompletedApprovalTokens.add(token);
        const hasEvidence = Boolean(
          response.evidence_found === true
          || (Array.isArray(response.sources) && response.sources.length > 0 && !response.insufficient_evidence)
        );
        card.classList.add(hasEvidence ? "rag-discovery-approval-done" : "rag-discovery-approval-insufficient");
        const actionsEl = card.querySelector(".rag-discovery-approval-actions");
        if (actionsEl) actionsEl.classList.add("hidden");

        // A completion belongs to the exact request/conversation that rendered
        // the approval card. Never inject an answer into a different or newer
        // conversation, and never append a second answer bubble: the original
        // answer for this request is updated in place.
        if (!ragApprovalBelongsToCurrentConversation(approval)) {
          return;
        }
        const answerText = String(response.answer || "").trim();
        const hostMessage = card.__ragHostMessage
          || (card.parentElement && card.parentElement.classList && card.parentElement.classList.contains("rag-msg")
            ? card.parentElement
            : null);
        if (answerText) {
          updateRagAnswerMessage(hostMessage, answerText, response.sources || []);
        }
        // The approval card still says "موافقة مطلوبة" and describes a request
        // that has already finished. Keeping it next to the final answer makes
        // the completed message look like it is asking for approval again.
        // Remove the card; the answer bubble (and its sources) is the result.
        if (typeof card.remove === "function") {
          card.remove();
        } else if (card.parentElement && typeof card.parentElement.removeChild === "function") {
          card.parentElement.removeChild(card);
        }
        return;
      }
      if (status === "failed") {
        ragCompletedApprovalTokens.add(token);
        card.classList.add("rag-discovery-approval-error");
        statusEl.textContent = `فشل البحث أو الاستخراج: ${approval.error || "خطأ غير معروف"}`;
        return;
      }
      if (status === "expired") {
        ragCompletedApprovalTokens.add(token);
        card.classList.add("rag-discovery-approval-error");
        statusEl.textContent = "انتهت صلاحية طلب الموافقة. أعد طرح السؤال لبدء طلب جديد.";
        return;
      }
      if (status === "declined") {
        ragCompletedApprovalTokens.add(token);
        card.classList.add("rag-discovery-approval-declined");
        statusEl.textContent = "تم إلغاء البحث. لن يبدأ أي بحث أو تنزيل.";
        return;
      }
    }
    card.classList.add("rag-discovery-approval-error");
    statusEl.textContent = "استغرق البحث وقتًا أطول من المتوقع. يمكنك متابعة الحالة لاحقًا.";
  })();

  ragActiveApprovalPolls.set(token, pollPromise);
  try {
    await pollPromise;
  } finally {
    ragActiveApprovalPolls.delete(token);
  }
}

function renderDiscoveryApproval(approval, targetMessage = null) {
  if (!approval || !approval.token) return null;
  if (approval.status && approval.status !== "pending") return null;
  if (ragRenderedApprovalTokens.has(approval.token)) return null;
  ragRenderedApprovalTokens.add(approval.token);

  const sourcesLabel = discoverySourcesLabel(approval);
  const hostMessage = targetMessage || appendRagMessage(
    "bot",
    `<strong>موافقة مطلوبة للبحث في ${escapeUiHtml(sourcesLabel)}</strong>`
  );
  if (!hostMessage) return null;

  const card = document.createElement("div");
  card.__ragHostMessage = hostMessage;
  card.__ragApprovalConversationId = String(approval.conversation_id || "");
  card.__ragApprovalRequestId = String(approval.request_id || "");
  card.className = "rag-discovery-approval";
  card.dataset.approvalToken = approval.token;
  card.dir = "rtl";
  card.lang = "ar";

  const body = document.createElement("div");
  body.className = "rag-discovery-approval-body";
  body.textContent = `موافقة مطلوبة للبحث الإضافي في ${sourcesLabel} (قد يستغرق ذلك وقتًا إضافيًا لجمع المواد واستخراج النصوص وفهرستها):`;

  const statusEl = document.createElement("small");
  statusEl.className = "rag-discovery-approval-status";
  statusEl.textContent = discoveryStatusLabel("pending");

  const actions = document.createElement("div");
  actions.className = "rag-discovery-approval-actions";
  actions.dir = "rtl";
  actions.setAttribute("role", "group");
  actions.setAttribute("aria-label", `خيارات الموافقة على البحث في ${sourcesLabel}`);

  const approveLabel = `أوافق على البحث في ${sourcesLabel}`;
  const approveBtn = document.createElement("button");
  approveBtn.type = "button";
  approveBtn.className = "fbtn rag-discovery-approve";
  approveBtn.textContent = approveLabel;
  approveBtn.setAttribute("aria-label", approveLabel);
  approveBtn.title = approveLabel;

  const declineBtn = document.createElement("button");
  declineBtn.type = "button";
  declineBtn.className = "fbtn rag-discovery-decline";
  declineBtn.textContent = "لا أوافق، إلغاء البحث";
  declineBtn.setAttribute("aria-label", "لا أوافق، إلغاء البحث");
  declineBtn.title = "لا أوافق، إلغاء البحث";

  let decisionSubmitted = false;

  approveBtn.addEventListener("click", async () => {
    if (decisionSubmitted) return;
    decisionSubmitted = true;
    approveBtn.disabled = true;
    declineBtn.disabled = true;
    statusEl.textContent = "جارٍ تسجيل الموافقة…";
    try {
      const res = await fetch("/api/rag/discovery/approve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token: approval.token }),
      });
      const payload = await res.json().catch(() => ({}));
      if (!res.ok) {
        card.classList.add("rag-discovery-approval-error");
        const detail = payload.detail || {};
        statusEl.textContent = detail.message || "تعذر بدء البحث بعد الموافقة.";
        return;
      }
      const returnedStatus = String((payload.approval && payload.approval.status) || "approved");
      statusEl.textContent = discoveryStatusLabel(returnedStatus);
      pollDiscoveryApproval(approval.token, card, statusEl, approveBtn, declineBtn);
    } catch (_error) {
      card.classList.add("rag-discovery-approval-error");
      statusEl.textContent = "تعذر الاتصال بالخادم لبدء البحث.";
    }
  });

  declineBtn.addEventListener("click", async () => {
    if (decisionSubmitted) return;
    decisionSubmitted = true;
    approveBtn.disabled = true;
    declineBtn.disabled = true;
    try {
      const res = await fetch("/api/rag/discovery/decline", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token: approval.token }),
      });
      if (!res.ok) {
        const payload = await res.json().catch(() => ({}));
        statusEl.textContent = (payload.detail || {}).message || "تعذر تسجيل الإلغاء.";
        return;
      }
      ragCompletedApprovalTokens.add(approval.token);
      card.classList.add("rag-discovery-approval-declined");
      actions.classList.add("hidden");
      statusEl.textContent = "تم إلغاء البحث. لن يبدأ أي بحث أو تنزيل.";
    } catch (_error) {
      statusEl.textContent = "تعذر الاتصال بالخادم لتسجيل الإلغاء.";
    }
  });

  actions.append(approveBtn, declineBtn);
  card.append(body, statusEl, actions);
  hostMessage.appendChild(card);
  return card;
}

function appendYoutubeDiscoveryResults(discovery, suggestedVideos = [], targetMessage = null) {
  const approval = discovery && discovery.approval;
  if (approval && approval.token && approval.status === "pending") {
    renderDiscoveryApproval(approval, targetMessage);
  }
}

async function handleRagQuestion(questionText) {
  const q = questionText.trim();
  if (!q || ragRequestInFlight) return;

  ragRequestInFlight = true;
  const submitBtn = document.querySelector("#rag-form button[type='submit']");
  if (submitBtn) submitBtn.disabled = true;

  try {
    let conversation;
    try {
      conversation = await ensureRagConversation();
    } catch (error) {
      appendRagMessage("bot", error.message || "تعذر الاتصال بخدمة المحادثات.");
      return;
    }
    const requestId = createRagRequestId();
    const history = ragChatHistory.slice(-8);

    const govFilter = (document.getElementById("rag-gov-filter") || {}).value || "";
    const catFilter = (document.getElementById("rag-cat-filter") || {}).value || "";
    const datePreset = (document.getElementById("rag-date-preset") || {}).value || "";
    const dateFromValue = (document.getElementById("rag-date-from") || {}).value || "";
    const dateToValue = (document.getElementById("rag-date-to") || {}).value || "";
    const sourceTypes = getSelectedRagSourceTypes();
    const dateLabels = {
      last_24h: "آخر 24 ساعة",
      last_7d: "آخر 7 أيام",
      last_30d: "آخر 30 يومًا",
      today: "اليوم",
      yesterday: "أمس",
      specific: "تاريخ محدد",
      custom: "نطاق زمني مخصص",
    };
    let datePayload = { date_preset: datePreset || null, date_from: null, date_to: null };
    let dateScopeLabel = datePreset ? dateLabels[datePreset] : "";
    if (datePreset === "specific" || datePreset === "custom") {
      if (!dateFromValue) {
        appendRagMessage("bot", "يرجى تحديد تاريخ البداية قبل إرسال السؤال.");
        return;
      }
      datePayload.date_from = dateFromValue;
      datePayload.date_to = datePreset === "custom" ? (dateToValue || dateFromValue) : dateFromValue;
      dateScopeLabel = `${datePreset === "custom" ? "من" : "تاريخ"} ${dateFromValue}${datePreset === "custom" ? ` إلى ${datePayload.date_to}` : ""}`;
    }

    const activeScopeTags = [];
    if (govFilter) activeScopeTags.push(govFilter);
    if (catFilter) activeScopeTags.push(catFilter);
    if (dateScopeLabel) activeScopeTags.push(dateScopeLabel);
    const scopePrefix = activeScopeTags.length
      ? `<div class="rag-scope-prefix">[${escapeUiHtml(activeScopeTags.join(" • "))}]</div>`
      : "";

    appendRagMessage("user", `${scopePrefix}${escapeUiHtml(q)}`);
    const thinkingMsg = appendRagMessage(
      "bot",
      `<span class="rag-typing"><span class="pulse-dot"></span> جارٍ البحث في أخبار مصر وتجهيز الإجابة…</span>`
    );

    let streamRendered = false;
    try {
      // 1. Try real-time streaming RAG endpoint first for instant token typing
      try {
        const streamRes = await fetch("/api/rag/ask/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: q,
            conversation_id: conversation.conversation_id,
            request_id: requestId,
            governorate: govFilter || null,
            category: catFilter || null,
            date_preset: datePayload.date_preset,
            date_from: datePayload.date_from,
            date_to: datePayload.date_to,
            source_types: sourceTypes,
            history,
          }),
        });

        if (streamRes.ok && streamRes.body) {
          if (thinkingMsg) thinkingMsg.remove();
          const botMsg = appendRagMessage("bot", "");
          const bubble = botMsg ? botMsg.querySelector(".rag-bubble") : null;
          const container = document.getElementById("rag-messages");

          const reader = streamRes.body.getReader();
          const decoder = new TextDecoder("utf-8");
          let buffer = "";
          let accumulatedText = "";
          let finalResult = null;

          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const parts = buffer.split("\n\n");
            buffer = parts.pop() || "";

            for (const part of parts) {
              const trimmed = part.trim();
              if (!trimmed.startsWith("data: ")) continue;
              try {
                const data = JSON.parse(trimmed.slice(6));
                if (data.type === "token") {
                  accumulatedText += data.content;
                  if (bubble) {
                    let liveHtml = escapeUiHtml(accumulatedText)
                      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
                      .replace(/\n/g, "<br/>");
                    bubble.innerHTML = sanitizeBotHtml(liveHtml);
                    if (container) container.scrollTop = container.scrollHeight;
                  }
                } else if (data.type === "status") {
                  if (bubble && !accumulatedText) {
                    bubble.innerHTML = `<span class="rag-typing"><span class="pulse-dot"></span> ${escapeUiHtml(data.message)}</span>`;
                  }
                } else if (data.type === "final") {
                  finalResult = data;
                }
              } catch (_err) {
                // Ignore partial JSON parse errors
              }
            }
          }

          if (!finalResult) {
            if (botMsg) botMsg.remove();
            throw new Error("انتهى الاتصال قبل اكتمال الإجابة.");
          }

          // Finalize with formatted HTML and sources (mark rendered BEFORE side effects so fallback never duplicates)
          streamRendered = true;
          if (finalResult.conversation_id) renderRagQuestionCounter(finalResult);
          if (bubble) {
            bubble.innerHTML = sanitizeBotHtml(finalResult.answer || accumulatedText);
          }
          if (finalResult.sources && finalResult.sources.length && botMsg) {
            const sourcesContainer = document.createElement("div");
            sourcesContainer.innerHTML = renderRagSourcesHtml(finalResult.sources);
            botMsg.appendChild(sourcesContainer);
          }
          ragChatHistory = [...history, { role: "user", content: q }, { role: "assistant", content: finalResult.answer || accumulatedText }].slice(-8);
          appendYoutubeDiscoveryResults(finalResult.discovery, finalResult.suggested_videos || [], botMsg);
          if (container) container.scrollTop = container.scrollHeight;
          return;
        } else if ([400, 403, 404, 409, 422, 429].includes(streamRes.status)) {
          if (thinkingMsg) thinkingMsg.remove();
          let errorData = {};
          try { errorData = await streamRes.json(); } catch (_parseError) { /* use generic notice */ }
          const detail = errorData.detail || errorData;
          if (detail.conversation_id) renderRagQuestionCounter(detail);
          appendRagMessage("bot", escapeUiHtml(detail.message || detail || "تعذر تنفيذ السؤال. يرجى المحاولة مرة أخرى."));
          return;
        }
      } catch (streamErr) {
        if (streamRendered) return;
        console.warn("Streaming RAG request failed, falling back to standard endpoint:", streamErr);
      }

      // 2. Standard RAG backend endpoint fallback (only when streaming did NOT render a final response)
      const ragRes = await fetch("/api/rag/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          conversation_id: conversation.conversation_id,
          request_id: requestId,
          governorate: govFilter || null,
          category: catFilter || null,
          date_preset: datePayload.date_preset,
          date_from: datePayload.date_from,
          date_to: datePayload.date_to,
          source_types: sourceTypes,
          history,
        }),
      });

      if (ragRes.ok) {
        const data = await ragRes.json();
        renderRagQuestionCounter(data);
        if (thinkingMsg) thinkingMsg.remove();
        const botMsg = appendRagMessage("bot", data.answer || "تم استرجاع النتائج.", data.sources || []);
        ragChatHistory = [...history, { role: "user", content: q }, { role: "assistant", content: data.answer || "" }].slice(-8);
        appendYoutubeDiscoveryResults(data.discovery, data.suggested_videos || [], botMsg);
        return;
      }

      if (thinkingMsg) thinkingMsg.remove();
      let errorData = {};
      try { errorData = await ragRes.json(); } catch (_parseError) { /* use generic notice */ }
      const detail = errorData.detail || errorData;
      if (detail.conversation_id) renderRagQuestionCounter(detail);
      appendRagMessage("bot", detail.message || "تعذر تنفيذ السؤال. يرجى المحاولة مرة أخرى.");
    } catch (_err) {
      if (thinkingMsg) thinkingMsg.remove();
      if (!streamRendered) {
        appendRagMessage("bot", "تعذر الاتصال بالخادم. تأكد من تشغيل خدمة الواجهة البرمجية.");
      }
    }
  } finally {
    ragRequestInFlight = false;
    if (submitBtn) submitBtn.disabled = false;
  }
}

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeDrawer();
      closeRagChat();
      const entBox = document.getElementById("entity-articles-box");
      if (entBox) entBox.classList.add("hidden");
    }
  });

  const openRagBtn = document.getElementById("btn-open-rag");
  if (openRagBtn) openRagBtn.addEventListener("click", openRagChat);
  const ragFab = document.getElementById("rag-fab");
  if (ragFab) ragFab.addEventListener("click", openRagChat);
  const ragNewConversation = document.getElementById("rag-new-conversation-btn");
  if (ragNewConversation) ragNewConversation.addEventListener("click", startNewRagConversation);
  ensureRagConversation().catch((error) => {
    const counter = document.getElementById("rag-question-counter");
    if (counter) counter.textContent = error.message || "تعذر تحميل حالة المحادثة.";
  });
  const ragClose = document.getElementById("rag-close-btn");
  if (ragClose) ragClose.addEventListener("click", closeRagChat);
  const ragClear = document.getElementById("rag-clear-btn");
  if (ragClear) {
    ragClear.addEventListener("click", () => {
      const box = document.getElementById("rag-messages");
      if (box) {
        box.innerHTML = `<div class="rag-msg rag-msg-bot"><div class="rag-bubble">تم مسح المحادثة. يمكنك طرح سؤال جديد عن أخبار مصر ومحافظاتها.</div></div>`;
      }
    });
  }

  document.querySelectorAll(".rag-chip").forEach((chip) => {
    chip.addEventListener("click", () => handleRagQuestion(chip.dataset.q));
  });

  const ragForm = document.getElementById("rag-form");
  if (ragForm) {
    ragForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const inp = document.getElementById("rag-input");
      if (!inp || !inp.value.trim()) return;
      const val = inp.value;
      inp.value = "";
      handleRagQuestion(val);
    });
  }
  document.getElementById("btn-reset-globe").addEventListener("click", resetMapView);
  document.getElementById("drawer-close").addEventListener("click", closeDrawer);
  document.getElementById("entity-box-close").addEventListener("click", () => {
    document.getElementById("entity-articles-box").classList.add("hidden");
    document.querySelectorAll(".entity-chip").forEach((b) => b.classList.remove("active"));
  });

  document.getElementById("gov-search-input").addEventListener("input", (e) => {
    renderGovPills(e.target.value);
  });

  let searchTimer = null;
  document.getElementById("all-articles-search").addEventListener("input", (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => loadAllArticles(e.target.value, currentArticlesCategory), 280);
  });

  document.querySelectorAll(".abtn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".abtn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const q = document.getElementById("all-articles-search").value;
      loadAllArticles(q, btn.dataset.acat);
    });
  });

  document.querySelectorAll(".wtab").forEach((tab) => {
    tab.addEventListener("click", () => {
      switchWorkspaceTab(tab.dataset.target);
      if (tab.dataset.target === "tab-youtube" && !youtubeRegistryLoaded) {
        youtubeRegistryLoaded = true;
        loadYoutubeRegistry();
      }
      if (tab.dataset.target === "tab-telegram") initTelegramWorkspace();
    });
  });

  const telegramSearch = document.getElementById("telegram-search");
  if (telegramSearch) {
    telegramSearch.addEventListener("input", () => {
      clearTimeout(telegramNewsSearchTimer);
      telegramNewsSearchTimer = setTimeout(() => loadTelegramNews(telegramSearch.value), 300);
    });
  }
  const telegramRefresh = document.getElementById("telegram-refresh");
  if (telegramRefresh) {
    telegramRefresh.addEventListener("click", () => {
      const input = document.getElementById("telegram-search");
      loadTelegramNews(input ? input.value : "");
      loadTelegramSources();
    });
  }

  document.querySelectorAll("[data-jump-tab]").forEach((link) => {
    link.addEventListener("click", (event) => {
      switchWorkspaceTab(link.dataset.jumpTab);
      if (link.dataset.jumpTab === "tab-telegram") {
        initTelegramWorkspace();
        return;
      }
      if (link.dataset.jumpTab !== "tab-youtube") return;
      event.preventDefault();
      const scrollToPanel = () => {
        const panel = document.getElementById("tab-youtube");
        if (!panel) return;
        const root = document.documentElement;
        const previousBehavior = root.style.scrollBehavior;
        const targetTop = panel.getBoundingClientRect().top + window.scrollY - 76;
        root.style.scrollBehavior = "auto";
        window.scrollTo(0, Math.max(0, targetTop));
        root.style.scrollBehavior = previousBehavior;
      };
      if (!youtubeRegistryLoaded) {
        youtubeRegistryLoaded = true;
        loadYoutubeRegistry().finally(() => {
          scrollToPanel();
          // Second pass after the dashboard's responsive layout settles.
          setTimeout(scrollToPanel, 500);
        });
      } else {
        scrollToPanel();
      }
    });
  });

  document.querySelectorAll(".yt-view-btn").forEach((button) => {
    button.addEventListener("click", () => switchYoutubeView(button.dataset.ytView));
  });
  const ytVideoSearch = document.getElementById("yt-video-search");
  if (ytVideoSearch) {
    ytVideoSearch.addEventListener("input", () => {
      const box = document.getElementById("yt-video-list");
      if (box) ytRenderVideos(window.__ytVideos || []);
    });
  }
  const ytVideoStatus = document.getElementById("yt-video-status");
  if (ytVideoStatus) {
    ytVideoStatus.addEventListener("change", () => {
      const box = document.getElementById("yt-video-list");
      if (box) ytRenderVideos(window.__ytVideos || []);
    });
  }
  const ytVideoType = document.getElementById("yt-video-type");
  if (ytVideoType) {
    ytVideoType.addEventListener("change", () => {
      const box = document.getElementById("yt-video-list");
      if (box) ytRenderVideos(window.__ytVideos || []);
    });
  }

  const datePreset = document.getElementById("rag-date-preset");
  const dateFrom = document.getElementById("rag-date-from");
  const dateTo = document.getElementById("rag-date-to");
  const syncDateInputs = () => {
    if (!datePreset) return;
    const preset = datePreset.value;
    const needsFrom = preset === "specific" || preset === "custom";
    const needsTo = preset === "custom";
    if (dateFrom) dateFrom.classList.toggle("hidden", !needsFrom);
    if (dateTo) dateTo.classList.toggle("hidden", !needsTo);
  };
  if (datePreset) {
    datePreset.addEventListener("change", syncDateInputs);
    syncDateInputs();
  }

  document.addEventListener("click", (event) => {
    const target = event.target instanceof Element ? event.target : null;
    if (!target) return;
    const acquire = target.closest("[data-yt-acquire]");
    if (acquire) {
      event.preventDefault();
      ytAcquireTranscript(acquire.dataset.ytAcquire, acquire);
      return;
    }
    const inspect = target.closest("[data-yt-inspect]");
    if (inspect) {
      event.preventDefault();
      ytInspectTranscript(inspect.dataset.ytInspect);
      return;
    }
    const playBox = target.closest("[data-yt-play]");
    if (playBox && playBox.dataset.loaded !== "1") {
      event.preventDefault();
      ytMountInlinePlayer(playBox, playBox.dataset.ytPlay, 0);
      return;
    }
    const seekBtn = target.closest("[data-yt-seek-video]");
    if (seekBtn) {
      event.preventDefault();
      const vid = seekBtn.dataset.ytSeekVideo;
      const sec = Number(seekBtn.dataset.ytSeekSec || 0);
      const playerBox = document.getElementById(`yt-player-${vid}`);
      if (playerBox) ytMountInlinePlayer(playerBox, vid, sec);
    }
  });

  document.querySelectorAll(".dtab").forEach((btn) => {
    btn.addEventListener("click", () => renderDrawerTab(btn.dataset.tab));
  });

  document.querySelectorAll("#tab-impact .fbtn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#tab-impact .fbtn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      loadHighImpact(btn.dataset.filter);
    });
  });

  document.querySelectorAll(".ibtn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".ibtn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      loadIssues(btn.dataset.sev);
    });
  });

  document.querySelectorAll(".ebtn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".ebtn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      loadEvents(btn.dataset.status);
    });
  });

  document.querySelectorAll(".entbtn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".entbtn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      loadEntities(btn.dataset.etype);
    });
  });

  setInterval(() => {
    loadOverview();
  }, 60000);

  const initialTab = (location.hash || "").replace("#", "");
  if (initialTab) {
    const initialButton = document.querySelector(`.wtab[data-target="${initialTab}"]`);
    if (initialButton) {
      initialButton.click();
      const panel = document.getElementById(initialTab);
      if (panel) {
        setTimeout(() => panel.scrollIntoView({ block: "start", behavior: "auto" }), 350);
      }
    }
  }
});
