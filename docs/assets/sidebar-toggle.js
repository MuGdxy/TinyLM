(function () {
  var STORAGE_KEY = "tinylm_sidebar_collapsed";
  var aside = document.querySelector("aside.toc, aside.toc-aside");
  var navHost = document.querySelector(".topbar-inner .nav-links, .topbar-inner .top-actions");
  if (!aside || !navHost) return;

  // Inject wide-screen & toggle button styles
  var style = document.createElement("style");
  style.textContent = [
    "body.sidebar-collapsed .layout {",
    "  grid-template-columns: minmax(0, 1fr) !important;",
    "  max-width: min(1680px, 96vw) !important;",
    "}",
    "body.sidebar-collapsed .topbar-inner {",
    "  max-width: min(1680px, 96vw) !important;",
    "}",
    "body.sidebar-collapsed aside.toc,",
    "body.sidebar-collapsed aside.toc-aside {",
    "  display: none !important;",
    "}",
    ".sidebar-toggle-btn {",
    "  cursor: pointer;",
    "  font-family: inherit;",
    "  font-size: 12.6px;",
    "  font-weight: 700;",
    "  padding: 5px 11px;",
    "  border-radius: 8px;",
    "  border: 1px solid #93c5fd;",
    "  background: #eff6ff;",
    "  color: #1d4ed8;",
    "  transition: all 0.14s ease;",
    "}",
    ".sidebar-toggle-btn:hover {",
    "  background: #dbeafe;",
    "  border-color: #2563eb;",
    "}",
    "body.sidebar-collapsed .sidebar-toggle-btn {",
    "  background: #0f172a;",
    "  color: #f8fafc;",
    "  border-color: #0f172a;",
    "}",
    "body.sidebar-collapsed .sidebar-toggle-btn:hover {",
    "  background: #1e293b;",
    "}"
  ].join("\n");
  document.head.appendChild(style);

  var btn = document.createElement("button");
  btn.type = "button";
  btn.className = "sidebar-toggle-btn";
  btn.setAttribute("aria-label", "切换侧边目录栏与宽屏模式");

  function applyState(collapsed) {
    document.body.classList.toggle("sidebar-collapsed", collapsed);
    btn.setAttribute("aria-pressed", collapsed ? "true" : "false");
    btn.textContent = collapsed ? "☰ 展开侧栏" : "⇄ 收起侧栏（宽屏）";
    btn.title = collapsed
      ? "展开左侧目录栏（快捷键 [ ）"
      : "收起左侧目录栏并铺满屏幕，方便阅读代码与公式（快捷键 [ ）";
  }

  var initial = false;
  try {
    initial = localStorage.getItem(STORAGE_KEY) === "1";
  } catch (e) {}
  applyState(initial);

  function toggle() {
    var next = !document.body.classList.contains("sidebar-collapsed");
    applyState(next);
    try {
      localStorage.setItem(STORAGE_KEY, next ? "1" : "0");
    } catch (e) {}
  }

  btn.addEventListener("click", toggle);
  navHost.insertBefore(btn, navHost.firstChild);

  document.addEventListener("keydown", function (ev) {
    if (ev.key !== "[" || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    var tag = ev.target && ev.target.tagName ? ev.target.tagName.toUpperCase() : "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    toggle();
  });
})();
