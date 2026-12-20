(function () {
  "use strict";

  document.addEventListener("DOMContentLoaded", function () {
    const root = document.getElementById("rg-root");
    if (!root) return;

    const canvas = document.getElementById("rg-canvas");
    const canvasWrap = document.getElementById("rg-canvas-wrap");
    const tooltip = document.getElementById("rg-tooltip");
    const detail = document.getElementById("rg-detail");
    const itemPanel = document.getElementById("rg-item-panel");
    const chipsWrap = document.getElementById("rg-keyword-chips");
    const statusEl = document.getElementById("rg-status");
    const zoomLabel = document.getElementById("rg-zoom-level");
    const btnPapers = document.getElementById("rg-toggle-papers");
    const btnTalks = document.getElementById("rg-toggle-talks");
    const btnRecent = document.getElementById("rg-toggle-recent");
    const btnReset = document.getElementById("rg-reset");
    const btnZoomIn = document.getElementById("rg-zoom-in");
    const btnZoomOut = document.getElementById("rg-zoom-out");
    const searchInput = document.getElementById("pub-search-input");

    if (!canvas || !canvasWrap) return;
    const ctx = canvas.getContext("2d");
    const dataUrl = root.getAttribute("data-graph-url");
    if (!dataUrl) return;

    const reducedMotion =
      window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let width = 800;
    let height = 420;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    // State
    let hubs = [];
    let hubById = new Map();
    let hubEdges = [];
    let items = [];
    let itemNodes = new Map();

    const expandedHubs = new Set();
    let showPapers = true;
    let showTalks = true;
    let recentOnly = false;
    let hoveredNode = null;
    let hoveredFromPanelId = null;
    let selectedItem = null;
    let searchQuery = "";

    // Camera (world coordinates centered at 0,0)
    let camX = 0;
    let camY = 0;
    let camZoom = 1;
    let targetCamX = 0;
    let targetCamY = 0;
    let targetCamZoom = 1;

    // Pointer / drag state
    let draggingNode = null;
    let panning = false;
    let pointerDownPos = { x: 0, y: 0 };
    let pointerLastPos = { x: 0, y: 0 };
    let pointerMoved = false;

    let animTime = 0;
    let rafId = null;

    function isDark() {
      return document.documentElement.getAttribute("data-theme") === "dark";
    }

    function palette() {
      if (isDark()) {
        return {
          bgCenter: "rgba(56, 189, 248, 0.11)",
          bgEdge: "#0D1526",
          gridDot: "rgba(148, 163, 184, 0.12)",
          hubEdge: "rgba(148, 163, 184, 0.24)",
          hubEdgeActive: "rgba(96, 165, 250, 0.65)",
          itemEdge: "rgba(96, 165, 250, 0.34)",
          talkEdge: "rgba(251, 191, 36, 0.55)",
          bridgeEdge: "rgba(52, 211, 153, 0.68)",
          bridgeRing: "#34D399",
          talkFill: "#FBBF24",
          talkStroke: "#FFFBEB",
          paperStroke: "rgba(13, 21, 38, 0.85)",
          labelBg: "rgba(13, 21, 38, 0.9)",
          labelBorder: "rgba(148, 163, 184, 0.22)",
          labelText: "#F8FAFC",
          labelMuted: "#94A3B8",
          countText: "#0B1120",
          ringActive: "#FFFFFF",
        };
      }
      return {
        bgCenter: "rgba(37, 99, 235, 0.06)",
        bgEdge: "#F8FAFC",
        gridDot: "rgba(15, 23, 42, 0.075)",
        hubEdge: "rgba(100, 116, 139, 0.24)",
        hubEdgeActive: "rgba(29, 78, 216, 0.55)",
        itemEdge: "rgba(37, 99, 235, 0.28)",
        talkEdge: "rgba(217, 119, 6, 0.5)",
        bridgeEdge: "rgba(5, 150, 105, 0.62)",
        bridgeRing: "#059669",
        talkFill: "#D97706",
        talkStroke: "#FFFFFF",
        paperStroke: "#FFFFFF",
        labelBg: "rgba(255, 255, 255, 0.94)",
        labelBorder: "rgba(15, 23, 42, 0.12)",
        labelText: "#0F172A",
        labelMuted: "#64748B",
        countText: "#FFFFFF",
        ringActive: "#0F172A",
      };
    }

    function escapeHtml(s) {
      return String(s || "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    // Properly clamped rounded rectangle (prevents giant arcTo wedges when r > w/2 or h/2)
    function roundRect(context, x, y, w, h, r) {
      const cr = Math.max(0, Math.min(r, w / 2, h / 2));
      context.beginPath();
      context.moveTo(x + cr, y);
      context.lineTo(x + w - cr, y);
      context.arcTo(x + w, y, x + w, y + cr, cr);
      context.lineTo(x + w, y + h - cr);
      context.arcTo(x + w, y + h, x + w - cr, y + h, cr);
      context.lineTo(x + cr, y + h);
      context.arcTo(x, y + h, x, y + h - cr, cr);
      context.lineTo(x, y + cr);
      context.arcTo(x, y, x + cr, y, cr);
      context.closePath();
    }

    function resize() {
      const rect = canvasWrap.getBoundingClientRect();
      width = Math.max(280, Math.floor(rect.width));
      height = Math.max(320, Math.floor(rect.height));
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = width + "px";
      canvas.style.height = height + "px";
      if (hubs.length > 0 && !draggingNode) {
        layoutHubs();
        if (expandedHubs.size > 0) {
          layoutExpandedNodes();
        }
        fitActiveView();
      }
    }

    function worldToScreen(wx, wy) {
      return {
        x: width / 2 + (wx - camX) * camZoom,
        y: height / 2 + (wy - camY) * camZoom,
      };
    }

    function screenToWorld(sx, sy) {
      return {
        x: (sx - width / 2) / camZoom + camX,
        y: (sy - height / 2) / camZoom + camY,
      };
    }

    function itemVisible(it) {
      if (it.kind === "paper" && !showPapers) return false;
      if (it.kind === "talk" && !showTalks) return false;
      if (recentOnly && (!it.year || it.year < 2024)) return false;
      return true;
    }

    function itemMatchesSearch(it) {
      if (!searchQuery) return true;
      const hay = (
        it.title +
        " " +
        it.authors +
        " " +
        it.venue +
        " " +
        (it.year || "")
      ).toLowerCase();
      return searchQuery.split(/\s+/).every(function (t) {
        return hay.indexOf(t) !== -1;
      });
    }

    function hubFilteredCount(hub) {
      let c = 0;
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        if (itemVisible(it) && it.hubs.indexOf(hub.id) !== -1) c++;
      }
      return c;
    }

    function hubRadius(hub) {
      const c = hubFilteredCount(hub);
      return Math.max(16, Math.min(31, 14 + Math.sqrt(c) * 1.65));
    }

    // Balanced 3-row staggered grid/constellation layout so no hub or label ever overlaps or clips
    function layoutHubs() {
      const n = hubs.length;
      if (!n) return;

      const cols = width < 520 ? 3 : 4;
      const rows = Math.ceil(n / cols);
      const padX = width < 520 ? 58 : 96;
      const padTop = 76;
      const padBottom = 56;
      const usableW = Math.max(180, width - padX * 2);
      const usableH = Math.max(180, height - padTop - padBottom);
      const stepX = cols > 1 ? usableW / (cols - 1) : 0;
      const stepY = rows > 1 ? usableH / (rows - 1) : 0;

      // Sort copy by count descending only visually? Keep stable curated order from JSON
      for (let i = 0; i < n; i++) {
        const h = hubs[i];
        const row = Math.floor(i / cols);
        const col = i % cols;
        // Slight stagger on middle row for a natural constellation feel
        const stagger = rows === 3 && row === 1 ? (width < 520 ? 0 : 12) : 0;
        const wx = -usableW / 2 + col * stepX + stagger;
        const wy = -height / 2 + padTop + row * stepY;
        h.tx = wx;
        h.ty = wy;
        if (h.x === undefined) {
          h.x = wx;
          h.y = wy;
        }
        h.phase = i * 1.07;
      }
    }

    function layoutExpandedNodes() {
      const activeIds = new Set();

      if (expandedHubs.size === 0) {
        itemNodes.forEach(function (node) {
          node.active = false;
          node.targetAlpha = 0;
        });
        return;
      }

      const hubMembers = new Map();
      expandedHubs.forEach(function (hid) {
        hubMembers.set(hid, []);
      });
      const bridgeItems = [];

      items.forEach(function (it) {
        if (!itemVisible(it)) return;
        const linked = it.hubs.filter(function (hid) {
          return expandedHubs.has(hid);
        });
        if (linked.length === 0) return;

        activeIds.add(it.id);
        let node = itemNodes.get(it.id);
        if (!node) {
          const anchor = hubById.get(linked[0]);
          node = {
            item: it,
            x: anchor ? anchor.x : 0,
            y: anchor ? anchor.y : 0,
            tx: 0,
            ty: 0,
            alpha: 0,
            targetAlpha: 1,
            radius: it.kind === "talk" ? 6.8 : it.year && it.year >= 2025 ? 5.8 : 4.6,
            active: true,
            linkedHubs: linked,
            isBridge: linked.length >= 2,
            phase: Math.random() * Math.PI * 2,
          };
          itemNodes.set(it.id, node);
        } else {
          node.active = true;
          node.targetAlpha = 1;
          node.linkedHubs = linked;
          node.isBridge = linked.length >= 2;
        }

        if (linked.length >= 2) {
          bridgeItems.push(node);
        } else {
          hubMembers.get(linked[0]).push(node);
        }
      });

      itemNodes.forEach(function (node, id) {
        if (!activeIds.has(id)) {
          node.active = false;
          node.targetAlpha = 0;
        }
      });

      // Single-hub focused star mode vs multi-hub side-by-side mode!
      if (expandedHubs.size === 1) {
        const hid = Array.from(expandedHubs)[0];
        const h = hubById.get(hid);
        const members = hubMembers.get(hid) || [];
        if (h) {
          // Place selected hub dead center so the expansion feels unmistakably intentional
          h.tx = 0;
          h.ty = -8;
          members.sort(function (a, b) {
            if (a.item.kind !== b.item.kind) return a.item.kind === "talk" ? -1 : 1;
            return (b.item.year || 0) - (a.item.year || 0);
          });
          const baseR = hubRadius(h) + 34;
          const golden = 2.3999632297;
          const spacing = members.length > 60 ? 15.5 : members.length > 25 ? 18.5 : 23;
          members.forEach(function (node, idx) {
            const r = baseR + Math.sqrt(idx) * spacing;
            const theta = idx * golden;
            // Slightly elliptical to use widescreen canvas cleanly
            node.tx = h.tx + Math.cos(theta) * r * 1.18;
            node.ty = h.ty + Math.sin(theta) * r * 0.86;
          });
        }
      } else {
        // Arrange expanded hubs on a clean wide horizontal arc/circle with shared nodes in the center!
        const selectedArr = Array.from(expandedHubs)
          .map(function (id) { return hubById.get(id); })
          .filter(Boolean);
        const sCount = selectedArr.length;
        const spreadX = Math.min(260, 145 + sCount * 22);
        const spreadY = sCount <= 2 ? 0 : 120;

        selectedArr.forEach(function (h, i) {
          if (sCount === 2) {
            h.tx = i === 0 ? -spreadX : spreadX;
            h.ty = -6;
          } else {
            const angle = (i / sCount) * Math.PI * 2 - Math.PI / 2;
            h.tx = Math.cos(angle) * spreadX;
            h.ty = Math.sin(angle) * spreadY;
          }
        });

        hubMembers.forEach(function (members, hid) {
          const h = hubById.get(hid);
          if (!h) return;
          members.sort(function (a, b) {
            if (a.item.kind !== b.item.kind) return a.item.kind === "talk" ? -1 : 1;
            return (b.item.year || 0) - (a.item.year || 0);
          });
          // Fan outward away from the center
          const outAngle = Math.atan2(h.ty, h.tx);
          const baseR = hubRadius(h) + 26;
          const spreadArc = sCount === 2 ? Math.PI * 1.2 : Math.PI * 0.95;
          const ringStep = members.length > 45 ? 12.5 : 16;
          const density = members.length > 45 ? 2.4 : 1.6;
          members.forEach(function (node, idx) {
            const ring = Math.floor(Math.sqrt(idx * density));
            const frac = members.length === 1 ? 0 : ((idx * 2.399963) % spreadArc) - spreadArc / 2;
            const theta = (sCount === 2 && h.tx === 0 ? 0 : outAngle) + frac;
            const r = baseR + ring * ringStep;
            node.tx = h.tx + Math.cos(theta) * r;
            node.ty = h.ty + Math.sin(theta) * r * 0.85;
          });
        });

        // Bridge nodes cleanly clustered in the middle between the selected hubs
        bridgeItems.forEach(function (node, idx) {
          let cx = 0;
          let cy = 0;
          node.linkedHubs.forEach(function (hid) {
            const h = hubById.get(hid);
            if (h) {
              cx += h.tx;
              cy += h.ty;
            }
          });
          cx /= node.linkedHubs.length;
          cy /= node.linkedHubs.length;
          const r = idx === 0 ? 0 : 12 + Math.sqrt(idx) * 14;
          const theta = idx * 2.3999632297;
          node.tx = cx + Math.cos(theta) * r;
          node.ty = cy + Math.sin(theta) * r * 0.85;
        });
      }
    }

    function fitActiveView() {
      if (expandedHubs.size === 0) {
        targetCamX = 0;
        targetCamY = 0;
        targetCamZoom = 1;
        updateZoomLabel(1);
        return;
      }

      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      expandedHubs.forEach(function (hid) {
        const h = hubById.get(hid);
        if (!h) return;
        minX = Math.min(minX, h.tx - 68);
        maxX = Math.max(maxX, h.tx + 68);
        minY = Math.min(minY, h.ty - 50);
        maxY = Math.max(maxY, h.ty + 66);
      });
      itemNodes.forEach(function (n) {
        if (!n.active) return;
        minX = Math.min(minX, n.tx - 16);
        maxX = Math.max(maxX, n.tx + 16);
        minY = Math.min(minY, n.ty - 16);
        maxY = Math.max(maxY, n.ty + 16);
      });

      if (!isFinite(minX)) return;
      const bw = Math.max(180, maxX - minX);
      const bh = Math.max(180, maxY - minY);
      const pad = 1.22;
      const z = Math.min(width / (bw * pad), height / (bh * pad));
      targetCamX = (minX + maxX) / 2;
      targetCamY = (minY + maxY) / 2;
      targetCamZoom = Math.max(0.38, Math.min(1.18, z));
      updateZoomLabel(targetCamZoom);
    }

    function updateZoomLabel(z) {
      if (zoomLabel) {
        zoomLabel.textContent = Math.round(z * 100) + "%";
      }
    }

    function rebuildExpandedItems() {
      if (expandedHubs.size === 0) {
        layoutHubs();
      }
      layoutExpandedNodes();
      fitActiveView();
      updateStatus();
      updateChips();
      renderItemPanel();
    }

    function toggleHub(hid) {
      if (expandedHubs.has(hid)) {
        expandedHubs.delete(hid);
      } else {
        expandedHubs.add(hid);
      }
      // Refresh detail/tooltip immediately so status text is never stale
      if (hoveredNode && hoveredNode.type === "hub" && hoveredNode.node.id === hid) {
        const sc = worldToScreen(hoveredNode.node.x, hoveredNode.node.y);
        updateTooltip(hoveredNode, sc.x, sc.y);
      }
      rebuildExpandedItems();
    }

    function updateStatus() {
      if (!statusEl) return;
      if (expandedHubs.size === 0) {
        const visCount = items.filter(itemVisible).length;
        statusEl.textContent = hubs.length + " areas · " + visCount + " items — click any keyword to explore";
        return;
      }
      let activeCount = 0;
      let bridgeCount = 0;
      itemNodes.forEach(function (n) {
        if (n.active) {
          activeCount++;
          if (n.isBridge) bridgeCount++;
        }
      });
      let msg = expandedHubs.size + " selected · " + activeCount + " matching items";
      if (bridgeCount > 0) msg += " · " + bridgeCount + " shared";
      statusEl.textContent = msg;
    }

    function buildChips() {
      if (!chipsWrap) return;
      chipsWrap.innerHTML = "";
      hubs.forEach(function (h) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "rg-chip";
        btn.setAttribute("data-hub", h.id);
        btn.innerHTML =
          '<span class="rg-chip-dot"></span>' +
          '<span class="rg-chip-label">' + escapeHtml(h.label) + "</span>" +
          '<span class="rg-chip-count">' + hubFilteredCount(h) + "</span>";
        btn.addEventListener("click", function () {
          toggleHub(h.id);
        });
        chipsWrap.appendChild(btn);
      });
      updateChips();
    }

    function updateChips() {
      if (!chipsWrap) return;
      const dark = isDark();
      chipsWrap.querySelectorAll(".rg-chip").forEach(function (btn) {
        const hid = btn.getAttribute("data-hub");
        const h = hubById.get(hid);
        if (!h) return;
        const active = expandedHubs.has(hid);
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
        const dot = btn.querySelector(".rg-chip-dot");
        if (dot) dot.style.backgroundColor = dark ? h.colorDark : h.colorLight;
        const cnt = btn.querySelector(".rg-chip-count");
        if (cnt) cnt.textContent = hubFilteredCount(h);
      });
    }

    // Inline list of items matching the selected keyword(s) so exploration is immediately readable
    function renderItemPanel() {
      if (!itemPanel) return;
      if (expandedHubs.size === 0) {
        itemPanel.hidden = true;
        itemPanel.innerHTML = "";
        return;
      }

      const matching = [];
      itemNodes.forEach(function (n) {
        if (n.active && itemMatchesSearch(n.item)) {
          matching.push(n);
        }
      });

      // Sort: shared bridges first (when 2+ hubs), then talks, then newest papers
      matching.sort(function (a, b) {
        if (expandedHubs.size >= 2 && a.isBridge !== b.isBridge) return a.isBridge ? -1 : 1;
        if (a.item.kind !== b.item.kind) return a.item.kind === "talk" ? -1 : 1;
        return (b.item.year || 0) - (a.item.year || 0);
      });

      const names = Array.from(expandedHubs)
        .map(function (hid) { return (hubById.get(hid) || {}).label; })
        .filter(Boolean)
        .join(" + ");

      let rowsHtml = "";
      matching.slice(0, 60).forEach(function (n) {
        const it = n.item;
        const isSel = selectedItem && selectedItem.id === it.id;
        rowsHtml +=
          '<button type="button" class="rg-panel-row' +
          (isSel ? " selected" : "") +
          (n.isBridge ? " bridge" : "") +
          '" data-item-id="' + escapeHtml(it.id) + '">' +
            '<span class="rg-panel-kind rg-kind-' + it.kind + '">' +
              (it.kind === "talk" ? "TALK" : it.year ? it.year : "—") +
            "</span>" +
            '<span class="rg-panel-title">' + escapeHtml(it.title) + "</span>" +
            (n.isBridge ? '<span class="rg-panel-shared">shared</span>' : "") +
          "</button>";
      });

      if (matching.length > 60) {
        rowsHtml +=
          '<div class="rg-panel-more">Showing top 60 of ' +
          matching.length +
          " items — use the search bar or 2024–2026 toggle to narrow down.</div>";
      } else if (matching.length === 0) {
        rowsHtml = '<div class="rg-panel-more">No items match the current filters.</div>';
      }

      itemPanel.innerHTML =
        '<div class="rg-panel-header">' +
          '<span><strong>' + escapeHtml(names) + "</strong> · " + matching.length + " items (hover to spotlight on graph)</span>" +
          '<button type="button" class="rg-panel-clear">Clear selection</button>' +
        "</div>" +
        '<div class="rg-panel-list">' + rowsHtml + "</div>";
      itemPanel.hidden = false;

      itemPanel.querySelector(".rg-panel-clear").addEventListener("click", function () {
        expandedHubs.clear();
        showDetail(null);
        rebuildExpandedItems();
      });

      itemPanel.querySelectorAll(".rg-panel-row").forEach(function (btn) {
        const id = btn.getAttribute("data-item-id");
        btn.addEventListener("mouseenter", function () {
          hoveredFromPanelId = id;
        });
        btn.addEventListener("mouseleave", function () {
          if (hoveredFromPanelId === id) hoveredFromPanelId = null;
        });
        btn.addEventListener("click", function () {
          const n = itemNodes.get(id);
          if (n) {
            showDetail(n.item);
            renderItemPanel();
          }
        });
      });
    }

    function showDetail(item) {
      selectedItem = item;
      if (!detail) return;
      if (!item) {
        detail.hidden = true;
        detail.innerHTML = "";
        return;
      }

      const kindLabel = item.kind === "talk" ? "TALK / TUTORIAL" : "PUBLICATION";
      const yearStr = item.year ? String(item.year) : "Undated";
      const dark = isDark();

      let linksHtml = "";
      (item.links || []).forEach(function (lnk) {
        linksHtml +=
          '<a class="rg-detail-link" href="' +
          escapeHtml(lnk.url) +
          '" target="_blank" rel="noopener noreferrer">' +
          escapeHtml(lnk.label) +
          " ↗</a>";
      });
      if (item.kind === "paper" && item.bib_key) {
        linksHtml +=
          '<button type="button" class="rg-detail-link rg-detail-jump" data-bib-key="' +
          escapeHtml(item.bib_key) +
          '" data-title="' +
          escapeHtml(item.title) +
          '">Find in list ↓</button>';
      }

      let tagsHtml = "";
      (item.hubs || []).forEach(function (hid) {
        const h = hubById.get(hid);
        if (!h) return;
        const col = dark ? h.colorDark : h.colorLight;
        tagsHtml +=
          '<button type="button" class="rg-detail-tag" data-hub="' +
          escapeHtml(hid) +
          '" style="border-color:' + col + ';color:' + col + ';">' +
          escapeHtml(h.label) +
          "</button>";
      });

      detail.innerHTML =
        '<div class="rg-detail-head">' +
          '<div class="rg-detail-meta">' +
            '<span class="rg-kind-badge rg-kind-' + item.kind + '">' + kindLabel + "</span>" +
            '<span class="rg-detail-year">' + escapeHtml(yearStr) + "</span>" +
            (item.venue ? '<span class="rg-detail-venue">' + escapeHtml(item.venue) + "</span>" : "") +
          "</div>" +
          '<button type="button" class="rg-detail-close" aria-label="Close details">&times;</button>' +
        "</div>" +
        '<div class="rg-detail-title">' + escapeHtml(item.title) + "</div>" +
        (item.authors ? '<div class="rg-detail-authors">' + escapeHtml(item.authors) + "</div>" : "") +
        '<div class="rg-detail-tags">' + tagsHtml + "</div>" +
        (linksHtml ? '<div class="rg-detail-links">' + linksHtml + "</div>" : "");

      detail.hidden = false;

      detail.querySelector(".rg-detail-close").addEventListener("click", function () {
        showDetail(null);
        renderItemPanel();
      });

      detail.querySelectorAll(".rg-detail-tag").forEach(function (btn) {
        btn.addEventListener("click", function () {
          const hid = btn.getAttribute("data-hub");
          if (!expandedHubs.has(hid)) toggleHub(hid);
        });
      });

      const jumpBtn = detail.querySelector(".rg-detail-jump");
      if (jumpBtn) {
        jumpBtn.addEventListener("click", function () {
          const bibKey = jumpBtn.getAttribute("data-bib-key");
          const target = bibKey ? document.getElementById(bibKey) : null;
          if (target) {
            if (target.closest("li") && target.closest("li").style.display === "none") {
              if (searchInput) {
                searchInput.value = jumpBtn.getAttribute("data-title").slice(0, 40);
                searchInput.dispatchEvent(new Event("input"));
              }
            }
            target.scrollIntoView({ behavior: "smooth", block: "center" });
            target.classList.add("rg-highlight-flash");
            setTimeout(function () {
              target.classList.remove("rg-highlight-flash");
            }, 1800);
          } else if (searchInput) {
            searchInput.value = jumpBtn.getAttribute("data-title").slice(0, 40);
            searchInput.dispatchEvent(new Event("input"));
            searchInput.scrollIntoView({ behavior: "smooth", block: "center" });
          }
        });
      }
    }

    function hitTest(sx, sy) {
      const w = screenToWorld(sx, sy);

      let bestItem = null;
      let bestDist = Infinity;
      itemNodes.forEach(function (n) {
        if (!n.active || n.alpha < 0.3) return;
        const d = Math.hypot(w.x - n.x, w.y - n.y);
        const hitR = n.radius + 7 / camZoom;
        if (d < hitR && d < bestDist) {
          bestDist = d;
          bestItem = { type: "item", node: n };
        }
      });
      if (bestItem) return bestItem;

      for (let i = hubs.length - 1; i >= 0; i--) {
        const h = hubs[i];
        const r = hubRadius(h);
        const d = Math.hypot(w.x - h.x, w.y - h.y);
        if (d < r + 6 / camZoom) {
          return { type: "hub", node: h };
        }
      }
      return null;
    }

    function stepAndDraw() {
      const p = palette();
      const dark = isDark();
      animTime += reducedMotion ? 0 : 0.016;

      camX += (targetCamX - camX) * 0.12;
      camY += (targetCamY - camY) * 0.12;
      camZoom += (targetCamZoom - camZoom) * 0.12;

      // Animate hubs smoothly
      hubs.forEach(function (h) {
        if (draggingNode && draggingNode.type === "hub" && draggingNode.node === h) return;
        const driftX = reducedMotion ? 0 : Math.cos(animTime * 0.55 + h.phase) * 2.5;
        const driftY = reducedMotion ? 0 : Math.sin(animTime * 0.48 + h.phase) * 2.2;
        h.x += (h.tx + driftX - h.x) * 0.11;
        h.y += (h.ty + driftY - h.y) * 0.11;
      });

      // Animate item nodes smoothly
      itemNodes.forEach(function (n, id) {
        n.alpha += (n.targetAlpha - n.alpha) * 0.14;
        if (!n.active && n.alpha < 0.02) {
          itemNodes.delete(id);
          return;
        }
        if (draggingNode && draggingNode.type === "item" && draggingNode.node === n) return;
        const driftX = reducedMotion ? 0 : Math.cos(animTime * 0.9 + n.phase) * 1.1;
        const driftY = reducedMotion ? 0 : Math.sin(animTime * 0.8 + n.phase) * 1.1;
        n.x += (n.tx + driftX - n.x) * 0.13;
        n.y += (n.ty + driftY - n.y) * 0.13;
      });

      ctx.save();
      ctx.scale(dpr, dpr);

      // Clear & paint clean background
      ctx.fillStyle = p.bgEdge;
      ctx.fillRect(0, 0, width, height);

      const grad = ctx.createRadialGradient(
        width * 0.5, height * 0.46, 10,
        width * 0.5, height * 0.46, Math.max(width, height) * 0.62
      );
      grad.addColorStop(0, p.bgCenter);
      grad.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, width, height);

      // Subtle dot matrix
      const gridStep = 28 * Math.max(0.75, Math.min(1.25, camZoom));
      const offX = ((width / 2 - camX * camZoom) % gridStep + gridStep) % gridStep;
      const offY = ((height / 2 - camY * camZoom) % gridStep + gridStep) % gridStep;
      ctx.fillStyle = p.gridDot;
      for (let gx = offX; gx < width; gx += gridStep) {
        for (let gy = offY; gy < height; gy += gridStep) {
          ctx.fillRect(gx, gy, 1.4, 1.4);
        }
      }

      // Draw hub-to-hub edges (only in overview mode, or between selected hubs)
      hubEdges.forEach(function (e) {
        const a = hubById.get(e.source);
        const b = hubById.get(e.target);
        if (!a || !b) return;
        const sa = worldToScreen(a.x, a.y);
        const sb = worldToScreen(b.x, b.y);
        const bothActive = expandedHubs.has(a.id) && expandedHubs.has(b.id);
        const eitherHov =
          hoveredNode && hoveredNode.type === "hub" &&
          (hoveredNode.node.id === a.id || hoveredNode.node.id === b.id);

        if (expandedHubs.size > 0 && !bothActive) return;

        ctx.beginPath();
        const mx = (sa.x + sb.x) / 2;
        const my = (sa.y + sb.y) / 2;
        const dx = sb.x - sa.x;
        const dy = sb.y - sa.y;
        ctx.moveTo(sa.x, sa.y);
        ctx.quadraticCurveTo(mx - dy * 0.06, my + dx * 0.06, sb.x, sb.y);
        ctx.lineWidth = bothActive ? 2 : eitherHov ? Math.min(3.5, 1 + e.weight * 0.08) : Math.min(2.6, 0.7 + e.weight * 0.05);
        ctx.strokeStyle = bothActive ? p.bridgeEdge : eitherHov ? p.hubEdgeActive : p.hubEdge;
        ctx.globalAlpha = bothActive || eitherHov ? 0.85 : 0.42;
        ctx.stroke();
      });
      ctx.globalAlpha = 1;

      // Draw hub-to-item edges
      itemNodes.forEach(function (n) {
        const sn = worldToScreen(n.x, n.y);
        const matches = itemMatchesSearch(n.item);
        const isHov =
          (hoveredNode && hoveredNode.type === "item" && hoveredNode.node === n) ||
          hoveredFromPanelId === n.item.id;
        const isSel = selectedItem && selectedItem.id === n.item.id;
        const alpha = n.alpha * (matches ? (isHov || isSel ? 1 : 0.6) : 0.08);

        n.linkedHubs.forEach(function (hid) {
          const h = hubById.get(hid);
          if (!h) return;
          const sh = worldToScreen(h.x, h.y);
          ctx.beginPath();
          ctx.moveTo(sh.x, sh.y);
          ctx.lineTo(sn.x, sn.y);
          ctx.lineWidth = isHov || isSel ? 2.1 : n.isBridge ? 1.25 : 0.9;
          ctx.strokeStyle = n.isBridge
            ? p.bridgeEdge
            : n.item.kind === "talk"
            ? p.talkEdge
            : p.itemEdge;
          ctx.globalAlpha = alpha;
          ctx.stroke();
        });
      });
      ctx.globalAlpha = 1;

      // Draw item nodes
      itemNodes.forEach(function (n) {
        const sn = worldToScreen(n.x, n.y);
        if (sn.x < -30 || sn.x > width + 30 || sn.y < -30 || sn.y > height + 30) return;

        const matches = itemMatchesSearch(n.item);
        const isHov =
          (hoveredNode && hoveredNode.type === "item" && hoveredNode.node === n) ||
          hoveredFromPanelId === n.item.id;
        const isSel = selectedItem && selectedItem.id === n.item.id;
        const primaryHub = hubById.get(n.linkedHubs[0]);
        const fill =
          n.item.kind === "talk"
            ? p.talkFill
            : primaryHub
            ? dark
              ? primaryHub.colorDark
              : primaryHub.colorLight
            : "#3B82F6";

        const r = Math.max(
          3.4,
          (n.radius + (isHov || isSel ? 3.2 : 0)) * Math.max(0.76, Math.min(1.22, camZoom))
        );
        ctx.globalAlpha = n.alpha * (matches ? 1 : 0.14);

        if (n.isBridge || isHov || isSel) {
          ctx.beginPath();
          ctx.arc(sn.x, sn.y, r + 3.2, 0, Math.PI * 2);
          ctx.strokeStyle = isSel || isHov ? p.ringActive : p.bridgeRing;
          ctx.lineWidth = isSel || isHov ? 2.2 : 1.5;
          ctx.stroke();
        }

        if (n.item.kind === "talk") {
          ctx.beginPath();
          ctx.moveTo(sn.x, sn.y - r * 1.18);
          ctx.lineTo(sn.x + r * 1.18, sn.y);
          ctx.lineTo(sn.x, sn.y + r * 1.18);
          ctx.lineTo(sn.x - r * 1.18, sn.y);
          ctx.closePath();
          ctx.fillStyle = fill;
          ctx.fill();
          ctx.strokeStyle = p.talkStroke;
          ctx.lineWidth = 1.2;
          ctx.stroke();
        } else {
          ctx.beginPath();
          ctx.arc(sn.x, sn.y, r, 0, Math.PI * 2);
          ctx.fillStyle = fill;
          ctx.fill();
          ctx.strokeStyle = p.paperStroke;
          ctx.lineWidth = 1.1;
          ctx.stroke();
        }
      });
      ctx.globalAlpha = 1;

      // Draw keyword hubs (non-expanded hidden softly when focusing on 1+ selected hubs!)
      hubs.forEach(function (h) {
        const active = expandedHubs.has(h.id);
        const isHov = hoveredNode && hoveredNode.type === "hub" && hoveredNode.node === h;
        if (expandedHubs.size > 0 && !active) return;

        const sh = worldToScreen(h.x, h.y);
        const r = hubRadius(h) * Math.max(0.75, Math.min(1.18, camZoom));
        const col = dark ? h.colorDark : h.colorLight;
        const count = hubFilteredCount(h);

        // Soft halo glow
        if (dark || active || isHov) {
          const haloR = r * (active ? 1.85 : isHov ? 1.7 : 1.45);
          const hg = ctx.createRadialGradient(sh.x, sh.y, r * 0.4, sh.x, sh.y, haloR);
          hg.addColorStop(0, col + (active ? "4D" : isHov ? "40" : "28"));
          hg.addColorStop(1, col + "00");
          ctx.beginPath();
          ctx.arc(sh.x, sh.y, haloR, 0, Math.PI * 2);
          ctx.fillStyle = hg;
          ctx.fill();
        }

        // Solid hub circle
        ctx.beginPath();
        ctx.arc(sh.x, sh.y, r, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
        ctx.lineWidth = active ? 2.8 : isHov ? 2.4 : 1.6;
        ctx.strokeStyle = active ? p.ringActive : dark ? "rgba(255,255,255,0.35)" : "#FFFFFF";
        ctx.stroke();

        // Count inside hub
        ctx.fillStyle = p.countText;
        ctx.font =
          "700 " +
          Math.max(10.5, Math.round(r * 0.5)) +
          'px "JetBrains Mono", ui-monospace, monospace';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(count), sh.x, sh.y + 0.5);

        // Crisp pill label directly below hub (properly clamped roundRect!)
        const fontSize = Math.max(10.5, Math.min(12, 11.2));
        ctx.font =
          (active || isHov ? "700 " : "600 ") +
          fontSize +
          'px "Plus Jakarta Sans", "Inter", sans-serif';
        const tw = ctx.measureText(h.label).width;
        const px = 8;
        const py = 4;
        const pillW = tw + px * 2;
        const pillH = fontSize + py * 2;
        const ly = sh.y + r + 14;

        ctx.fillStyle = p.labelBg;
        roundRect(ctx, sh.x - pillW / 2, ly - pillH / 2, pillW, pillH, pillH / 2);
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = active ? col : p.labelBorder;
        ctx.stroke();

        ctx.fillStyle = p.labelText;
        ctx.fillText(h.label, sh.x, ly + 0.5);
      });

      ctx.restore();
      rafId = window.requestAnimationFrame(stepAndDraw);
    }

    function updateTooltip(hit, sx, sy) {
      if (!tooltip) return;
      if (!hit || draggingNode || panning) {
        tooltip.hidden = true;
        return;
      }

      if (hit.type === "hub") {
        const h = hit.node;
        const c = hubFilteredCount(h);
        const action = expandedHubs.has(h.id) ? "Click to collapse" : "Click to expand";
        tooltip.innerHTML =
          '<div class="rg-tip-title">' + escapeHtml(h.label) + "</div>" +
          '<div class="rg-tip-sub">' + c + " items · " + action + "</div>";
      } else {
        const it = hit.node.item;
        tooltip.innerHTML =
          '<div class="rg-tip-title">' + escapeHtml(it.title) + "</div>" +
          '<div class="rg-tip-sub">' +
          (it.kind === "talk" ? "Talk / Tutorial" : "Paper") +
          (it.year ? " · " + it.year : "") +
          (it.venue ? " · " + escapeHtml(it.venue) : "") +
          "</div>";
      }

      tooltip.hidden = false;
      const tipW = tooltip.offsetWidth || 240;
      const tipH = tooltip.offsetHeight || 54;
      const left = Math.min(Math.max(10, sx + 14), width - tipW - 10);
      const top = sy - tipH - 14 < 10 ? sy + 18 : sy - tipH - 14;
      tooltip.style.left = left + "px";
      tooltip.style.top = top + "px";
    }

    function getCanvasPoint(evt) {
      const rect = canvas.getBoundingClientRect();
      return { x: evt.clientX - rect.left, y: evt.clientY - rect.top };
    }

    canvas.addEventListener("pointerdown", function (e) {
      const pt = getCanvasPoint(e);
      pointerDownPos = pt;
      pointerLastPos = pt;
      pointerMoved = false;
      canvas.setPointerCapture(e.pointerId);

      const hit = hitTest(pt.x, pt.y);
      if (hit) {
        draggingNode = hit;
      } else {
        panning = true;
      }
      canvas.style.cursor = "grabbing";
    });

    canvas.addEventListener("pointermove", function (e) {
      const pt = getCanvasPoint(e);
      const dx = pt.x - pointerLastPos.x;
      const dy = pt.y - pointerLastPos.y;
      if (Math.hypot(pt.x - pointerDownPos.x, pt.y - pointerDownPos.y) > 4) {
        pointerMoved = true;
      }

      if (draggingNode) {
        const w = screenToWorld(pt.x, pt.y);
        draggingNode.node.x = w.x;
        draggingNode.node.y = w.y;
        draggingNode.node.tx = w.x;
        draggingNode.node.ty = w.y;
        updateTooltip(null, pt.x, pt.y);
      } else if (panning) {
        camX -= dx / camZoom;
        camY -= dy / camZoom;
        targetCamX = camX;
        targetCamY = camY;
        updateTooltip(null, pt.x, pt.y);
      } else {
        const hit = hitTest(pt.x, pt.y);
        hoveredNode = hit;
        canvas.style.cursor = hit ? "pointer" : "grab";
        updateTooltip(hit, pt.x, pt.y);
      }
      pointerLastPos = pt;
    });

    canvas.addEventListener("pointerup", function (e) {
      const pt = getCanvasPoint(e);
      if (!pointerMoved) {
        const hit = hitTest(pt.x, pt.y);
        if (hit) {
          if (hit.type === "hub") {
            toggleHub(hit.node.id);
          } else {
            showDetail(hit.node.item);
            renderItemPanel();
          }
        } else {
          showDetail(null);
          renderItemPanel();
        }
      }
      draggingNode = null;
      panning = false;
      canvas.style.cursor = hoveredNode ? "pointer" : "grab";
    });

    canvas.addEventListener("pointerleave", function () {
      hoveredNode = null;
      if (tooltip) tooltip.hidden = true;
    });

    canvas.addEventListener(
      "wheel",
      function (e) {
        if (!e.ctrlKey && !e.metaKey) return;
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.15 : 0.87;
        targetCamZoom = Math.max(0.5, Math.min(2.2, targetCamZoom * factor));
        updateZoomLabel(targetCamZoom);
      },
      { passive: false }
    );

    // Control buttons
    if (btnPapers) {
      btnPapers.addEventListener("click", function () {
        showPapers = !showPapers;
        btnPapers.classList.toggle("active", showPapers);
        btnPapers.setAttribute("aria-pressed", String(showPapers));
        rebuildExpandedItems();
        buildChips();
      });
    }

    if (btnTalks) {
      btnTalks.addEventListener("click", function () {
        showTalks = !showTalks;
        btnTalks.classList.toggle("active", showTalks);
        btnTalks.setAttribute("aria-pressed", String(showTalks));
        rebuildExpandedItems();
        buildChips();
      });
    }

    if (btnRecent) {
      btnRecent.addEventListener("click", function () {
        recentOnly = !recentOnly;
        btnRecent.classList.toggle("active", recentOnly);
        btnRecent.setAttribute("aria-pressed", String(recentOnly));
        rebuildExpandedItems();
        buildChips();
      });
    }

    if (btnReset) {
      btnReset.addEventListener("click", function () {
        expandedHubs.clear();
        showPapers = true;
        showTalks = true;
        recentOnly = false;
        if (btnPapers) {
          btnPapers.classList.add("active");
          btnPapers.setAttribute("aria-pressed", "true");
        }
        if (btnTalks) {
          btnTalks.classList.add("active");
          btnTalks.setAttribute("aria-pressed", "true");
        }
        if (btnRecent) {
          btnRecent.classList.remove("active");
          btnRecent.setAttribute("aria-pressed", "false");
        }
        showDetail(null);
        targetCamX = 0;
        targetCamY = 0;
        targetCamZoom = 1;
        updateZoomLabel(1);
        layoutHubs();
        rebuildExpandedItems();
        buildChips();
      });
    }

    if (btnZoomIn) {
      btnZoomIn.addEventListener("click", function () {
        targetCamZoom = Math.min(2.2, targetCamZoom * 1.2);
        updateZoomLabel(targetCamZoom);
      });
    }

    if (btnZoomOut) {
      btnZoomOut.addEventListener("click", function () {
        targetCamZoom = Math.max(0.5, targetCamZoom * 0.83);
        updateZoomLabel(targetCamZoom);
      });
    }

    if (searchInput) {
      searchInput.addEventListener("input", function () {
        searchQuery = searchInput.value.trim().toLowerCase();
        renderItemPanel();
      });
    }

    // React cleanly to Light / Night mode toggles
    const themeObserver = new MutationObserver(function () {
      updateChips();
      if (selectedItem) showDetail(selectedItem);
    });
    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme"],
    });

    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(function () {
        resize();
      });
      ro.observe(canvasWrap);
    } else {
      window.addEventListener("resize", resize);
    }

    fetch(dataUrl)
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function (data) {
        hubs = (data.hubs || []).map(function (h) {
          return Object.assign({}, h, { x: undefined, y: undefined, tx: 0, ty: 0, phase: 0 });
        });
        hubs.forEach(function (h) {
          hubById.set(h.id, h);
        });
        hubEdges = data.hubEdges || [];
        items = data.items || [];

        resize();
        layoutHubs();
        buildChips();
        updateStatus();

        if (rafId) window.cancelAnimationFrame(rafId);
        rafId = window.requestAnimationFrame(stepAndDraw);
      })
      .catch(function () {
        if (statusEl) statusEl.textContent = "Unable to load research map data.";
      });
  });
})();
