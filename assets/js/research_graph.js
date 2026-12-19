(function () {
  "use strict";

  document.addEventListener("DOMContentLoaded", function () {
    const root = document.getElementById("rg-root");
    if (!root) return;

    const canvas = document.getElementById("rg-canvas");
    const canvasWrap = document.getElementById("rg-canvas-wrap");
    const tooltip = document.getElementById("rg-tooltip");
    const detail = document.getElementById("rg-detail");
    const chipsWrap = document.getElementById("rg-keyword-chips");
    const statusEl = document.getElementById("rg-status");
    const btnPapers = document.getElementById("rg-toggle-papers");
    const btnTalks = document.getElementById("rg-toggle-talks");
    const btnRecent = document.getElementById("rg-toggle-recent");
    const btnExpandAll = document.getElementById("rg-expand-all");
    const btnReset = document.getElementById("rg-reset");
    const btnZoomIn = document.getElementById("rg-zoom-in");
    const btnZoomOut = document.getElementById("rg-zoom-out");
    const btnTall = document.getElementById("rg-toggle-tall");
    const searchInput = document.getElementById("pub-search-input");

    if (!canvas || !canvasWrap) return;
    const ctx = canvas.getContext("2d");
    const dataUrl = root.getAttribute("data-graph-url");
    if (!dataUrl) return;

    const reducedMotion =
      window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let width = 800;
    let height = 430;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    // State
    let graphData = null;
    let hubs = [];
    let hubById = new Map();
    let hubEdges = [];
    let items = [];
    let itemNodes = new Map(); // id -> animated node state

    const expandedHubs = new Set();
    let showPapers = true;
    let showTalks = true;
    let recentOnly = false;
    let hoveredNode = null;
    let selectedItem = null;
    let searchQuery = "";
    let allExpanded = false;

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
          bgCenter: "rgba(30, 58, 138, 0.22)",
          bgEdge: "#0B1120",
          gridDot: "rgba(148, 163, 184, 0.10)",
          hubEdge: "rgba(148, 163, 184, 0.22)",
          hubEdgeActive: "rgba(96, 165, 250, 0.55)",
          itemEdge: "rgba(96, 165, 250, 0.26)",
          talkEdge: "rgba(251, 191, 36, 0.34)",
          bridgeEdge: "rgba(52, 211, 153, 0.55)",
          bridgeRing: "#34D399",
          talkFill: "#FBBF24",
          talkStroke: "#FEF3C7",
          paperStroke: "rgba(255, 255, 255, 0.45)",
          labelBg: "rgba(11, 17, 32, 0.78)",
          labelText: "#F1F5F9",
          labelMuted: "#94A3B8",
          countText: "#0B1120",
          ringActive: "#FFFFFF",
        };
      }
      return {
        bgCenter: "rgba(37, 99, 235, 0.06)",
        bgEdge: "#F8FAFC",
        gridDot: "rgba(15, 23, 42, 0.07)",
        hubEdge: "rgba(100, 116, 139, 0.22)",
        hubEdgeActive: "rgba(29, 78, 216, 0.42)",
        itemEdge: "rgba(37, 99, 235, 0.24)",
        talkEdge: "rgba(217, 119, 6, 0.36)",
        bridgeEdge: "rgba(5, 150, 105, 0.52)",
        bridgeRing: "#059669",
        talkFill: "#D97706",
        talkStroke: "#FFFFFF",
        paperStroke: "#FFFFFF",
        labelBg: "rgba(255, 255, 255, 0.88)",
        labelText: "#0F172A",
        labelMuted: "#475569",
        countText: "#FFFFFF",
        ringActive: "#0F172A",
      };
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
      if (hubs.length > 0 && expandedHubs.size === 0 && !draggingNode) {
        layoutHubs();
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
      const hay = (it.title + " " + it.authors + " " + it.venue + " " + (it.year || "")).toLowerCase();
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

    function layoutHubs() {
      const n = hubs.length;
      if (!n) return;
      const rx = Math.min(width * 0.36, 305);
      const ry = Math.min(height * 0.35, 148);
      for (let i = 0; i < n; i++) {
        const h = hubs[i];
        const angle = (i / n) * Math.PI * 2 - Math.PI / 2;
        const ringBoost = i % 2 === 0 ? 1.0 : 0.78;
        h.tx = Math.cos(angle) * rx * ringBoost;
        h.ty = Math.sin(angle) * ry * ringBoost;
        if (h.x === undefined) {
          h.x = h.tx;
          h.y = h.ty;
        }
        h.phase = i * 1.13;
      }
    }

    function hubRadius(hub) {
      const c = hubFilteredCount(hub);
      return Math.max(15, Math.min(34, 13 + Math.sqrt(c) * 2.1));
    }

    function rebuildExpandedItems() {
      const activeIds = new Set();

      if (expandedHubs.size === 0) {
        itemNodes.forEach(function (node) {
          node.targetAlpha = 0;
          node.active = false;
        });
        updateStatus();
        updateChips();
        return;
      }

      // Compute visible items linked to at least one expanded hub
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
            vx: 0,
            vy: 0,
            alpha: 0,
            targetAlpha: 1,
            radius: it.kind === "talk" ? 6.5 : it.year && it.year >= 2025 ? 5.6 : 4.5,
            active: true,
            linkedHubs: linked,
            isBridge: linked.length >= 2,
            phase: (Math.random() * Math.PI * 2),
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

      // Mark non-matching nodes fading out
      itemNodes.forEach(function (node, id) {
        if (!activeIds.has(id)) {
          node.active = false;
          node.targetAlpha = 0;
        }
      });

      // Position non-bridge nodes in neat concentric sunflower rings around their hub
      hubMembers.forEach(function (members, hid) {
        const h = hubById.get(hid);
        if (!h) return;
        // Sort talks first, then newest papers first
        members.sort(function (a, b) {
          if (a.item.kind !== b.item.kind) return a.item.kind === "talk" ? -1 : 1;
          return (b.item.year || 0) - (a.item.year || 0);
        });
        const baseR = hubRadius(h) + 26;
        const golden = 2.3999632297; // golden angle
        members.forEach(function (node, idx) {
          const r = baseR + Math.sqrt(idx) * (members.length > 40 ? 15.5 : 17.5);
          const theta = idx * golden + (h.phase || 0);
          node.tx = h.tx + Math.cos(theta) * r;
          node.ty = h.ty + Math.sin(theta) * r;
        });
      });

      // Position bridge nodes smoothly near the centroid of their linked hubs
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
        const r = 14 + Math.sqrt(idx) * 14;
        const theta = idx * 2.3999632297;
        node.tx = cx + Math.cos(theta) * r;
        node.ty = cy + Math.sin(theta) * r;
      });

      // Re-fit camera gently when expanding a single hub or toggling Expand All
      fitActiveView();
      updateStatus();
      updateChips();
    }

    function fitActiveView() {
      if (expandedHubs.size === 0) {
        targetCamX = 0;
        targetCamY = 0;
        targetCamZoom = 1;
        return;
      }

      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      expandedHubs.forEach(function (hid) {
        const h = hubById.get(hid);
        if (!h) return;
        minX = Math.min(minX, h.tx - 45);
        maxX = Math.max(maxX, h.tx + 45);
        minY = Math.min(minY, h.ty - 45);
        maxY = Math.max(maxY, h.ty + 45);
      });
      itemNodes.forEach(function (n) {
        if (!n.active) return;
        minX = Math.min(minX, n.tx - 16);
        maxX = Math.max(maxX, n.tx + 16);
        minY = Math.min(minY, n.ty - 16);
        maxY = Math.max(maxY, n.ty + 16);
      });

      if (!isFinite(minX)) return;
      const bw = Math.max(120, maxX - minX);
      const bh = Math.max(120, maxY - minY);
      const pad = 1.18;
      const z = Math.min((width / (bw * pad)), (height / (bh * pad)));
      targetCamX = (minX + maxX) / 2;
      targetCamY = (minY + maxY) / 2;
      targetCamZoom = Math.max(0.38, Math.min(1.35, z));
    }

    function toggleHub(hid) {
      if (expandedHubs.has(hid)) {
        expandedHubs.delete(hid);
      } else {
        expandedHubs.add(hid);
      }
      allExpanded = expandedHubs.size === hubs.length;
      if (btnExpandAll) {
        btnExpandAll.textContent = allExpanded ? "Collapse" : "Expand All";
      }
      rebuildExpandedItems();
    }

    function updateStatus() {
      if (!statusEl) return;
      if (expandedHubs.size === 0) {
        const visCount = items.filter(itemVisible).length;
        statusEl.textContent = hubs.length + " areas · " + visCount + " items (click a keyword to expand)";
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
      let msg = expandedHubs.size + " selected · " + activeCount + " items";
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

    function escapeHtml(s) {
      return String(s || "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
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

      // Check active item nodes first (top layer)
      let bestItem = null;
      let bestDist = Infinity;
      itemNodes.forEach(function (n) {
        if (!n.active || n.alpha < 0.3) return;
        const dx = w.x - n.x;
        const dy = w.y - n.y;
        const d = Math.hypot(dx, dy);
        const hitR = n.radius + 7 / camZoom;
        if (d < hitR && d < bestDist) {
          bestDist = d;
          bestItem = { type: "item", node: n };
        }
      });
      if (bestItem) return bestItem;

      // Then check hubs
      for (let i = hubs.length - 1; i >= 0; i--) {
        const h = hubs[i];
        const r = hubRadius(h);
        const d = Math.hypot(w.x - h.x, w.y - h.y);
        if (d < r + 5 / camZoom) {
          return { type: "hub", node: h };
        }
      }
      return null;
    }

    function stepAndDraw() {
      const p = palette();
      const dark = isDark();
      const dt = reducedMotion ? 0 : 0.016;
      animTime += dt;

      // Smooth camera interpolation
      camX += (targetCamX - camX) * 0.1;
      camY += (targetCamY - camY) * 0.1;
      camZoom += (targetCamZoom - camZoom) * 0.1;

      // Animate hubs
      hubs.forEach(function (h) {
        if (draggingNode && draggingNode.type === "hub" && draggingNode.node === h) return;
        const driftX = reducedMotion ? 0 : Math.cos(animTime * 0.55 + h.phase) * 4.2;
        const driftY = reducedMotion ? 0 : Math.sin(animTime * 0.48 + h.phase) * 3.8;
        h.x += (h.tx + driftX - h.x) * 0.09;
        h.y += (h.ty + driftY - h.y) * 0.09;
      });

      // Animate item nodes
      itemNodes.forEach(function (n, id) {
        n.alpha += (n.targetAlpha - n.alpha) * 0.13;
        if (!n.active && n.alpha < 0.02) {
          itemNodes.delete(id);
          return;
        }
        if (draggingNode && draggingNode.type === "item" && draggingNode.node === n) return;
        const driftX = reducedMotion ? 0 : Math.cos(animTime * 0.9 + n.phase) * 1.4;
        const driftY = reducedMotion ? 0 : Math.sin(animTime * 0.8 + n.phase) * 1.4;
        n.x += (n.tx + driftX - n.x) * 0.12;
        n.y += (n.ty + driftY - n.y) * 0.12;
      });

      // Background
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.fillStyle = p.bgEdge;
      ctx.fillRect(0, 0, width, height);

      // Subtle radial glow
      const grad = ctx.createRadialGradient(
        width * 0.5, height * 0.46, 10,
        width * 0.5, height * 0.46, Math.max(width, height) * 0.65
      );
      grad.addColorStop(0, p.bgCenter);
      grad.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, width, height);

      // Subtle dot matrix grid
      const gridStep = 28 * Math.max(0.7, Math.min(1.3, camZoom));
      const offX = ((width / 2 - camX * camZoom) % gridStep + gridStep) % gridStep;
      const offY = ((height / 2 - camY * camZoom) % gridStep + gridStep) % gridStep;
      ctx.fillStyle = p.gridDot;
      for (let gx = offX; gx < width; gx += gridStep) {
        for (let gy = offY; gy < height; gy += gridStep) {
          ctx.fillRect(gx, gy, 1.5, 1.5);
        }
      }

      // Draw hub-to-hub edges
      hubEdges.forEach(function (e) {
        const a = hubById.get(e.source);
        const b = hubById.get(e.target);
        if (!a || !b) return;
        const sa = worldToScreen(a.x, a.y);
        const sb = worldToScreen(b.x, b.y);
        const isActive = expandedHubs.has(a.id) || expandedHubs.has(b.id);
        const bothActive = expandedHubs.has(a.id) && expandedHubs.has(b.id);
        const dimmed = expandedHubs.size > 0 && !isActive;

        ctx.beginPath();
        const mx = (sa.x + sb.x) / 2;
        const my = (sa.y + sb.y) / 2;
        const dx = sb.x - sa.x;
        const dy = sb.y - sa.y;
        ctx.moveTo(sa.x, sa.y);
        ctx.quadraticCurveTo(mx - dy * 0.08, my + dx * 0.08, sb.x, sb.y);
        ctx.lineWidth = Math.min(3.5, 0.6 + e.weight * 0.06);
        ctx.strokeStyle = bothActive
          ? p.bridgeEdge
          : isActive
          ? p.hubEdgeActive
          : p.hubEdge;
        ctx.globalAlpha = dimmed ? 0.14 : 0.72;
        ctx.stroke();
      });
      ctx.globalAlpha = 1;

      // Draw hub-to-item edges
      itemNodes.forEach(function (n) {
        const sn = worldToScreen(n.x, n.y);
        const matches = itemMatchesSearch(n.item);
        const isHov = hoveredNode && hoveredNode.type === "item" && hoveredNode.node === n;
        const isSel = selectedItem && selectedItem.id === n.item.id;
        const edgeAlpha = n.alpha * (matches ? 1 : 0.12) * (isHov || isSel ? 1 : 0.8);

        n.linkedHubs.forEach(function (hid) {
          const h = hubById.get(hid);
          if (!h) return;
          const sh = worldToScreen(h.x, h.y);
          ctx.beginPath();
          ctx.moveTo(sh.x, sh.y);
          ctx.lineTo(sn.x, sn.y);
          ctx.lineWidth = isHov || isSel ? 1.8 : n.isBridge ? 1.25 : 0.9;
          ctx.strokeStyle = n.isBridge
            ? p.bridgeEdge
            : n.item.kind === "talk"
            ? p.talkEdge
            : p.itemEdge;
          ctx.globalAlpha = edgeAlpha;
          ctx.stroke();
        });
      });
      ctx.globalAlpha = 1;

      // Draw item nodes
      itemNodes.forEach(function (n) {
        const sn = worldToScreen(n.x, n.y);
        if (sn.x < -30 || sn.x > width + 30 || sn.y < -30 || sn.y > height + 30) return;

        const matches = itemMatchesSearch(n.item);
        const isHov = hoveredNode && hoveredNode.type === "item" && hoveredNode.node === n;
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

        const r = Math.max(3, (n.radius + (isHov || isSel ? 2.5 : 0)) * Math.max(0.72, Math.min(1.25, camZoom)));
        ctx.globalAlpha = n.alpha * (matches ? 1 : 0.15);

        if (n.isBridge || isHov || isSel) {
          ctx.beginPath();
          ctx.arc(sn.x, sn.y, r + 3.2, 0, Math.PI * 2);
          ctx.strokeStyle = isSel ? p.ringActive : p.bridgeRing;
          ctx.lineWidth = isSel ? 2 : 1.5;
          ctx.stroke();
        }

        if (n.item.kind === "talk") {
          // Diamond shape for talks/tutorials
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
          // Circle for papers
          ctx.beginPath();
          ctx.arc(sn.x, sn.y, r, 0, Math.PI * 2);
          ctx.fillStyle = fill;
          ctx.fill();
          ctx.strokeStyle = p.paperStroke;
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      });
      ctx.globalAlpha = 1;

      // Draw keyword hubs
      hubs.forEach(function (h) {
        const sh = worldToScreen(h.x, h.y);
        const r = hubRadius(h) * Math.max(0.68, Math.min(1.25, camZoom));
        const col = dark ? h.colorDark : h.colorLight;
        const active = expandedHubs.has(h.id);
        const isHov = hoveredNode && hoveredNode.type === "hub" && hoveredNode.node === h;
        const dimmed = expandedHubs.size > 0 && !active && !isHov;
        const count = hubFilteredCount(h);

        ctx.globalAlpha = dimmed ? 0.38 : 1;

        // Soft glow halo in dark mode or active/hover
        if (dark || active || isHov) {
          const haloR = r * (active ? 1.9 : isHov ? 1.75 : 1.5);
          const hg = ctx.createRadialGradient(sh.x, sh.y, r * 0.5, sh.x, sh.y, haloR);
          hg.addColorStop(0, col + (active ? "55" : isHov ? "44" : "2B"));
          hg.addColorStop(1, col + "00");
          ctx.beginPath();
          ctx.arc(sh.x, sh.y, haloR, 0, Math.PI * 2);
          ctx.fillStyle = hg;
          ctx.fill();
        }

        // Hub body
        ctx.beginPath();
        ctx.arc(sh.x, sh.y, r, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
        ctx.lineWidth = active ? 2.8 : isHov ? 2.2 : 1.5;
        ctx.strokeStyle = active ? p.ringActive : dark ? "rgba(255,255,255,0.28)" : "#FFFFFF";
        ctx.stroke();

        // Count inside hub
        ctx.fillStyle = p.countText;
        ctx.font = '700 ' + Math.max(10, Math.round(r * 0.52)) + 'px "JetBrains Mono", ui-monospace, monospace';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(count), sh.x, sh.y + 0.5);

        // Hub label pill below node
        const fontSize = Math.max(10.5, Math.min(12.5, 11.5 * Math.sqrt(Math.max(0.75, camZoom))));
        ctx.font = (active ? "700 " : "600 ") + fontSize.toFixed(1) + 'px "Plus Jakarta Sans", "Inter", sans-serif';
        const tw = ctx.measureText(h.label).width;
        const px = 7;
        const py = 3;
        const ly = sh.y + r + 11;

        ctx.fillStyle = p.labelBg;
        roundRect(ctx, sh.x - tw / 2 - px, ly - fontSize / 2 - py, tw + px * 2, fontSize + py * 2, 999);
        ctx.fill();

        ctx.fillStyle = dimmed ? p.labelMuted : p.labelText;
        ctx.fillText(h.label, sh.x, ly + 0.5);
      });

      ctx.globalAlpha = 1;
      ctx.restore();

      rafId = window.requestAnimationFrame(stepAndDraw);
    }

    function roundRect(context, x, y, w, h, r) {
      context.beginPath();
      context.moveTo(x + r, y);
      context.arcTo(x + w, y, x + w, y + h, r);
      context.arcTo(x + w, y + h, x, y + h, r);
      context.arcTo(x, y + h, x, y, r);
      context.arcTo(x, y, x + w, y, r);
      context.closePath();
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
          (it.kind === "talk" ? "Talk/Tutorial" : "Paper") +
          (it.year ? " · " + it.year : "") +
          (it.venue ? " · " + escapeHtml(it.venue.slice(0, 48)) : "") +
          "</div>";
      }

      tooltip.hidden = false;
      const tipW = tooltip.offsetWidth || 220;
      const tipH = tooltip.offsetHeight || 52;
      const left = Math.min(Math.max(8, sx + 14), width - tipW - 8);
      const top = sy - tipH - 12 < 8 ? sy + 16 : sy - tipH - 12;
      tooltip.style.left = left + "px";
      tooltip.style.top = top + "px";
    }

    function getCanvasPoint(evt) {
      const rect = canvas.getBoundingClientRect();
      return {
        x: evt.clientX - rect.left,
        y: evt.clientY - rect.top,
      };
    }

    // Pointer events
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
          }
        } else {
          showDetail(null);
        }
      } else if (draggingNode && draggingNode.type === "hub") {
        // Re-orbit its child nodes around its new dragged location
        rebuildExpandedItems();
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
        // Only zoom when ctrl/meta is held or pointer is already interacting with expanded graph
        if (!e.ctrlKey && !e.metaKey && expandedHubs.size === 0) return;
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.12 : 0.89;
        targetCamZoom = Math.max(0.35, Math.min(2.6, targetCamZoom * factor));
      },
      { passive: false }
    );

    // Controls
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

    if (btnExpandAll) {
      btnExpandAll.addEventListener("click", function () {
        if (expandedHubs.size === hubs.length) {
          expandedHubs.clear();
          allExpanded = false;
          btnExpandAll.textContent = "Expand All";
        } else {
          hubs.forEach(function (h) { expandedHubs.add(h.id); });
          allExpanded = true;
          btnExpandAll.textContent = "Collapse";
        }
        rebuildExpandedItems();
      });
    }

    if (btnReset) {
      btnReset.addEventListener("click", function () {
        expandedHubs.clear();
        allExpanded = false;
        showPapers = true;
        showTalks = true;
        recentOnly = false;
        if (btnPapers) btnPapers.classList.add("active");
        if (btnTalks) btnTalks.classList.add("active");
        if (btnRecent) btnRecent.classList.remove("active");
        if (btnExpandAll) btnExpandAll.textContent = "Expand All";
        showDetail(null);
        layoutHubs();
        targetCamX = 0;
        targetCamY = 0;
        targetCamZoom = 1;
        rebuildExpandedItems();
        buildChips();
      });
    }

    if (btnZoomIn) {
      btnZoomIn.addEventListener("click", function () {
        targetCamZoom = Math.min(2.6, targetCamZoom * 1.25);
      });
    }

    if (btnZoomOut) {
      btnZoomOut.addEventListener("click", function () {
        targetCamZoom = Math.max(0.35, targetCamZoom * 0.8);
      });
    }

    if (btnTall) {
      btnTall.addEventListener("click", function () {
        const tall = canvasWrap.classList.toggle("rg-tall");
        btnTall.textContent = tall ? "Compact" : "Taller";
        btnTall.setAttribute("aria-pressed", String(tall));
        resize();
        fitActiveView();
      });
    }

    // Sync with publications search bar
    if (searchInput) {
      searchInput.addEventListener("input", function () {
        searchQuery = searchInput.value.trim().toLowerCase();
      });
    }

    // React to Light / Night mode toggles immediately
    const themeObserver = new MutationObserver(function () {
      updateChips();
      if (selectedItem) showDetail(selectedItem);
    });
    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme"],
    });

    // Responsive resize observer
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(function () {
        resize();
      });
      ro.observe(canvasWrap);
    } else {
      window.addEventListener("resize", resize);
    }

    // Load data and start
    fetch(dataUrl)
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function (data) {
        graphData = data;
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
        if (statusEl) {
          statusEl.textContent = "Unable to load research graph data.";
        }
      });
  });
})();
