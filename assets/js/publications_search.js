document.addEventListener("DOMContentLoaded", function () {
  const searchInput = document.getElementById("pub-search-input");
  const clearBtn = document.getElementById("pub-search-clear");
  const countEl = document.getElementById("pub-result-count");
  const emptyEl = document.getElementById("pub-empty-state");
  const resetEmptyBtn = document.getElementById("pub-empty-reset");
  const yearPills = Array.from(document.querySelectorAll(".pub-year-pill"));
  const pubRoot = document.querySelector(".publications");

  if (!searchInput || !pubRoot) return;

  // Group each h2.year heading with its following bibliography list
  const sections = [];
  const headings = Array.from(pubRoot.querySelectorAll("h2.year"));
  headings.forEach(function (heading) {
    const year = heading.textContent.trim();
    const list = heading.nextElementSibling;
    if (!list || list.tagName !== "OL") return;
    const items = Array.from(list.querySelectorAll(":scope > li"));
    // Hide completely empty years by default (e.g. if a year has 0 entries)
    if (items.length === 0) {
      heading.style.display = "none";
      list.style.display = "none";
      return;
    }
    const indexed = items.map(function (li) {
      return {
        el: li,
        text: (li.textContent + " " + year).toLowerCase().replace(/\s+/g, " "),
      };
    });
    sections.push({ heading: heading, list: list, year: year, items: indexed });
  });

  const totalCount = sections.reduce(function (sum, s) {
    return sum + s.items.length;
  }, 0);

  let activeYear = "all";

  // Disable year pills that have no publications
  const populatedYears = new Set(sections.map(function (s) { return s.year; }));
  yearPills.forEach(function (pill) {
    const y = pill.getAttribute("data-year");
    if (y !== "all" && !populatedYears.has(y)) {
      pill.style.display = "none";
    }
  });

  function applyFilters() {
    const rawQuery = searchInput.value.trim().toLowerCase();
    const terms = rawQuery ? rawQuery.split(/\s+/) : [];
    let visibleCount = 0;

    if (clearBtn) {
      clearBtn.hidden = rawQuery.length === 0;
    }

    sections.forEach(function (sec) {
      const yearMatches = activeYear === "all" || sec.year === activeYear;
      let secVisible = 0;

      sec.items.forEach(function (item) {
        const queryMatches =
          terms.length === 0 ||
          terms.every(function (t) {
            return item.text.indexOf(t) !== -1;
          });
        const show = yearMatches && queryMatches;
        item.el.style.display = show ? "" : "none";
        if (show) {
          secVisible += 1;
          visibleCount += 1;
        }
      });

      sec.heading.style.display = secVisible > 0 ? "" : "none";
      sec.list.style.display = secVisible > 0 ? "" : "none";
    });

    if (countEl) {
      if (terms.length === 0 && activeYear === "all") {
        countEl.textContent = totalCount + " publications";
      } else {
        countEl.textContent =
          "Showing " + visibleCount + " of " + totalCount + " publications";
      }
    }

    if (emptyEl) {
      emptyEl.hidden = visibleCount > 0;
    }
  }

  function setYear(year) {
    activeYear = year;
    yearPills.forEach(function (pill) {
      const isActive = pill.getAttribute("data-year") === year;
      pill.classList.toggle("active", isActive);
      pill.setAttribute("aria-pressed", isActive ? "true" : "false");
    });
    applyFilters();
  }

  function resetAll() {
    searchInput.value = "";
    setYear("all");
    searchInput.focus();
  }

  searchInput.addEventListener("input", applyFilters);

  if (clearBtn) {
    clearBtn.addEventListener("click", function () {
      searchInput.value = "";
      applyFilters();
      searchInput.focus();
    });
  }

  if (resetEmptyBtn) {
    resetEmptyBtn.addEventListener("click", resetAll);
  }

  yearPills.forEach(function (pill) {
    pill.addEventListener("click", function () {
      setYear(pill.getAttribute("data-year"));
    });
  });

  // Keyboard shortcuts: "/" focuses search, "Escape" clears query
  document.addEventListener("keydown", function (e) {
    if (
      e.key === "/" &&
      document.activeElement !== searchInput &&
      !/^(INPUT|TEXTAREA|SELECT)$/.test((document.activeElement || {}).tagName || "")
    ) {
      e.preventDefault();
      searchInput.focus();
    } else if (e.key === "Escape" && document.activeElement === searchInput) {
      searchInput.value = "";
      applyFilters();
      searchInput.blur();
    }
  });

  applyFilters();
});
