// Has to be in the head tag, otherwise a flicker effect will occur.

let getCurrentTheme = () => {
  return document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
};

let toggleTheme = () => {
  let nextTheme = getCurrentTheme() === "dark" ? "light" : "dark";
  setTheme(nextTheme, true);
};

let updateThemeColorMeta = (theme) => {
  let meta = document.querySelector('meta[name="theme-color"]');
  if (meta) {
    meta.setAttribute("content", theme === "dark" ? "#0B1120" : "#FAFAFC");
  }
};

let updateToggleLabel = (theme) => {
  let btn = document.getElementById("light-toggle");
  if (!btn) return;
  let label = theme === "dark" ? "Switch to light mode" : "Switch to night mode";
  btn.setAttribute("title", label);
  btn.setAttribute("aria-label", label);
  btn.setAttribute("aria-pressed", theme === "dark" ? "true" : "false");
};

let setTheme = (theme, animate = false) => {
  let resolved = theme === "dark" ? "dark" : "light";

  if (animate) {
    transTheme();
  }
  setHighlight(resolved);

  document.documentElement.setAttribute("data-theme", resolved);
  updateThemeColorMeta(resolved);
  updateToggleLabel(resolved);

  try {
    localStorage.setItem("theme", resolved);
  } catch (e) {
    // Ignore storage errors (e.g. private browsing)
  }

  // Updates the background of medium-zoom overlay.
  if (typeof medium_zoom !== "undefined") {
    medium_zoom.update({
      background:
        getComputedStyle(document.documentElement).getPropertyValue("--global-bg-color") + "ee",
    });
  }
};

let setHighlight = (theme) => {
  let lightEl = document.getElementById("highlight_theme_light");
  let darkEl = document.getElementById("highlight_theme_dark");
  if (!lightEl || !darkEl) return;

  if (theme === "dark") {
    lightEl.media = "none";
    darkEl.media = "";
  } else {
    darkEl.media = "none";
    lightEl.media = "";
  }
};

let transTheme = () => {
  document.documentElement.classList.add("transition");
  window.setTimeout(() => {
    document.documentElement.classList.remove("transition");
  }, 320);
};

let initTheme = () => {
  let savedTheme = null;
  try {
    savedTheme = localStorage.getItem("theme");
  } catch (e) {
    savedTheme = null;
  }

  if (savedTheme !== "dark" && savedTheme !== "light") {
    const prefersDark =
      window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    savedTheme = prefersDark ? "dark" : "light";
  }

  setTheme(savedTheme, false);
};

initTheme();
