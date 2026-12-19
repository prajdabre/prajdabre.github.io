document.addEventListener("DOMContentLoaded", function () {
  const mode_toggle = document.getElementById("light-toggle");
  if (!mode_toggle) return;

  if (typeof updateToggleLabel === "function") {
    updateToggleLabel(getCurrentTheme());
  }

  mode_toggle.addEventListener("click", function () {
    toggleTheme();
  });
});
