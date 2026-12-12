"use strict";

// Loaded synchronously in <head>, before the stylesheet, so the saved theme is
// on <html> before first paint. A separate file because the CSP allows no
// inline scripts. Dark mode is the liquid-glass variant.
(function () {
  var saved;
  try { saved = localStorage.getItem("theme"); } catch (e) { }
  var dark = saved ? saved === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  document.documentElement.dataset.dark = "glass";
})();
