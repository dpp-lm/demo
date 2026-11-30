// Theme toggle, the same as the project site's (dpp-lm.github.io, js/site.js): system, light, dark, kept in
// localStorage under the key 'theme' ('light' or 'dark'; no key means system). The site and this demo share an
// origin, so the choice carries over. An inline script in index.html's <head> applies it before first paint.
// The plots read their colors from CSS variables, so a change is announced with a 'themechange' event on document
// (from the button and from the OS setting) and main.js redraws them.
const root = document.documentElement;
const dark = matchMedia('(prefers-color-scheme: dark)');
const btns = [...document.querySelectorAll('.theme-btn')];
const order = [null, 'light', 'dark'];
const names = { null: 'system', light: 'light', dark: 'dark' };
const svg = (body) => `<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">${body}</svg>`;
const ICONS = {
  system: svg('<circle cx="8" cy="8" r="5.5"/><path d="M8 2.5a5.5 5.5 0 0 1 0 11z" fill="currentColor" stroke="none"/>'),
  light: svg('<circle cx="8" cy="8" r="2.8"/><path d="M8 1.5v1.6M8 12.9v1.6M1.5 8h1.6M12.9 8h1.6M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M3.4 12.6l1.1-1.1M11.5 4.5l1.1-1.1"/>'),
  dark: svg('<path d="M13.2 9.6A5.6 5.6 0 0 1 6.4 2.8a5.6 5.6 0 1 0 6.8 6.8z"/>'),
};
let i = Math.max(0, order.indexOf(root.getAttribute('data-theme')));
const announce = () => document.dispatchEvent(new Event('themechange'));
function apply(notify = true) {
  const t = order[i];
  if (t) root.setAttribute('data-theme', t); else root.removeAttribute('data-theme');
  for (const btn of btns) {
    btn.innerHTML = ICONS[names[t]];
    btn.setAttribute('aria-label', 'Theme: ' + names[t]);
    btn.title = 'Theme: ' + names[t];
  }
  try { if (t) localStorage.setItem('theme', t); else localStorage.removeItem('theme'); } catch (e) {}
  if (notify) announce();
}
for (const btn of btns) btn.addEventListener('click', () => { i = (i + 1) % order.length; apply(); });
// The OS setting matters only while the theme is "system".
dark.addEventListener('change', () => { if (!order[i]) announce(); });
apply(false);
