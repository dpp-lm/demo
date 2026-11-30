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
let i = Math.max(0, order.indexOf(root.getAttribute('data-theme')));
const announce = () => document.dispatchEvent(new Event('themechange'));
function apply(notify = true) {
  const t = order[i];
  if (t) root.setAttribute('data-theme', t); else root.removeAttribute('data-theme');
  for (const btn of btns) {
    btn.textContent = 'Theme: ' + names[t];
    btn.setAttribute('aria-label', 'Color theme: ' + names[t] + '. Activate to change.');
  }
  try { if (t) localStorage.setItem('theme', t); else localStorage.removeItem('theme'); } catch (e) {}
  if (notify) announce();
}
for (const btn of btns) btn.addEventListener('click', () => { i = (i + 1) % order.length; apply(); });
// The OS setting matters only while the theme is "system".
dark.addEventListener('change', () => { if (!order[i]) announce(); });
apply(false);
