// "Color by inclusion probability": color the points of the plot and the dots on the cards by the probability that the
// completion is in a subset drawn from the K-DPP at the current T and K (S.pi, the value the cards print as "inclusion").
// An expert tool (section "Inclusion probability" of the Expert tools panel), off by default and not stored; the choice is
// kept in memory while the expert switch is off and comes back when it is turned on. It uses the same color hooks as Groups
// (expert.js pointColors), so the 2-D plot, the 3-D plot and the card dots follow, and the two colorings exclude each other.
// The scale (linear from the smallest to the largest value among the completions) lives in expert-lib.js.

import { EXPLAIN } from './explain.js';
import { inclusionRange, inclusionRamp, inclusionShade, inclusionSteps, INCLUSION_STEPS, inclusionTicks } from './expert-lib.js';
import { rampBetween, parseHex, viridis } from './matrices.js';

let on = false, H = null, ctx = null, legend = null, lastSig = '';
let cache = null;   // { pool, pi, n, undef, lo, hi, colors } for the pool and probabilities on screen
const turnedOn = [];

const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const hex = (c) => `#${c.map((x) => x.toString(16).padStart(2, '0')).join('')}`;
// Color scales, each a map from a scale position in [0, 1] to [r, g, b]: saturated all the way, light for unlikely
// completions and dark for likely ones (reversed on a dark page, see below). None is red (red marks the selection).
const through = (...stops) => (t) => {
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(x)), f = x - k;
  return stops[k].map((a, c) => Math.round(a + f * (stops[k + 1][c] - a)));
};
const dark = () => css('--is-dark') === '1';
const gray = () => { const f = rampBetween(parseHex(css('--ramp-lo')) ?? [195, 189, 179], parseHex(css('--ramp-hi')) ?? [42, 42, 42]); return (t) => f(inclusionShade(t)); };
const PALETTES = {
  // On a dark page the order flips so that likely completions stay the most visible: dim for unlikely, bright for likely.
  viridis: { label: 'Viridis', make: () => (dark() ? (t) => viridis(0.12 + 0.88 * t) : (t) => viridis(0.9 * (1 - t))) },
  blue: { label: 'Blue', make: () => (dark() ? through([46, 78, 160], [40, 130, 245], [100, 180, 255], [185, 228, 255]) : through([120, 200, 255], [40, 130, 245], [20, 70, 200], [8, 20, 100])) },
  purple: { label: 'Purple', make: () => (dark() ? through([92, 48, 150], [140, 70, 210], [190, 125, 245], [238, 195, 255]) : through([228, 170, 252], [168, 84, 238], [110, 30, 190], [50, 5, 95])) },
  gray: { label: 'Gray', make: gray },
};
let palette = 'viridis', steps = false;
const ramp = () => { const f = PALETTES[palette].make(); return steps ? (t) => f(inclusionSteps(t)) : f; };

export const inclusionOn = () => on;
/** fn() runs when the coloring is turned on (Groups turns itself off there). */
export const onInclusionOn = (fn) => turnedOn.push(fn);

/** The colors for the pool on screen, { undef } when no K-DPP exists, or null when the mode is off or there is no pool. */
function state() {
  const info = on && ctx?.isExpert() ? H?.inclusion() : null;
  if (!info) return null;
  const n = info.pool.samples.length;
  if (cache && cache.pool === info.pool && cache.pi === info.pi && cache.n === n) return cache;
  if (!info.pi) return (cache = { pool: info.pool, pi: info.pi, n, undef: true });
  const values = info.values(), range = inclusionRange(values), rgb = ramp();
  if (!range) return (cache = { pool: info.pool, pi: info.pi, n, undef: true });
  const [lo, hi] = range;
  const colors = values.map((p) => { const t = inclusionRamp(p, lo, hi); return t === null ? null : hex(rgb(t)); });
  return (cache = { pool: info.pool, pi: info.pi, n, lo, hi, colors });
}

/** For main.js through expert.js: the point and card-dot colors, or null (default colors) when off or when there is no K-DPP. */
export function inclusionColors() {
  const s = state();
  if (!s || s.undef) return null;
  const f = (i) => s.colors[i] ?? css('--point');
  return { color: f, selColor: f, dot: f };
}

function renderLegend() {
  if (!legend) return;
  const s = state();
  if (!s) { legend.hidden = true; legend.innerHTML = ''; return; }
  legend.hidden = false;
  if (s.undef) { legend.innerHTML = '<span class="x-il-title">Inclusion probability</span><span class="x-chip-note">undefined for this K</span>'; return; }
  const rgb = ramp(), n = steps ? INCLUSION_STEPS : 16;
  const stops = steps
    ? Array.from({ length: n }, (_, k) => `${hex(rgb((k + 0.5) / n))} ${100 * k / n}% ${100 * (k + 1) / n}%`)
    : Array.from({ length: n + 1 }, (_, k) => hex(rgb(k / n)));
  legend.innerHTML = `<span class="x-il-title">Inclusion probability</span>
    <span class="x-il-bar"><span class="x-il-grad" style="background:linear-gradient(90deg,${stops.join(',')})"></span><span class="x-il-ticks">${inclusionTicks(s.lo, s.hi).map((k) => `<span style="left:${100 * k.t}%">${k.label}</span>`).join('')}</span></span>
    <span class="x-chip-note">linear from the smallest to the largest value${steps ? `, ${INCLUSION_STEPS} steps` : ''}, selected points are outlined</span>`;
}

/** The theme changed: the colors were computed for the old one. Recompute them and redraw the legend (the caller redraws the plot). */
export function inclusionRecolor() {
  cache = null;
  lastSig = '';
  inclusionRefresh();
}

/** After every render: redraw the legend when what it shows has changed. */
export function inclusionRefresh() {
  if (!legend) return;
  const s = state();
  const sig = !s ? '' : s.undef ? 'undef' : `${s.lo}|${s.hi}|${palette}|${steps}`;
  if (sig === lastSig && legend.hidden === !s) return;
  lastSig = sig;
  renderLegend();
}

/** Turn the coloring on or off, keep the panel true to it, and redraw the plot, the cards and the legend. */
export function setInclusion(v) {
  v = !!v;
  const was = on;
  on = v;
  if (v && !was) turnedOn.forEach((f) => f());
  lastSig = '';
  H?.redraw();
  inclusionRefresh();
  ctx?.rerender();
}

/** The expert switch changed: the coloring and its legend follow it (the caller redraws the plot and the cards). */
export function inclusionGate() {
  cache = null;
  lastSig = '';
  inclusionRefresh();
}

const q = (x, what) => `<button type="button" class="xbtn" data-x="${x}" aria-label="${what}">?</button>`;
function render() {
  const dis = on ? '' : ' disabled';
  return `<label class="toggle"><input type="checkbox" data-f="incl-on"${on ? ' checked' : ''}><span>Color by inclusion probability${q('inclcolor', 'What does the color show?')}</span></label>
    <label class="x-row"><span class="x-lab">Colors</span><select class="x-select" data-f="incl-palette" aria-label="Colors"${dis}>${Object.entries(PALETTES).map(([k, v]) => `<option value="${k}"${k === palette ? ' selected' : ''}>${v.label}</option>`).join('')}</select></label>
    <label class="toggle"><input type="checkbox" data-f="incl-steps"${steps ? ' checked' : ''}${dis}><span>In ${INCLUSION_STEPS} steps</span></label>`;
}

function onMenu(e) {
  const f = e.target.dataset?.f;
  if (e.type !== 'change' || !f?.startsWith('incl-')) return;
  const restyle = () => { cache = null; lastSig = ''; H?.redraw(); inclusionRefresh(); ctx.rerender(); };
  if (f === 'incl-on') setInclusion(e.target.checked);
  else if (f === 'incl-palette') { palette = e.target.value; restyle(); }
  else if (f === 'incl-steps') { steps = e.target.checked; restyle(); }
}

export const inclusionSection = { id: 'inclusion', title: 'Inclusion probability', render, on: onMenu };

export function initInclusion(hooks, c) {
  H = hooks;
  ctx = c;
  EXPLAIN.inclcolor = {
    title: 'Color by inclusion probability',
    body: `<p>The inclusion probability of a completion is the chance that a subset drawn from the K-DPP over the completions, at the current $T$ and $K$, contains it. The color of a point is that probability, and the selected points keep their marker.</p>
      <p>In Most likely mode the subset is the greedy pick, while the color still shows the K-DPP's inclusion probability.</p>
      <p>The scale runs linearly from the smallest to the largest probability among the completions, so the colors use their whole range whether the probabilities are all small or reach 100%. The legend gives both ends. Pale points are unlikely and dark, saturated points are likely. In the panel you can change the colors, or show them in ${INCLUSION_STEPS} steps, which are easier to tell apart.</p>`,
  };
  legend = document.createElement('div');
  legend.id = 'incl-legend';
  legend.className = 'x-legend x-incl';
  legend.hidden = true;
  legend.setAttribute('aria-label', 'Inclusion probability');
  document.querySelector('.stage').append(legend);
}
