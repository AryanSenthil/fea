// Generates the cover slide with a decorative triangulated "FE mesh" backdrop.
// Deterministic (seeded) so re-runs produce the same slide.
const fs = require('fs');
const path = require('path');

let seed = 20261218;
function rnd() { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296; }

const W = 920, H = 1080;
const nx = 11, ny = 13;
const cw = W / nx, ch = H / ny;

// jittered grid points
const pts = [];
for (let j = 0; j <= ny; j++) {
  const row = [];
  for (let i = 0; i <= nx; i++) {
    const jx = (i === 0 || i === nx) ? 0 : (rnd() - 0.5) * cw * 0.7;
    const jy = (j === 0 || j === ny) ? 0 : (rnd() - 0.5) * ch * 0.7;
    row.push([i * cw + jx, j * ch + jy]);
  }
  pts.push(row);
}

// colour helpers
function hex(c) { return '#' + c.map(v => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0')).join(''); }
const cyan = [0x3F, 0xC1, 0xE8], amber = [0xF2, 0xA5, 0x41];
function lerp(a, b, t) { return a.map((v, k) => v + (b[k] - v) * t); }
function smooth(t) { t = Math.max(0, Math.min(1, t)); return t * t * (3 - 2 * t); }

// a "stress concentration" hot spot
const hx = 640, hy = 420, R = 520;
const tris = [];
for (let j = 0; j < ny; j++) {
  for (let i = 0; i < nx; i++) {
    const a = pts[j][i], b = pts[j][i + 1], c = pts[j + 1][i], d = pts[j + 1][i + 1];
    const flip = rnd() < 0.5;
    const t1 = flip ? [a, b, c] : [a, b, d];
    const t2 = flip ? [b, d, c] : [a, d, c];
    for (const t of [t1, t2]) {
      const cx = (t[0][0] + t[1][0] + t[2][0]) / 3, cy = (t[0][1] + t[1][1] + t[2][1]) / 3;
      const dist = Math.hypot(cx - hx, cy - hy);
      const v = smooth(1 - dist / R);                 // 1 at the hot spot, 0 far away
      const fade = smooth((cx - 40) / 420);           // transparent toward the text on the left
      const fill = hex(lerp(cyan, amber, v));
      const fo = (0.06 + 0.42 * v) * fade;
      const so = (0.10 + 0.30 * v) * Math.max(fade, 0.15);
      const p = t.map(q => q[0].toFixed(1) + ',' + q[1].toFixed(1)).join(' ');
      tris.push(`<polygon points="${p}" fill="${fill}" fill-opacity="${fo.toFixed(3)}" stroke="#3FC1E8" stroke-opacity="${so.toFixed(3)}" stroke-width="1.2"/>`);
    }
  }
}

const svg = `<svg data-alt="decorative" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" style="position:absolute; left:1000px; top:0; width:${W}px; height:${H}px">
${tris.join('\n')}
</svg>`;

const html = `<section id="cover" class="dark" data-transition="fade" style="justify-content:flex-end; gap:32px">
${svg}
<p class="eyebrow">RESEARCH REPORT · 18 DECEMBER 2026</p>
<h1 style="width:900px">Building our own AI-first FEA platform</h1>
<p class="sub body" style="width:880px">A local, GPU-fast, MCP-native simulation engine that Claude Code can drive, and the plan to build it.</p>
<div class="footer"><p>Findings from 11 research agents: Claude Fable, Claude Opus and OpenAI Codex</p><p>fea / research</p></div>
</section>
`;

const out = path.join(__dirname, '..', '..', 'deck', 'project', 'slides', 'cover.html');
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, html, 'utf8');
console.log('wrote', out, html.length, 'bytes,', tris.length, 'triangles');
