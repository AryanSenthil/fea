// Joins deck.css and the slides (in deck.json order) into one static preview page,
// following the deck viewer's preview CSS, scaled to 50% so slides fit the browser pane.
// Usage: node build-preview.js [id ...]   (no ids = all slides in order)
const fs = require('fs');
const path = require('path');

const proj = path.join(__dirname, '..', '..', 'deck', 'project');
const deck = JSON.parse(fs.readFileSync(path.join(proj, 'deck.json'), 'utf8'));
const ids = process.argv.slice(2).length ? process.argv.slice(2) : deck.order;
const css = fs.readFileSync(path.join(proj, 'deck.css'), 'utf8');
const fonts = Object.values(deck.faces).filter(f => f.href).map(f => `<link rel="stylesheet" href="${f.href}">`).join('\n');

const base = `
* { margin: 0 }
body { font: 32px/1.2 sans-serif; zoom: 0.5; background: #888; }
body > section { width: 1920px !important; height: 1080px !important; overflow: hidden !important; box-sizing: border-box !important; position: relative; isolation: isolate; margin-bottom: 40px; }
section[hidden], aside, noscript { display: none !important }
h1 { font-size: 96px; font-weight: 600 }
h2 { font-size: 64px; font-weight: 600 }
h3 { font-size: 44px; font-weight: 600 }
p, li, h1, h2, h3, td, th { overflow-wrap: break-word; text-wrap: pretty }
table { width: 100%; border-collapse: separate; border-spacing: 0; border: solid #0003; border-width: 2px 0 0 2px }
th, td { padding: .35em .6em; text-align: left; border: solid #0003; border-width: 0 2px 2px 0 }
x-shape, x-icon, x-embed { display: block }
x-embed { background: #8884 !important }
section > svg:first-child, section > img:first-child { z-index: -1 }
x-shape[kind="arrow-right"] { clip-path: polygon(0 30%, 60% 30%, 60% 0, 100% 50%, 60% 100%, 60% 70%, 0 70%); }
x-shape[kind="arrow-down"] { clip-path: polygon(30% 0, 70% 0, 70% 60%, 100% 60%, 50% 100%, 0 60%, 30% 60%); }
x-shape[kind="ellipse"] { border-radius: 50%; }
`;

const slides = ids.map(id => fs.readFileSync(path.join(proj, 'slides', id + '.html'), 'utf8')).join('\n');
const html = `<!DOCTYPE html><html><head><meta charset="utf-8">${fonts}
<style>${base}</style><style>${css}</style></head><body>
${slides}
</body></html>`;
const out = path.join(__dirname, '..', '..', 'deck', 'preview.html');
fs.writeFileSync(out, html, 'utf8');
console.log('wrote', out, ids.length, 'slides');
