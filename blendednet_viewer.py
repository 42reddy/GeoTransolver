"""
Build ONE self-contained HTML file that shows BlendedNet predictions in 3D:
three side-by-side panels (ground truth | GeoTransolver prediction | |error|)
sharing a single orbit camera, a case picker, a field picker, and metric
cards. three.js is inlined, all mesh/field data is embedded (quantized to
8 bit, gzipped, base64), so the file works offline and can be dropped into a
portfolio as-is (or served in an <iframe>).

Used by eval_blendednet.py; kept separate because it is pure presentation.
"""

import base64
import gzip
import json
import urllib.request
from pathlib import Path

import numpy as np

THREE_VERSION = "0.128.0"
THREE_URLS = [
    f"https://cdn.jsdelivr.net/npm/three@{THREE_VERSION}/build/three.min.js",
    f"https://cdn.jsdelivr.net/npm/three@{THREE_VERSION}/examples/js/controls/OrbitControls.js",
]


class BlobWriter:
    """Append numpy arrays to one byte blob; returns [byte_offset, n_elements].
    Offsets are 4-byte aligned so JS can view them as Float32/Uint32 directly."""

    def __init__(self):
        self.parts, self.size = [], 0

    def add(self, arr) -> list[int]:
        arr = np.ascontiguousarray(arr)
        pad = (-self.size) % 4
        if pad:
            self.parts.append(b"\0" * pad)
            self.size += pad
        offset, data = self.size, arr.tobytes()
        self.parts.append(data)
        self.size += len(data)
        return [offset, int(arr.size)]

    def tobytes(self) -> bytes:
        return b"".join(self.parts)


def quantize(values, lo, hi):
    unit = np.clip((np.asarray(values) - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    return (unit * 255).round().astype(np.uint8)


def make_luts(cmaps) -> dict:
    import matplotlib
    t = np.linspace(0, 1, 256)
    return {name: (matplotlib.colormaps[name](t)[:, :3] * 255).round().astype(int).flatten().tolist()
            for name in cmaps}


def three_script_tags(cache_dir: Path) -> str:
    """Inline three.js (offline-safe). Falls back to CDN tags if it can't be fetched."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    try:
        for url in THREE_URLS:
            local = cache_dir / url.rsplit("/", 1)[-1]
            if not local.exists():
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                local.write_bytes(urllib.request.urlopen(req, timeout=30).read())
            chunks.append(local.read_text(encoding="utf-8").replace("</script", "<\\/script"))
        return "".join(f"<script>{c}</script>\n" for c in chunks)
    except Exception as e:
        print(f"[viewer] could not inline three.js ({e!r}); falling back to CDN <script> tags "
              f"(the page then needs internet)")
        return "".join(f'<script src="{u}"></script>\n' for u in THREE_URLS)


def build_html(meta: dict, blob: bytes, out_path: Path, three_cache_dir: Path):
    payload = base64.b64encode(gzip.compress(blob, compresslevel=9)).decode("ascii")
    meta_json = json.dumps(meta, separators=(",", ":")).replace("</", "<\\/")
    html = (TEMPLATE
            .replace("__TITLE__", meta["title"])
            .replace("__THREE__", three_script_tags(three_cache_dir))
            .replace("__META__", meta_json)
            .replace("__BLOB__", payload))
    out_path.write_text(html, encoding="utf-8")
    print(f"[viewer] wrote {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --bg:#0b0e14; --panel:#131824; --line:#232b3d; --text:#e6eaf2; --mute:#8a94a8; --accent:#6ea8ff; --good:#5fd39a; }
  * { box-sizing: border-box; }
  html, body { margin:0; background:var(--bg); color:var(--text);
    font:14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif; }
  #app { max-width:1280px; margin:0 auto; padding:22px 18px 40px; }
  h1 { font-size:22px; margin:0 0 4px; letter-spacing:-0.01em; }
  header p { margin:0 0 16px; color:var(--mute); max-width:820px; }
  .toolbar { display:flex; flex-wrap:wrap; gap:12px 18px; align-items:center; margin-bottom:12px; }
  .chips, .seg { display:flex; flex-wrap:wrap; gap:6px; }
  button, .chip { font:inherit; color:var(--text); background:var(--panel); border:1px solid var(--line);
    border-radius:8px; padding:6px 11px; cursor:pointer; transition:border-color .15s, background .15s; }
  button:hover { border-color:#3a4766; }
  button.on { background:#1c2745; border-color:var(--accent); color:#fff; }
  .chip small { color:var(--mute); margin-left:6px; }
  .toolbar label { color:var(--mute); display:flex; gap:6px; align-items:center; cursor:pointer; }
  .sep { width:1px; height:22px; background:var(--line); }
  #stage { position:relative; height:480px; border:1px solid var(--line); border-radius:14px; overflow:hidden;
    background:radial-gradient(120% 120% at 50% 0%, #1a2236 0%, #0d111b 70%); }
  #gl { position:absolute; inset:0; width:100%; height:100%; display:block; cursor:grab; }
  #cells { position:absolute; inset:0; display:grid; grid-template-columns:repeat(3, 1fr); gap:0; pointer-events:none; }
  .cell { position:relative; border-right:1px solid rgba(255,255,255,.06); }
  .cell:last-child { border-right:none; }
  .tag { position:absolute; left:14px; top:12px; font-weight:600; letter-spacing:.02em; text-shadow:0 1px 6px #000a; }
  .tag i { font-style:normal; color:var(--mute); font-weight:400; margin-left:6px; }
  .bar { position:absolute; left:14px; right:14px; bottom:12px; }
  .grad { height:8px; border-radius:4px; box-shadow:0 0 0 1px rgba(255,255,255,.12) inset; }
  .ticks { display:flex; justify-content:space-between; margin-top:3px; font-size:11px; color:#c3cbdb; font-variant-numeric:tabular-nums; }
  #loading { position:absolute; inset:0; display:grid; place-items:center; color:var(--mute); background:#0b0e14cc; z-index:5; }
  .cards { display:grid; grid-template-columns:repeat(auto-fit, minmax(270px, 1fr)); gap:12px; margin-top:14px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:12px 14px; }
  .card h3 { margin:0 0 8px; font-size:12px; letter-spacing:.08em; text-transform:uppercase; color:var(--mute); font-weight:600; }
  table { width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }
  td, th { padding:3px 0; text-align:right; } th { color:var(--mute); font-weight:500; font-size:12px; }
  td:first-child, th:first-child { text-align:left; }
  .good { color:var(--good); }
  footer { margin-top:16px; color:var(--mute); font-size:12px; max-width:900px; }
  @media (max-width:760px) {
    #stage { height:1080px; } #cells { grid-template-columns:1fr; }
    .cell { border-right:none; border-bottom:1px solid rgba(255,255,255,.06); }
  }
</style>
__THREE__
</head>
<body>
<div id="app">
  <header>
    <h1 id="h1"></h1>
    <p id="sub"></p>
  </header>
  <div class="toolbar">
    <div class="chips" id="cases"></div>
    <div class="sep"></div>
    <div class="seg" id="fields"></div>
    <div class="sep"></div>
    <label><input type="checkbox" id="rot"> auto-rotate</label>
    <button id="reset">reset view</button>
  </div>
  <div id="stage">
    <canvas id="gl"></canvas>
    <div id="cells">
      <div class="cell" data-k="gt"><span class="tag">Ground truth</span><div class="bar"></div></div>
      <div class="cell" data-k="pred"><span class="tag">GeoTransolver<i>prediction</i></span><div class="bar"></div></div>
      <div class="cell" data-k="err"><span class="tag">Absolute error</span><div class="bar"></div></div>
    </div>
    <div id="loading">decoding mesh data…</div>
  </div>
  <div class="cards" id="cardrow"></div>
  <footer id="foot"></footer>
</div>

<script id="meta" type="application/json">__META__</script>
<script id="blob" type="text/plain">__BLOB__</script>
<script>
(async function () {
  const META = JSON.parse(document.getElementById('meta').textContent);
  const $ = (id) => document.getElementById(id);

  // ---- decode the gzipped, base64 data blob ----
  const b64 = atob($('blob').textContent.trim());
  const u8 = new Uint8Array(b64.length);
  for (let i = 0; i < b64.length; i++) u8[i] = b64.charCodeAt(i);
  const buf = await new Response(
    new Blob([u8]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  $('loading').style.display = 'none';

  $('h1').textContent = META.title;
  $('sub').textContent = META.subtitle;
  $('foot').textContent = META.footer;

  const KINDS = ['gt', 'pred', 'err'];
  const state = { ci: 0, field: META.fields[0].key };

  // ---- three.js scene (one renderer, three scissored viewports, one camera) ----
  const canvas = $('gl'), stage = $('stage');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x000000, 0);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(32, 1, 0.01, 100);
  const controls = new THREE.OrbitControls(camera, canvas);
  controls.enableDamping = true; controls.dampingFactor = 0.08; controls.autoRotateSpeed = 1.2;
  scene.add(new THREE.AmbientLight(0xffffff, 0.75));
  const key = new THREE.DirectionalLight(0xffffff, 0.85); key.position.set(-1, 1.7, 1.4); scene.add(key);
  const fill = new THREE.DirectionalLight(0xffffff, 0.35); fill.position.set(1.2, 0.4, -1.5); scene.add(fill);

  let meshes = [null, null, null];
  function resetView() {
    // fit the unit-sized model inside one panel, whatever its aspect ratio
    const r = document.querySelector('.cell').getBoundingClientRect();
    const aspect = Math.max(0.3, r.width / Math.max(r.height, 1));
    const dist = 1.0 / (2 * Math.tan(camera.fov * Math.PI / 360) * Math.min(1, aspect));
    camera.position.set(0.95, 0.75, 1.15).normalize().multiplyScalar(dist);
    controls.target.set(0, 0, 0); controls.update();
  }

  function loadCase(i) {
    const c = META.cases[i];
    meshes.forEach(m => { if (m) { scene.remove(m); m.geometry.dispose(); m.material.dispose(); } });
    const src = new Float32Array(buf, c.pos[0], c.pos[1]);
    const p = new Float32Array(src.length);
    // data is z-up; three.js is y-up. Then center + normalise to a unit box.
    let lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (let k = 0; k < c.nV; k++) {
      const x = src[3*k], y = src[3*k + 2], z = -src[3*k + 1];
      p[3*k] = x; p[3*k+1] = y; p[3*k+2] = z;
      lo = [Math.min(lo[0], x), Math.min(lo[1], y), Math.min(lo[2], z)];
      hi = [Math.max(hi[0], x), Math.max(hi[1], y), Math.max(hi[2], z)];
    }
    const ctr = lo.map((v, d) => (v + hi[d]) / 2);
    const sc = 1 / Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    for (let k = 0; k < c.nV; k++) for (let d = 0; d < 3; d++) p[3*k + d] = (p[3*k + d] - ctr[d]) * sc;

    const idx = c.index16 ? new Uint16Array(buf, c.faces[0], c.faces[1]) : new Uint32Array(buf, c.faces[0], c.faces[1]);
    const posAttr = new THREE.BufferAttribute(p, 3), idxAttr = new THREE.BufferAttribute(idx, 1);
    let normals = null;
    meshes = KINDS.map((k, j) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', posAttr); g.setIndex(idxAttr);
      g.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(c.nV * 3), 3, true));
      if (j === 0) { g.computeVertexNormals(); normals = g.attributes.normal; } else g.setAttribute('normal', normals);
      const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.55, metalness: 0.05 }));
      scene.add(m); return m;
    });
    applyField();
    renderCards();
  }

  function fmt(v) {
    const a = Math.abs(v);
    if (a === 0) return '0';
    if (a >= 1e5) return v.toExponential(2);
    if (a >= 100) return v.toFixed(0);
    if (a >= 1) return v.toFixed(2);
    if (a >= 0.01) return v.toFixed(3);
    return v.toExponential(1);
  }

  function applyField() {
    const c = META.cases[state.ci], f = c.fields[state.field], fd = META.fields.find(x => x.key === state.field);
    KINDS.forEach((k, j) => {
      const q = new Uint8Array(buf, f[k][0], f[k][1]);
      const lut = META.luts[k === 'err' ? META.errCmap : fd.cmap];
      const col = meshes[j].geometry.attributes.color.array;
      for (let i = 0; i < q.length; i++) { const v = q[i] * 3; col[3*i] = lut[v]; col[3*i+1] = lut[v+1]; col[3*i+2] = lut[v+2]; }
      meshes[j].geometry.attributes.color.needsUpdate = true;
      const [a, b] = k === 'err' ? [0, f.ehi] : [f.lo, f.hi];
      const lutArr = lut, stops = [];
      for (let s = 0; s <= 10; s++) { const t = Math.round(s / 10 * 255) * 3; stops.push(`rgb(${lutArr[t]},${lutArr[t+1]},${lutArr[t+2]}) ${s*10}%`); }
      const bar = document.querySelector(`.cell[data-k="${k}"] .bar`);
      bar.innerHTML = `<div class="grad" style="background:linear-gradient(90deg,${stops.join(',')})"></div>
        <div class="ticks"><span>${fmt(a)}</span><span>${fmt((a + b) / 2)}</span><span>${fmt(b)}${fd.unit ? ' ' + fd.unit : ''}</span></div>`;
    });
    document.querySelectorAll('#fields button').forEach(b => b.classList.toggle('on', b.dataset.k === state.field));
    document.querySelectorAll('.cell[data-k="gt"] .tag, .cell[data-k="pred"] .tag').forEach(t => {
      let i = t.querySelector('b'); if (!i) { i = document.createElement('b'); i.style.cssText = 'font-weight:400;color:#8a94a8;margin-left:8px'; t.appendChild(i); }
      i.textContent = fd.label;
    });
  }

  function renderCards() {
    const c = META.cases[state.ci], S = META.summary;
    const cond = Object.entries(c.cond).map(([k, v]) => `<tr><td>${META.condLabels[k] || k}</td><td>${fmt(v)}</td></tr>`).join('');
    const consts = Object.entries(c.consts).map(([k, v]) => {
      const e = Math.abs(v.pred - v.gt) / (Math.abs(v.gt) + 1e-12) * 100;
      return `<tr><td>${k}</td><td>${fmt(v.gt)}</td><td>${fmt(v.pred)}</td><td class="${e < 5 ? 'good' : ''}">${e.toFixed(1)}%</td></tr>`;
    }).join('');
    const rl2 = Object.entries(c.rel).map(([k, v]) => `<tr><td>${k}</td><td>${(v * 100).toFixed(2)}%</td><td>${(S.rel_mean[k] * 100).toFixed(2)}%</td></tr>`).join('');
    const sc = Object.entries(S.consts).map(([k, v]) => `<tr><td>${k}</td><td>${(v.mape * 100).toFixed(1)}%</td><td>${v.r2.toFixed(3)}</td><td>${v.rho.toFixed(3)}</td></tr>`).join('');
    $('cardrow').innerHTML = `
      <div class="card"><h3>Flight condition &amp; geometry</h3><table>${cond}</table></div>
      <div class="card"><h3>Aero coefficients (this case)</h3><table><tr><th></th><th>truth</th><th>pred</th><th>err</th></tr>${consts}</table></div>
      <div class="card"><h3>Surface field error · rel. L2</h3><table><tr><th></th><th>this case</th><th>test mean</th></tr>${rl2}</table></div>
      <div class="card"><h3>Held-out test set · ${S.n_test} cases</h3><table><tr><th></th><th>MAPE</th><th>R²</th><th>Spearman</th></tr>${sc}</table>
        <div style="margin-top:8px;color:var(--mute);font-size:12px">${S.params_m.toFixed(1)}M params · ${S.infer_ms.toFixed(0)} ms / 4096-pt forward pass</div></div>`;
  }

  // ---- UI wiring ----
  META.cases.forEach((c, i) => {
    const b = document.createElement('button'); b.className = 'chip'; b.dataset.i = i;
    b.innerHTML = `${c.label}<small>${c.badge}</small>`;
    b.onclick = () => { state.ci = i; document.querySelectorAll('#cases button').forEach(x => x.classList.toggle('on', +x.dataset.i === i)); loadCase(i); };
    $('cases').appendChild(b);
  });
  META.fields.forEach(f => {
    const b = document.createElement('button'); b.dataset.k = f.key; b.textContent = f.label;
    b.onclick = () => { state.field = f.key; applyField(); };
    $('fields').appendChild(b);
  });
  $('rot').onchange = (e) => { controls.autoRotate = e.target.checked; };
  $('reset').onclick = resetView;
  $('cases').firstChild.classList.add('on');

  const cells = Array.from(document.querySelectorAll('.cell'));
  function frame() {
    requestAnimationFrame(frame);
    controls.update();
    const sr = stage.getBoundingClientRect();
    const w = Math.round(sr.width), h = Math.round(sr.height);
    const pr = renderer.getPixelRatio();
    if (canvas.width !== Math.round(w * pr) || canvas.height !== Math.round(h * pr)) renderer.setSize(w, h, false);
    renderer.setScissorTest(true);
    renderer.setViewport(0, 0, w, h); renderer.setScissor(0, 0, w, h); renderer.clear();
    cells.forEach((cell, i) => {
      const r = cell.getBoundingClientRect();
      const x = r.left - sr.left, y = sr.bottom - r.bottom;
      renderer.setViewport(x, y, r.width, r.height); renderer.setScissor(x, y, r.width, r.height);
      camera.aspect = r.width / r.height; camera.updateProjectionMatrix();
      meshes.forEach((m, j) => { if (m) m.visible = (j === i); });
      renderer.render(scene, camera);
    });
  }
  resetView(); loadCase(0); frame();
})();
</script>
</body>
</html>
"""
