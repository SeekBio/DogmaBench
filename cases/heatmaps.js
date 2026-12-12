// RdBu_r, sampled at 10% intervals. The same experimental 97.5th percentile
// sets the saturation point in every panel, including prediction-only mode.
const stops = [
  '053061',
  '2166ac',
  '4393c3',
  '92c5de',
  'd1e5f0',
  'f7f7f7',
  'fddbc7',
  'f4a582',
  'd6604d',
  'b2182b',
  '67001f',
].map((hex) => hex.match(/../g).map((s) => parseInt(s, 16)));
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const n = 280,
  stride = (n * (n + 1)) / 2;

export function heatmaps(section, data, buffer, signal) {
  const packed = new Int16Array(buffer);
  function value(field, x, y) {
    const hi = Math.max(x, y);
    return packed[stride * field + (hi * (hi + 1)) / 2 + Math.min(x, y)] * data.scale;
  }
  const maps = Array.from(section.querySelectorAll('.cs-map'), (el, i) => ({
    i: i + 1,
    canvas: el.querySelector('canvas'),
    output: el.querySelector('output'),
    marker: el.querySelector('.cs-cross'),
    ticks: el.querySelector('.cs-ticks'),
  }));
  let mode = 'split',
    span = n,
    left = 0,
    top = 0,
    cursor = null;
  let drag,
    frame,
    viewChanged = true;
  const touches = new Map();
  function raster(map) {
    const ctx = map.canvas.getContext('2d', { alpha: false });
    const image = ctx.createImageData(n, n);
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        const predicted = mode === 'predicted' || (mode === 'split' && y > x);
        const t = clamp(5 + (5 * value(predicted ? map.i : 0, x, y)) / data.limit, 0, 10);
        const a = Math.min(9, Math.floor(t)),
          k = (y * n + x) * 4;
        for (let c = 0; c < 3; c++) image.data[k + c] = stops[a][c] + (t - a) * (stops[a + 1][c] - stops[a][c]);
        image.data[k + 3] = 255;
      }
    ctx.putImageData(image, 0, 0);
  }
  function render() {
    frame = 0;
    for (const { canvas, output, marker, i, ticks } of maps) {
      if (viewChanged) {
        canvas.style.transform = `scale(${n / span}) translate(${(-left * 100) / n}%,${(-top * 100) / n}%)`;
        canvas.parentElement.style.setProperty('--diagonal', ((left - top) * 100) / span + '%');
        ticks.innerHTML = [left, left + span / 2, left + span]
          .map((p, j) => `<span>${Math.round(2 * p)}${j === 2 ? ' kb' : ''}</span>`)
          .join('');
      }
      marker.hidden = !cursor;
      if (cursor) {
        const [x, y] = cursor;
        marker.style.left = ((x + 0.5 - left) * 100) / span + '%';
        marker.style.top = ((y + 0.5 - top) * 100) / span + '%';
        output.textContent = `${x + 80},${y + 80} · Exp ${value(0, x, y).toFixed(2)} · Pred ${value(i, x, y).toFixed(2)}`;
      } else output.textContent = 'Inspect a bin pair';
    }
    if (!viewChanged) return;
    viewChanged = false;
    section.querySelector('.cs-scale').textContent = (n / span).toFixed(1) + '×';
  }
  function update(x, y) {
    viewChanged = true;
    left = clamp(x, 0, n - span);
    top = clamp(y, 0, n - span);
    cursor = null;
    if (!frame) frame = requestAnimationFrame(render);
  }
  function zoom(factor, x = 0.5, y = 0.5) {
    const prev = span;
    span = factor ? clamp(span / factor, n / 10, n) : n;
    update(left + (prev - span) * x, top + (prev - span) * y);
  }
  section.querySelectorAll('[data-map]').forEach(
    (btn) =>
      (btn.onclick = () => {
        mode = btn.dataset.map;
        section.querySelectorAll('[data-map]').forEach((b) => b.setAttribute('aria-pressed', b === btn));
        section.dataset.mode = mode;
        maps.forEach(raster);
      }),
  );
  section.querySelectorAll('[data-zoom]').forEach((btn) => (btn.onclick = () => zoom(+btn.dataset.zoom)));
  function pinchDistance() {
    const [a, b] = touches.values();
    return Math.hypot(a[0] - b[0], a[1] - b[1]) || 1;
  }
  for (const { canvas } of maps) {
    const plot = canvas.parentElement;
    const point = (e) => {
      const r = plot.getBoundingClientRect();
      return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
    };
    const inspect = (x, y) => {
      cursor = [x, y].map((v) => clamp(Math.floor(v), 0, n - 1));
      if (!frame) frame = requestAnimationFrame(render);
    };
    plot.onwheel = (e) => {
      if (e.ctrlKey || e.metaKey) return;
      e.preventDefault();
      zoom(Math.exp(-e.deltaY * 0.002), ...point(e));
    };
    plot.onpointerdown = (e) => {
      const [x, y] = point(e);
      plot.setPointerCapture(e.pointerId);
      touches.set(e.pointerId, [x, y]);
      drag = { x, y, left, top };
      inspect(left + x * span, top + y * span);
    };
    plot.onpointermove = (e) => {
      const [x, y] = point(e);
      if (touches.size === 2 && touches.has(e.pointerId)) {
        const distance = pinchDistance();
        touches.set(e.pointerId, [x, y]);
        const [a, b] = touches.values();
        zoom(pinchDistance() / distance, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
        drag = null;
      } else if (drag && span < n) update(drag.left + (drag.x - x) * span, drag.top + (drag.y - y) * span);
      else inspect(left + x * span, top + y * span);
    };
    plot.onlostpointercapture = (e) => {
      touches.delete(e.pointerId);
      drag = null;
    };
    plot.onpointerleave = (e) => {
      if (!drag && e.pointerType === 'mouse') update(left, top);
    };
    plot.onkeydown = (e) => {
      const [x, y] = cursor || [left + span / 2, top + span / 2];
      const moves = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] };
      if (moves[e.key]) {
        const [dx, dy] = moves[e.key];
        inspect(clamp(x + dx, left, left + span - 0.1), clamp(y + dy, top, top + span - 0.1));
      } else if (['+', '=', '-', '0'].includes(e.key)) zoom(e.key === '0' ? 0 : e.key === '-' ? 0.75 : 1.333);
      else return;
      e.preventDefault();
    };
  }
  maps.forEach(raster);
  render();
  signal.addEventListener('abort', () => cancelAnimationFrame(frame));
}
