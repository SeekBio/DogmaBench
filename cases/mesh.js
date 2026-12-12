const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, n) => [a[0] * n, a[1] * n, a[2] * n];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => mul(a, 1 / (Math.sqrt(dot(a, a)) || 1));
const mix = (a, b, t) => add(mul(a, 1 - t), mul(b, t));

function mesh(scene) {
  const vertices = [],
    indices = [];
  function vertex(p, normal, rgb) {
    vertices.push(...p, ...normal, ...rgb);
  }
  function join(start, n) {
    for (let j = 0; j < n; j++) {
      const a = start + j,
        b = start + ((j + 1) % n);
      indices.push(a, b, a + n, b, b + n, a + n);
    }
  }
  for (const { polygon, color } of scene.faces) {
    const off = vertices.length / 9;
    const normal = unit(cross(sub(polygon[1], polygon[0]), sub(polygon[2], polygon[0])));
    polygon.forEach((p) => vertex(p, normal, color));
    for (let i = 2; i < polygon.length; i++) indices.push(off, off + i - 1, off + i);
  }
  for (const { points, radius, smooth, ribbon, color } of scene.paths) {
    const n = points.length === 1 ? 12 : smooth && points.length < 100 ? 10 : 6;
    if (points.length === 1) {
      for (let i = 0; i <= 8; i++) {
        const a = (Math.PI * i) / 8,
          off = vertices.length / 9;
        for (let j = 0; j < n; j++) {
          const b = (j * 2 * Math.PI) / n;
          const normal = [Math.sin(a) * Math.cos(b), Math.sin(a) * Math.sin(b), Math.cos(a)];
          vertex(add(points[0], mul(normal, radius)), normal, color);
        }
        if (i) join(off - n, n);
      }
      continue;
    }
    // Interpolate through C4′ / Cα positions and transport a local frame along
    // the curve. Flatten protein traces into ribbons along their bend axes.
    const steps = smooth ? (scene.count > 2000 ? 2 : 4) : 1;
    const samples = [],
      shades = [];
    const get = (i) => points[Math.max(0, Math.min(i, points.length - 1))];
    for (let i = 0; i < points.length; i++) {
      const a = get(i - 1),
        b = get(i),
        c = get(i + 1),
        d = get(i + 2);
      for (let j = 0; j < (i === points.length - 1 ? 1 : steps); j++) {
        const t = j / steps;
        samples.push(
          !j
            ? b
            : b.map(
                (x, k) =>
                  x +
                  0.5 *
                    t *
                    (c[k] - a[k] + t * (2 * a[k] - 5 * x + 4 * c[k] - d[k] + t * (3 * (x - c[k]) + d[k] - a[k]))),
              ),
        );
        shades.push(Array.isArray(color[0]) ? color[i + Math.round(t)] : color);
      }
    }
    let axis;
    samples.forEach((p, i) => {
      const a = samples[i - 1] || p,
        b = samples[i + 1] || p;
      const tangent = unit(sub(b, a));
      if (!axis || Math.abs(dot(tangent, axis)) > 0.999) {
        axis = Math.abs(tangent[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
      }
      if (ribbon && i && i + 1 < samples.length) {
        const bend = unit(cross(sub(p, a), sub(b, p)));
        axis = mix(axis, mul(bend, dot(bend, axis) < 0 ? -1 : 1), 0.42);
      }
      const side = unit(cross(tangent, axis));
      axis = unit(cross(side, tangent));
      const off = vertices.length / 9,
        flat = ribbon ? 0.32 : 1;
      for (let j = 0; j < n; j++) {
        const angle = (j * 2 * Math.PI) / n,
          x = Math.cos(angle),
          y = Math.sin(angle);
        const normal = unit(add(mul(axis, x * flat), mul(side, y)));
        vertex(add(p, add(mul(axis, x * radius), mul(side, y * radius * flat))), normal, shades[i]);
      }
      if (i) join(off - n, n);
    });
  }
  return { vertices: new Float32Array(vertices), indices: new Uint32Array(indices) };
}

// Transfer the typed arrays once. All subsequent camera transforms run on the GPU.
self.onmessage = ({ data }) => {
  const { vertices, indices } = mesh(data);
  self.postMessage({ id: data.id, vertices, indices }, [vertices.buffer, indices.buffer]);
};
