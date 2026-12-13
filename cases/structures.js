// Coordinates in the bundled files are in hundredths of an ångström.
const unpack = (p) => p.map((n) => n / 100);
const distance = (a, b) => Math.hypot(...a.map((x, i) => x - b[i]));
const mean = (points) => [0, 1, 2].map((i) => points.reduce((s, p) => s + p[i], 0) / points.length);
const ramp = [
  [0, 214, 48, 56],
  [0.38, 235, 148, 36],
  [0.68, 41, 163, 138],
  [1, 31, 92, 194],
];

function accuracy(t) {
  t = Math.min(1, Math.max(0, t));
  const i = ramp.findIndex(([stop], i) => i && stop >= t);
  const a = ramp[i - 1],
    b = ramp[i];
  return a.map((v, j) => v + ((b[j] - v) * (t - a[0])) / (b[0] - a[0])).slice(1);
}

export const colors = {
  blue: [49, 108, 183],
  teal: [33, 167, 152],
  orange: [231, 146, 47],
  red: [206, 76, 83],
  violet: [150, 80, 191],
  gold: [244, 180, 30],
  slate: [148, 164, 190],
  target: [68, 82, 100],
  green: [24, 163, 98],
};

function scene() {
  const paths = [],
    picks = [],
    faces = [];
  function path(points, color, radius, smooth = false, ribbon = false) {
    paths.push({ points, color, radius, smooth, ribbon });
  }
  function pick(point, text) {
    picks.push({ point, text });
  }
  function ball(point, color, radius) {
    path([point], color, radius);
  }
  // Do not connect across unresolved residues, including gaps within a chain.
  function chain(points, color, radius, ribbon = true) {
    let start = 0;
    for (let i = 1; i <= points.length; i++) {
      if (i < points.length && distance(points[i - 1], points[i]) < 5) continue;
      path(points.slice(start, i), color, radius, true, ribbon);
      start = i;
    }
  }
  return { paths, faces, picks, path, pick, ball, chain };
}

export function rna({ bases }) {
  const s = scene();
  for (const id of ['A', 'B']) {
    const points = [],
      colors = [];
    for (const [chain, n, base, score, ...coords] of bases) {
      if (chain !== id) continue;
      const [back, sugar, ...ring] = coords.map(unpack);
      const color = accuracy((score - 25) / 63);
      const label = `Chain ${chain} · ${base}${n} · lDDT ${score.toFixed(1)}`;
      points.push(back);
      colors.push(color);
      s.pick(back, label);
      s.pick(mean(ring), label);
      s.path([back, sugar, ring.length === 9 ? ring[8] : ring[0]], color, 0.34);
      const polygons = [ring.slice(0, 6)];
      if (ring.length === 9) polygons.push([ring[3], ring[4], ...ring.slice(6)]);
      for (const polygon of polygons) {
        s.faces.push({ polygon, color });
        s.path([...polygon, polygon[0]], color, 0.21);
      }
    }
    s.path(points, colors, 1.06, true);
  }
  return s;
}

export function enzyme(data, mode) {
  const s = scene();
  const close = mode === 'site';
  if (!close) {
    const points = data.backbone.map(unpack);
    s.chain(points, [160, 179, 205], 1.18);
    points.forEach((p, i) => s.pick(p, data.res[i] + (i + 1)));
  }
  for (const site of data.sites) {
    for (const side of ['target', 'design']) {
      const atoms = site[side].map(unpack);
      const design = side === 'design';
      const color = design ? accuracy((4.5 - site.dev) / 4.1) : colors.target;
      const r = (close ? 0.27 : 0.49) * (design ? 1 : 0.53);
      atoms.forEach((a, i) => {
        for (const b of atoms.slice(0, i)) {
          if (distance(a, b) < 1.85) s.path([a, b], color, r);
        }
        s.ball(a, color, r * 1.32);
        s.pick(a, `${site.label} · ${side} · offset ${site.dev.toFixed(2)} Å`);
      });
    }
  }
  return s;
}

export const dimerParts = [
  ['A · N-lobe', 'blue'],
  ['A · C-lobe', 'teal'],
  ['B · N-lobe', 'orange'],
  ['B · C-lobe', 'red'],
];
export const disomeParts = [
  ['Trailing head', 'teal'],
  ['Trailing body', 'blue'],
  ['Leading head', 'red'],
  ['Leading body', 'orange'],
];

export function dimer(data, mode, focus) {
  const s = scene();
  const binding = mode === 'interface';
  if (mode !== 'trace')
    data.proteins.forEach((rows, i) => {
      for (let j = 0; j < 2; j++) {
        const part = i * 2 + j;
        if (focus !== '' && +focus !== part) continue;
        const group = rows.filter(([n]) => n > data.hinge === Boolean(j));
        const color = colors[dimerParts[part][1]];
        s.chain(
          group.map((r) => unpack(r[4])),
          binding ? colors.slate : color,
          binding ? 0.48 : 1.16,
          !binding,
        );
        if (mode === 'hinge')
          s.chain(
            group.map((r) => unpack(r[5])),
            colors.violet,
            0.57,
            false,
          );
        for (const [n, aa, score, error, xyz] of group) {
          const p = unpack(xyz);
          if (binding && score >= 0.54) s.ball(p, color, 1.45);
          if (n === data.hinge || n === data.hinge + 1) s.ball(p, colors.gold, 1.65);
          s.pick(
            p,
            `${dimerParts[part][0]} · ${aa}${n} · Cα error ${error.toFixed(2)} Å · interface ${score.toFixed(3)}`,
          );
        }
      }
    });
  if (mode !== 'hinge' && focus === '') {
    // The point IDs do not specify polymer connectivity.
    data.trace.forEach(([p, density], i) => {
      s.ball(unpack(p), colors.violet, mode === 'trace' ? 1.46 : binding ? 1.21 : 0.95);
      s.pick(unpack(p), `Trace point ${i + 1} · density ${density.toFixed(4)}`);
    });
    data.pockets.forEach((p, i) => {
      s.ball(unpack(p), colors.gold, 2.18);
      s.pick(unpack(p), `Predicted pocket ${i + 1}`);
    });
  }
  return s;
}

// Rigid monomer anchored on the trailing body, in unpacked ångströms.
const SWIVEL_R = [
  [0.999117, -0.04172, -0.004967],
  [0.041754, 0.999103, 0.007002],
  [0.00467, -0.007204, 0.999963],
];
const SWIVEL_T = [-1.1792, 3.2432, -1.4406];
const unswivel = (p) => SWIVEL_R.map((r, i) => r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + SWIVEL_T[i]);

export function disome(data, mode, focus = '') {
  const s = scene();
  if (mode === 'swivel') {
    s.frame = [];
    for (const { sub, part, protein, id, rows } of data.chains) {
      if (sub !== 'trailing') continue;
      const points = rows.map((row) => unpack(row.slice(1, 4)));
      s.frame.push(...points);
      const label = (i) => `${protein} (${id}) ${rows[i][0]}`;
      if (part === 'body') {
        s.chain(points, colors.slate, 0.78, false);
        points.forEach((p, i) => s.pick(p, `Fixed body · ${label(i)}`));
      } else {
        const rigid = points.map(unswivel);
        s.chain(points, colors.teal, 1.32, true);
        s.chain(rigid, colors.red, 0.72, false);
        points.forEach((p, i) => {
          const text = `${label(i)} · Δ ${distance(p, rigid[i]).toFixed(2)} Å`;
          s.pick(p, 'Flex · ' + text);
          s.pick(rigid[i], 'Rigid · ' + text);
        });
      }
    }
    return s;
  }
  const contacts = mode === 'interface';
  const near = new Set(
    data.bonds.flatMap((b) => b[2].split(' · ').map((p, i) => (i ? 'leading' : 'trailing') + p.split(' ')[0])),
  );
  data.chains.forEach(({ sub, part, protein, id, rows }, index) => {
    const module = (sub === 'trailing' ? 0 : 2) + (part === 'head' ? 0 : 1);
    if (focus !== '' && focus !== 'm' + module && focus !== String(index)) return;
    if (contacts && !near.has(sub + protein)) return;
    const points = rows.map((row) => unpack(row.slice(1, 4)));
    const color = colors[disomeParts[module][1]];
    const dim = contacts || mode === 'channel';
    s.chain(points, dim ? colors.slate : color, dim ? 0.71 : 1.35, !dim);
    rows.forEach(([n, x, y, z, err], i) => {
      s.pick(points[i], `${disomeParts[module][0]} · ${protein} (${id}) ${n} · Cα error ${err.toFixed(2)} Å`);
    });
  });
  if (focus !== '') return s;
  if (mode === 'channel') {
    const points = data.channel.map(unpack);
    s.path(points, colors.violet, 1.8);
    points.forEach((p, i) => {
      s.ball(p, colors.gold, 4);
      s.pick(p, `${i < 3 ? 'Trailing' : 'Leading'} · ${['5′ exit', 'A site', '3′ entry'][i % 3]}`);
    });
  } else {
    for (const [a, b, label, d, state] of data.bonds) {
      const color = state === 'matched' ? colors.green : state === 'missed' ? colors.violet : colors.red;
      const ends = [unpack(a), unpack(b)];
      s.path(ends, color, contacts ? 0.36 : 0.67);
      s.pick(mean(ends), `${label} · ${d.toFixed(2)} Å · ${state}`);
      if (contacts) ends.forEach((p) => s.ball(p, color, 0.56));
    }
    if (contacts) s.frame = data.bonds.flatMap((b) => b.slice(0, 2).map(unpack));
  }
  return s;
}
