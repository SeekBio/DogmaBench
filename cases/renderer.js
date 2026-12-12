// One transparent drawing surface per comparison grid, with a scissored viewport
// for each visible card. Duplicate selections share immutable vertex buffers.
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

// Build tubes and ribbons off the main thread, once per distinct structure.
export function meshQueue(signal) {
  const pending = new Map();
  let worker,
    serial = 0;
  signal.addEventListener('abort', () => worker?.terminate());
  return (scene, ready) => {
    if (scene.geometry) return;
    if (!worker) {
      worker = new Worker(new URL('mesh.js', import.meta.url));
      worker.onmessage = ({ data }) => {
        const item = pending.get(data.id);
        pending.delete(data.id);
        item.scene.geometry = data;
        item.ready();
      };
    }
    const id = ++serial;
    pending.set(id, { scene, ready });
    scene.geometry = { pending: true };
    worker.postMessage({ id, paths: scene.paths, faces: scene.faces, count: scene.picks.length });
  };
}

function webgl(gl) {
  const program = gl.createProgram();
  function shader(type, source) {
    const part = gl.createShader(type);
    gl.shaderSource(part, source);
    gl.compileShader(part);
    if (!gl.getShaderParameter(part, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(part));
    gl.attachShader(program, part);
    gl.deleteShader(part);
  }
  shader(
    gl.VERTEX_SHADER,
    `#version 300 es
    layout(location=0) in vec3 position;
    layout(location=1) in vec3 normal;
    layout(location=2) in vec3 rgb;
    uniform vec3 center, scale;
    uniform mat3 rotation;
    out vec3 N, color;
    void main(){
      gl_Position=vec4(((position-center)*rotation)*scale,1.);
      N=normal*rotation;
      color=rgb/255.;
    }`,
  );
  shader(
    gl.FRAGMENT_SHADER,
    `#version 300 es
    precision highp float;
    in vec3 N, color;
    out vec4 frag;
    void main(){
      vec3 n=normalize(N);
      if(n.z<0.) n=-n;
      vec3 light=normalize(vec3(-.45,.65,1.));
      float diffuse=max(0.,dot(n,light));
      float shine=pow(max(0.,dot(n,normalize(light+vec3(0,0,1)))),22.);
      vec3 lit=color*(.49+.60*diffuse)+.23*shine;
      frag=vec4(lit*(.91-.22*gl_FragCoord.z+.16*n.z),1.);
    }`,
  );
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  gl.enable(gl.DEPTH_TEST);
  const uniform = (name) => gl.getUniformLocation(program, name);
  const center = uniform('center'),
    scale = uniform('scale'),
    rotation = uniform('rotation');
  const buffers = new Map();
  function upload(scene) {
    const { vertices, indices } = scene.geometry;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const v = gl.createBuffer(),
      e = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, v);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, e);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    for (let i = 0; i < 3; i++) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 36, i * 12);
    }
    buffers.set(scene, { vao, v, e, count: indices.length });
  }
  return {
    begin(active) {
      for (const [scene, { vao, v, e }] of buffers) {
        if (active.has(scene)) continue;
        gl.deleteVertexArray(vao);
        gl.deleteBuffer(v);
        gl.deleteBuffer(e);
        buffers.delete(scene);
      }
      gl.disable(gl.SCISSOR_TEST);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.SCISSOR_TEST);
    },
    draw(scene, camera, x, y, w, h) {
      if (!buffers.has(scene)) upload(scene);
      const { vao, count } = buffers.get(scene);
      const viewport = [x, gl.canvas.height - y - h, w, h];
      gl.viewport(...viewport);
      gl.scissor(...viewport);
      gl.bindVertexArray(vao);
      gl.uniform3fv(center, camera.center);
      gl.uniform3f(scale, (2 * camera.k) / camera.width, (2 * camera.k) / camera.height, -0.0025);
      gl.uniformMatrix3fv(rotation, false, camera.axes.flat());
      gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_INT, 0);
    },
    dispose() {
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    },
  };
}

// On software-only devices, rasterize the same molecular paths directly into a
// small depth buffer. Stamping shaded discs avoids thousands of Canvas strokes
// and does not require sorting or allocating objects on each animation frame.
function software(ctx) {
  let image, depth;
  const stamps = new Map();
  function stamp(size) {
    const r = Math.ceil(size),
      samples = [];
    for (let y = -r; y <= r; y++)
      for (let x = -r; x <= r; x++) {
        const z2 = size * size - x * x - y * y;
        if (z2 < 0) continue;
        const z = Math.sqrt(z2);
        const light = 0.49 + 0.57 * Math.max(0, (-0.35 * x - 0.47 * y + 0.81 * z) / size);
        samples.push(x, y, z, light);
      }
    return new Float32Array(samples);
  }
  return {
    begin() {
      const { width, height } = ctx.canvas;
      if (image?.width !== width || image.height !== height) {
        image = ctx.createImageData(width, height);
        depth = new Float32Array(width * height);
      }
      image.data.fill(0);
      depth.fill(-Infinity);
    },
    draw(scene, camera, x, y, w, h) {
      const k = (camera.k * w) / camera.width,
        data = image.data;
      const right = Math.min(image.width, x + w),
        bottom = Math.min(image.height, y + h);
      for (const { points, color, radius } of scene.paths) {
        const size = Math.min(24, Math.max(1, Math.round(k * radius * 2) * 0.5));
        if (!stamps.has(size)) stamps.set(size, stamp(size));
        const pixels = stamps.get(size),
          gradient = Array.isArray(color[0]);
        let ax, ay, az;
        for (let i = 0; i < points.length; i++) {
          const p = sub(points[i], camera.center);
          const bx = x + w * 0.5 + dot(p, camera.axes[0]) * k;
          const by = y + h * 0.5 - dot(p, camera.axes[1]) * k;
          const bz = dot(p, camera.axes[2]) * k;
          const rgb = gradient ? color[i] : color;
          if (!i) {
            ax = bx;
            ay = by;
            az = bz;
          }
          const steps = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay) / Math.max(1, size * 0.75)));
          for (let j = 1; j <= steps; j++) {
            const t = j / steps,
              cx = Math.round(ax + (bx - ax) * t),
              cy = Math.round(ay + (by - ay) * t);
            if (cx < x - size || cy < y - size || cx >= right + size || cy >= bottom + size) continue;
            const cz = az + (bz - az) * t;
            for (let a = 0; a < pixels.length; a += 4) {
              const px = cx + pixels[a],
                py = cy + pixels[a + 1];
              if (px < x || py < y || px >= right || py >= bottom) continue;
              const off = py * image.width + px,
                z = cz + pixels[a + 2];
              if (depth[off] >= z) continue;
              depth[off] = z;
              const light = pixels[a + 3];
              data[4 * off] = rgb[0] * light;
              data[4 * off + 1] = rgb[1] * light;
              data[4 * off + 2] = rgb[2] * light;
              data[4 * off + 3] = 255;
            }
          }
          ax = bx;
          ay = by;
          az = bz;
        }
      }
    },
    end() {
      ctx.putImageData(image, 0, 0);
    },
    dispose() {},
  };
}

function project(p, camera) {
  const delta = sub(p, camera.center);
  return camera.axes.map((axis) => dot(axis, delta));
}

function frame(scene) {
  const points = scene.frame || scene.paths.flatMap((path) => path.points);
  const min = [Infinity, Infinity, Infinity],
    max = min.map((x) => -x);
  for (const p of points)
    for (let i = 0; i < 3; i++) {
      min[i] = Math.min(min[i], p[i]);
      max[i] = Math.max(max[i], p[i]);
    }
  const center = min.map((x, i) => (x + max[i]) * 0.5);
  let radius = 0;
  for (const p of points) radius = Math.max(radius, Math.hypot(p[0] - center[0], p[2] - center[2]));
  return { center, width: 2 * radius + 4, height: max[1] - min[1] + 4 };
}

function camera(view, width, height) {
  const { scene, yaw, pitch, zoom } = view;
  const box = (scene.box ??= frame(scene));
  const s = Math.sin(yaw),
    c = Math.cos(yaw),
    u = Math.sin(pitch),
    v = Math.cos(pitch);
  const axes = [
    [c, 0, s],
    [u * s, v, -u * c],
    [-v * s, u, v * c],
  ];
  const k = 0.91 * zoom * Math.min(width / box.width, height / box.height);
  return { center: box.center, axes, k, width, height };
}

export function inspect(view, x, y) {
  const cam = view.camera;
  if (!cam) return;
  let best = Infinity,
    label;
  for (const { point, text } of view.scene.picks) {
    const [a, b, z] = project(point, cam);
    const d = (x - cam.width / 2 - a * cam.k) ** 2 + (y - cam.height / 2 + b * cam.k) ** 2;
    const score = d - z * cam.k * 0.55;
    if (d < 18 ** 2 && score < best) {
      best = score;
      label = text;
    }
  }
  return label;
}

export function surface(grid, views, signal, prepare) {
  const canvas = document.createElement('canvas');
  canvas.className = 'cs-surface';
  canvas.setAttribute('aria-hidden', 'true');
  grid.append(canvas);
  let renderer,
    gl,
    dirty = true,
    previous = 0,
    request = 0,
    host = grid,
    expanded;
  const invalidate = () => {
    dirty = true;
    schedule();
  };
  const resize = new ResizeObserver(invalidate);
  resize.observe(grid);
  const visible = new IntersectionObserver((entries) => {
    for (const entry of entries) views.find((v) => v.stage === entry.target).visible = entry.isIntersecting;
    invalidate();
  });
  views.forEach((v) => {
    v.invalidate = invalidate;
    visible.observe(v.stage);
    resize.observe(v.stage);
  });

  function schedule() {
    if (!request && !signal.aborted && !document.hidden) request = requestAnimationFrame(paint);
  }
  function paint(now) {
    request = 0;
    const active = views.filter((v) => (expanded ? v === expanded : v.visible));
    if (!active.length || (document.querySelector('.cs-dialog[open]') && !expanded)) return;
    const dt = Math.min(0.05, (now - previous) / 1000);
    previous = now;
    const spinning = active.some((v) => v.play && !v.dragging);
    if (!dirty && !spinning) return;
    if (!renderer) {
      gl = canvas.getContext('webgl2', { alpha: true, antialias: true, failIfMajorPerformanceCaveat: true });
      renderer = gl ? webgl(gl) : software(canvas.getContext('2d'));
    }
    if (gl) {
      for (const v of active) prepare(v.scene, invalidate);
      if (active.some((v) => v.scene.geometry.pending)) return;
    }
    const rect = host.getBoundingClientRect();
    const ratio = Math.min(
      devicePixelRatio,
      gl ? 2 : spinning ? (views.length === 1 ? 0.75 : 0.85) : 1.25,
      4096 / rect.height,
      4096 / rect.width,
    );
    const width = Math.round(rect.width * ratio),
      height = Math.round(rect.height * ratio);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    renderer.begin(new Set(views.map((v) => v.scene)));
    for (const v of active) {
      if (v.play && !v.dragging) v.yaw += dt * 0.23;
      const r = v.stage.getBoundingClientRect();
      v.camera = camera(v, r.width, r.height);
      renderer.draw(
        v.scene,
        v.camera,
        ...[r.left - rect.left + host.scrollLeft, r.top - rect.top + host.scrollTop, r.width, r.height].map((n) =>
          Math.round(n * ratio),
        ),
      );
    }
    renderer.end?.();
    dirty = false;
    if (spinning) schedule();
  }
  canvas.addEventListener('webglcontextlost', (e) => e.preventDefault(), { signal });
  canvas.addEventListener(
    'webglcontextrestored',
    () => {
      renderer = null;
      invalidate();
    },
    { signal },
  );
  document.addEventListener('visibilitychange', invalidate, { signal });
  signal.addEventListener('abort', () => {
    cancelAnimationFrame(request);
    resize.disconnect();
    visible.disconnect();
    renderer?.dispose();
  });
  return (view, dialog) => {
    expanded = view;
    host = dialog || grid;
    host.append(canvas);
    invalidate();
  };
}
