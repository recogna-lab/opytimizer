/**
 * Drawing functions of the Pareto fronts.
 *
 * Each one draws a scene on a canvas and returns the position of its points on the
 * screen, which is used to find the point under the pointer.
 */

const MARGIN = { left: 58, right: 18, top: 14, bottom: 42 };
const RADIUS = 2.6;

/** Name of the i-th objective (from zero), e.g., f₁. */
export function objectiveName(i) {
  const digits = String(i + 1).split('');
  return `f${digits.map((d) => String.fromCharCode(0x2080 + Number(d))).join('')}`;
}

/** Round values that split [low, high] into about `count` intervals. */
function ticks(low, high, count) {
  const raw = (high - low) / count;
  const base = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((s) => s * base).find((s) => s >= raw * 0.99);
  const values = [];
  for (let i = Math.ceil(low / step - 1e-9); i * step <= high + step * 1e-9; i += 1) {
    values.push(i * step);
  }
  return values;
}

function format(value) {
  const size = Math.abs(value);
  if (size < 1e-12) return '0';
  if (size >= 1e5 || size < 1e-3) return value.toExponential(1).replace('+', '');
  return String(Number(value.toPrecision(4)));
}

function line(context, a, b) {
  context.beginPath();
  context.moveTo(a[0], a[1]);
  context.lineTo(b[0], b[1]);
  context.stroke();
}

function dot(context, x, y, radius) {
  context.beginPath();
  context.arc(x, y, radius, 0, 2 * Math.PI);
  context.fill();
}

/** Point under the pointer: dark dot with a ring of the color of the surface. */
function highlight(context, theme, point) {
  context.globalAlpha = 1;
  context.fillStyle = theme.surface;
  dot(context, point.x, point.y, 7);
  context.fillStyle = theme.ink;
  dot(context, point.x, point.y, 5);
}

/** Closest point to (x, y) within the reach of the pointer. */
export function pick(projected, x, y, reach = 16) {
  let best = null;
  let smallest = reach * reach;
  projected.forEach((point) => {
    const distance = (point.x - x) ** 2 + (point.y - y) ** 2;
    // Between overlapping points, the one in front wins
    if (distance < smallest - (best ? 1e-9 : 0)) {
      smallest = distance;
      best = point;
    }
  });
  return best;
}

export function draw2D({ context, width, height, theme, view, points, ranges, hover }) {
  const w = width - MARGIN.left - MARGIN.right;
  const h = height - MARGIN.top - MARGIN.bottom;
  const center = [MARGIN.left + w / 2 + view.panX, MARGIN.top + h / 2 + view.panY];
  const scales = ranges.slice(0, 2).map(([low, high], i) => {
    const size = ((i ? -h : w) * 0.92 * view.zoom) / (high - low);
    const middle = (low + high) / 2;
    return {
      map: (value) => center[i] + (value - middle) * size,
      invert: (position) => middle + (position - center[i]) / size,
    };
  });
  const [sx, sy] = scales;

  context.font = `12px ${theme.font}`;
  context.lineWidth = 1;
  context.strokeStyle = theme.grid;
  context.fillStyle = theme.ink;

  context.textAlign = 'center';
  context.textBaseline = 'top';
  ticks(sx.invert(MARGIN.left), sx.invert(MARGIN.left + w), Math.max(3, w / 90)).forEach((t) => {
    line(context, [sx.map(t), MARGIN.top], [sx.map(t), MARGIN.top + h]);
    context.fillText(format(t), sx.map(t), MARGIN.top + h + 6);
  });
  context.textAlign = 'right';
  context.textBaseline = 'middle';
  ticks(sy.invert(MARGIN.top + h), sy.invert(MARGIN.top), Math.max(3, h / 55)).forEach((t) => {
    line(context, [MARGIN.left, sy.map(t)], [MARGIN.left + w, sy.map(t)]);
    context.fillText(format(t), MARGIN.left - 6, sy.map(t));
  });

  context.font = `italic 14px ${theme.font}`;
  context.textAlign = 'center';
  context.fillText(objectiveName(0), MARGIN.left + w / 2, height - 9);
  context.fillText(objectiveName(1), 12, MARGIN.top + h / 2);

  context.save();
  context.beginPath();
  context.rect(MARGIN.left, MARGIN.top, w, h);
  context.clip();
  context.fillStyle = theme.mark;
  const projected = [];
  points.forEach((p, index) => {
    const x = sx.map(p[0]);
    const y = sy.map(p[1]);
    if (x < MARGIN.left - 3 || x > MARGIN.left + w + 3) return;
    if (y < MARGIN.top - 3 || y > MARGIN.top + h + 3) return;
    dot(context, x, y, RADIUS);
    projected.push({ x, y, index });
  });
  const chosen = hover && projected.find((p) => p.index === hover.index);
  if (chosen) highlight(context, theme, chosen);
  context.restore();

  return projected;
}

export function draw3D({ context, width, height, theme, view, axes, points, ranges, hover }) {
  const size = Math.min(width * 0.56, height * 0.57) * view.zoom;
  const [cy, sy] = [Math.cos(view.yaw), Math.sin(view.yaw)];
  const [cp, sp] = [Math.cos(view.pitch), Math.sin(view.pitch)];

  // Orthographic projection of the unit cube centered at the origin. The third axis
  // points up and larger depths are closer to the viewer
  const project = ([a, b, c]) => {
    const x = a * cy - b * sy;
    const depth = a * sy + b * cy;
    return [
      width / 2 + x * size,
      height / 2 - 6 - (c * cp - depth * sp) * size,
      depth * cp + c * sp,
    ];
  };
  const facing = [sy * cp, cy * cp, sp];
  const back = facing.map((f) => (f > 0 ? -0.5 : 0.5));
  const limits = axes.map((axis) => ranges[axis]);
  const marks = limits.map(([low, high]) =>
    ticks(low, high, 4).map((t) => [t, (t - low) / (high - low) - 0.5]),
  );

  // Grid of the three faces behind the points
  context.lineWidth = 1;
  context.strokeStyle = theme.grid;
  for (let normal = 0; normal < 3; normal += 1) {
    const others = [0, 1, 2].filter((d) => d !== normal);
    others.forEach((along, k) => {
      const across = others[1 - k];
      [[0, -0.5], ...marks[along], [0, 0.5]].forEach(([, position]) => {
        const a = [0, 0, 0];
        a[normal] = back[normal];
        a[along] = position;
        a[across] = -0.5;
        const b = [...a];
        b[across] = 0.5;
        line(context, project(a), project(b));
      });
    });
  }

  // Labels on the outline of the cube, away from its center
  const middle = project([0, 0, 0]);
  context.fillStyle = theme.ink;
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  for (let along = 0; along < 3; along += 1) {
    const [u, v] = [0, 1, 2].filter((d) => d !== along);
    const edges = [
      [back[u], -back[v]],
      [-back[u], back[v]],
    ].map(([pu, pv]) => {
      const at = (position) => {
        const p = [0, 0, 0];
        p[along] = position;
        p[u] = pu;
        p[v] = pv;
        return project(p);
      };
      return { at, center: at(0) };
    });
    // The vertical axis goes to the left and the others to the bottom
    edges.sort((a, b) =>
      along === 2 ? a.center[0] - b.center[0] : b.center[1] - a.center[1],
    );
    const { at, center } = edges[0];
    const start = at(-0.5);
    const end = at(0.5);
    const length = Math.hypot(end[0] - start[0], end[1] - start[1]);
    if (length > 30) {
      // Unit vector perpendicular to the edge, pointing outwards
      let out = [-(end[1] - start[1]) / length, (end[0] - start[0]) / length];
      const side = out[0] * (center[0] - middle[0]) + out[1] * (center[1] - middle[1]);
      if (side < 0) out = out.map((d) => -d);

      context.font = `11px ${theme.font}`;
      const every = Math.ceil((26 * marks[along].length) / length);
      marks[along].forEach(([value, position], i) => {
        if (i % every) return;
        const p = at(position);
        context.fillText(format(value), p[0] + out[0] * 18, p[1] + out[1] * 13);
      });
      context.font = `italic 15px ${theme.font}`;
      const name = objectiveName(axes[along]);
      const x = Math.min(width - 10, Math.max(10, center[0] + out[0] * 46));
      context.fillText(name, x, center[1] + out[1] * 32);
    }
  }

  const projected = points.map((p, index) => {
    const position = axes.map((axis, d) => {
      const [low, high] = limits[d];
      return (p[axis] - low) / (high - low) - 0.5;
    });
    const [x, y, depth] = project(position);
    return { x, y, depth, index };
  });
  projected.sort((a, b) => a.depth - b.depth);

  // Points closer to the viewer are larger and more opaque
  context.fillStyle = theme.mark;
  projected.forEach(({ x, y, depth }) => {
    const near = Math.min(1, Math.max(0, (depth + 0.75) / 1.5));
    context.globalAlpha = 0.35 + 0.65 * near;
    dot(context, x, y, RADIUS * (0.75 + 0.5 * near));
  });
  const chosen = hover && projected.find((p) => p.index === hover.index);
  if (chosen) highlight(context, theme, chosen);
  context.globalAlpha = 1;

  return projected.reverse();
}

export function drawParallel({ context, width, height, theme, points, ranges, hover }) {
  const m = ranges.length;
  const top = 30;
  const bottom = height - 34;
  const x = (i) => 44 + ((width - 88) * i) / (m - 1);
  const y = (value, i) => {
    const [low, high] = ranges[i];
    return bottom - ((value - low) / (high - low)) * (bottom - top);
  };
  const trace = (p) => {
    context.beginPath();
    p.forEach((value, i) => context.lineTo(x(i), y(value, i)));
    context.stroke();
  };

  context.lineWidth = 1;
  context.strokeStyle = theme.mark;
  context.globalAlpha = 0.12;
  points.forEach(trace);
  context.globalAlpha = 1;

  context.strokeStyle = theme.grid;
  context.fillStyle = theme.ink;
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  ranges.forEach(([low, high], i) => {
    line(context, [x(i), top], [x(i), bottom]);
    context.font = `11px ${theme.font}`;
    context.fillText(format(high), x(i), top - 11);
    context.fillText(format(low), x(i), bottom + 11);
    context.font = `italic 14px ${theme.font}`;
    context.fillText(objectiveName(i), x(i), bottom + 26);
  });

  if (hover && points[hover.index]) {
    context.strokeStyle = theme.ink;
    context.lineWidth = 2;
    trace(points[hover.index]);
  }

  const projected = [];
  points.forEach((p, index) =>
    p.forEach((value, i) => projected.push({ x: x(i), y: y(value, i), index })),
  );
  return projected;
}
