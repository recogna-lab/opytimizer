/**
 * Scenes of the home page. Each one receives the recording of an optimization task
 * (see `scripts/generate_home_animation.py`) and draws any instant of it on a canvas.
 */

const INK = '#e6edff';
const MUTED = 'rgba(190, 208, 255, 0.55)';
const FAINT = 'rgba(150, 175, 255, 0.18)';
const AMBER = '#ffb84d';
const RAMP = [
  [13, 27, 74],
  [24, 72, 160],
  [44, 134, 226],
  [128, 214, 255],
];

const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const mix = (a, b, t) => a + (b - a) * t;
const ease = (t) => t * t * (3 - 2 * t);

/** Color of the blue ramp for a value between 0 and 1. */
function ramp(value, alpha = 1) {
  const position = clamp(value, 0, 1) * (RAMP.length - 1);
  const i = Math.min(Math.floor(position), RAMP.length - 2);
  const [r, g, b] = RAMP[i].map((c, k) => Math.round(mix(c, RAMP[i + 1][k], position - i)));
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/** Projection of points within [-1, 1], where the third coordinate points up. */
function camera({ width, height, yaw, pitch, scale, lift = 0 }) {
  const size = Math.min(width, height * 1.25) * scale;
  const [cy, sy, cp, sp] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
  return ([x, y, z]) => {
    const u = x * cy - y * sy;
    const v = x * sy + y * cy;
    const depth = v * cp - z * sp;
    const perspective = 4 / (4 + depth);
    return {
      x: width / 2 + u * size * perspective,
      y: height / 2 + lift * height - (v * sp + z * cp) * size * perspective,
      depth,
    };
  };
}

function path(context, points) {
  context.beginPath();
  points.forEach(({ x, y }, i) => (i ? context.lineTo(x, y) : context.moveTo(x, y)));
}

function dot(context, x, y, radius) {
  context.beginPath();
  context.arc(x, y, radius, 0, 2 * Math.PI);
  context.fill();
}

/** Coordinates of every point between two frames of a recording. */
function between(frames, position) {
  const time = clamp(position, 0, frames.length - 1);
  const i = Math.min(Math.floor(time), frames.length - 2);
  const t = time - i;
  return frames[i].map((a, k) => a.map((value, j) => mix(value, frames[i + 1][k][j], t)));
}

// Swarm --------------------------------------------------------------------------------

const BOUND = 5.12;
const CELLS = 46;

const rastrigin = (x, y) =>
  20 + x * x + y * y - 10 * (Math.cos(2 * Math.PI * x) + Math.cos(2 * Math.PI * y));
const elevation = (x, y) => (rastrigin(x, y) / 80) * 0.6 - 0.35;
const onSurface = ([x, y], gap = 0) => [x / BOUND, y / BOUND, elevation(x, y) + gap];

function swarm({ frames }) {
  const axis = Array.from({ length: CELLS + 1 }, (_, i) => mix(-BOUND, BOUND, i / CELLS));
  const vertices = axis.flatMap((y) => axis.map((x) => onSurface([x, y])));
  const cells = [];
  for (let row = 0; row < CELLS; row += 1) {
    for (let column = 0; column < CELLS; column += 1) {
      const first = row * (CELLS + 1) + column;
      const corners = [first, first + 1, first + CELLS + 2, first + CELLS + 1];
      const level = corners.reduce((sum, k) => sum + vertices[k][2], 0) / 4;
      cells.push({ corners, color: ramp((level + 0.35) / 0.6) });
    }
  }

  return {
    label: 'Single objective',
    title: 'PSO on the Rastrigin function',
    description:
      'Forty particles spread over a surface with many valleys gather at its lowest point.',
    duration: 6500,
    hold: 2500,
    rotates: true,
    status: (progress) => `Iteration ${Math.round(mix(1, frames.length, progress))}`,
    draw({ context, width, height, yaw, tilt, progress }) {
      const project = camera({
        width, height, yaw: yaw + 0.6, pitch: 0.72 + tilt, scale: 0.315, lift: -0.01,
      });
      const projected = vertices.map(project);

      cells
        .map(({ corners, color }) => {
          const points = corners.map((k) => projected[k]);
          return { points, color, depth: points.reduce((sum, p) => sum + p.depth, 0) };
        })
        .sort((a, b) => b.depth - a.depth)
        .forEach(({ points, color }) => {
          path(context, points);
          context.closePath();
          context.fillStyle = color;
          context.strokeStyle = color;
          context.lineWidth = 0.7;
          context.fill();
          context.stroke();
        });

      const time = progress * (frames.length - 1);
      const trail = [1.5, 1.2, 0.9, 0.6, 0.3, 0].map((delay) => between(frames, time - delay));
      trail[0].forEach((_, k) => {
        const points = trail.map((positions) => project(onSurface(positions[k], 0.03)));
        path(context, points);
        context.strokeStyle = 'rgba(255, 184, 77, 0.45)';
        context.lineWidth = 1.6;
        context.stroke();

        const { x, y } = points[points.length - 1];
        context.fillStyle = 'rgba(6, 12, 34, 0.75)';
        dot(context, x, y, 5);
        context.fillStyle = AMBER;
        dot(context, x, y, 3.7);
      });
    },
  };
}

// Front --------------------------------------------------------------------------------

const LIMIT = 1.5;

/** The box of the objectives, [0, 1.5]³, centered at the origin. */
const inBox = (point) => point.map((value) => (value / LIMIT) * 1.4 - 0.7);

/** Lines over the true front of DTLZ2, which is an eighth of a sphere. */
function sphereLines(count = 6, steps = 24) {
  const lines = [];
  for (let i = 0; i <= count; i += 1) {
    const a = (i / count) * (Math.PI / 2);
    const parallel = [];
    const meridian = [];
    for (let j = 0; j <= steps; j += 1) {
      const b = (j / steps) * (Math.PI / 2);
      parallel.push([Math.cos(a) * Math.cos(b), Math.cos(a) * Math.sin(b), Math.sin(a)]);
      meridian.push([Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), Math.sin(b)]);
    }
    lines.push(parallel.map(inBox), meridian.map(inBox));
  }
  return lines;
}

function front({ frames, step }) {
  const lines = sphereLines();
  const axes = [[1.25, 0, 0], [0, 1.25, 0], [0, 0, 1.25]];

  return {
    label: 'Multi-objective',
    title: 'RVEA on DTLZ2, with 3 objectives',
    description:
      'A population of solutions moves toward the Pareto front, an eighth of a sphere, and spreads over it.',
    duration: 6500,
    hold: 3000,
    rotates: true,
    status: (progress) =>
      `Generation ${Math.max(1, Math.round(progress * (frames.length - 1)) * step)}`,
    draw({ context, width, height, yaw, tilt, progress }) {
      const project = camera({
        width, height, yaw: yaw + 3.93, pitch: 0.42 + tilt, scale: 0.42, lift: 0,
      });

      context.lineWidth = 1;
      context.strokeStyle = FAINT;
      lines.forEach((points) => {
        path(context, points.map(project));
        context.stroke();
      });

      const origin = project(inBox([0, 0, 0]));
      context.strokeStyle = MUTED;
      context.fillStyle = INK;
      context.font = 'italic 14px system-ui, sans-serif';
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      axes.forEach((axis, i) => {
        const end = project(inBox(axis));
        path(context, [origin, end]);
        context.stroke();
        const name = project(inBox(axis.map((value) => value * 1.09)));
        context.fillText(`f${'₁₂₃'[i]}`, name.x, name.y);
      });

      // Solutions fade in as they enter the box
      between(frames, progress * (frames.length - 1))
        .map((fit) => ({ ...project(inBox(fit)), fit, far: Math.max(...fit) }))
        .filter(({ far }) => far < LIMIT * 1.25)
        .sort((a, b) => b.depth - a.depth)
        .forEach(({ x, y, depth, fit, far }) => {
          context.globalAlpha = clamp((LIMIT * 1.25 - far) / (LIMIT * 0.25), 0, 1);
          const radius = 4.2 - depth * 1.1;
          context.fillStyle = 'rgba(6, 12, 34, 0.8)';
          dot(context, x, y, radius + 1.2);
          // From one objective to another, the color goes from blue to amber
          const t = clamp(fit[2] / (Math.hypot(...fit) || 1), 0, 1);
          const color = [[92, 178, 255], [255, 184, 77]];
          const [r, g, b] = color[0].map((c, k) => Math.round(mix(c, color[1][k], t)));
          context.fillStyle = `rgb(${r}, ${g}, ${b})`;
          dot(context, x, y, radius);
        });
      context.globalAlpha = 1;
    },
  };
}

// Formula ------------------------------------------------------------------------------

function formula({ x, y, steps }) {
  const low = Math.min(...y) - 2;
  const high = Math.max(...y) + 2;
  const locate = (progress) => {
    const time = progress * (steps.length - 1);
    const i = Math.min(Math.floor(time), steps.length - 1);
    // Most of each step shows the formula, and the end of it changes to the next one
    return { i, t: ease(clamp((time - i - 0.55) / 0.45, 0, 1)) };
  };
  const shown = (progress) => {
    const { i, t } = locate(progress);
    return steps[Math.min(steps.length - 1, i + (t > 0.5 ? 1 : 0))];
  };

  return {
    label: 'Genetic Programming',
    title: 'GP looking for the formula behind the data',
    description:
      'A curve given by a formula changes until it goes through every point of the data.',
    duration: 6500,
    hold: 3500,
    rotates: false,
    status: (progress) => `Generation ${shown(progress).iteration}`,
    draw({ context, width, height, progress }) {
      const { i, t } = locate(progress);
      const next = steps[Math.min(i + 1, steps.length - 1)];
      const margin = { x: width * 0.06, top: height * 0.2, bottom: height * 0.08 };
      const sx = (value) =>
        mix(margin.x, width - margin.x, (value - x[0]) / (x[x.length - 1] - x[0]));
      const sy = (value) =>
        mix(height - margin.bottom, margin.top, (value - low) / (high - low));

      context.strokeStyle = FAINT;
      context.lineWidth = 1;
      for (let k = -6; k <= 6; k += 2) {
        path(context, [{ x: sx(k), y: margin.top }, { x: sx(k), y: height - margin.bottom }]);
        context.stroke();
      }
      path(context, [{ x: margin.x, y: sy(0) }, { x: width - margin.x, y: sy(0) }]);
      context.strokeStyle = MUTED;
      context.stroke();

      context.save();
      context.beginPath();
      context.rect(margin.x, margin.top, width - 2 * margin.x, height - margin.top - margin.bottom);
      context.clip();
      const curve = x.map((value, k) => ({
        x: sx(value),
        y: sy(mix(steps[i].y[k], next.y[k], t)),
      }));
      context.lineJoin = 'round';
      path(context, curve);
      context.strokeStyle = 'rgba(92, 178, 255, 0.25)';
      context.lineWidth = 9;
      context.stroke();
      context.strokeStyle = '#5cb2ff';
      context.lineWidth = 3;
      context.stroke();
      context.restore();

      context.fillStyle = AMBER;
      x.forEach((value, k) => {
        if (k % 4 === 0) dot(context, sx(value), sy(y[k]), 3.4);
      });

      const text = `f(x) = ${shown(progress).formula}`;
      let size = Math.min(24, width / 18);
      context.font = `600 ${size}px ui-monospace, Consolas, monospace`;
      size *= Math.min(1, (width * 0.92) / context.measureText(text).width);
      context.font = `600 ${size}px ui-monospace, Consolas, monospace`;
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      context.fillStyle = INK;
      // The formula fades out and in when it is replaced
      context.globalAlpha = clamp(Math.abs(t - 0.5) * 4 - 0.2, 0, 1);
      context.fillText(text, width / 2, height * 0.09);
      context.globalAlpha = 1;
    },
  };
}

export default function createScenes(recording) {
  return [swarm(recording.swarm), front(recording.front), formula(recording.formula)];
}
