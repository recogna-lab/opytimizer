import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import useBaseUrl from '@docusaurus/useBaseUrl';
import { useColorMode } from '@docusaurus/theme-common';

import { draw2D, draw3D, drawParallel, objectiveName, pick } from './plot';
import styles from './styles.module.css';

const VIEWS = {
  scatter3D: { yaw: 0.7, pitch: 0.45, zoom: 1, panX: 0, panY: 0 },
  scatter2D: { yaw: 0, pitch: 0, zoom: 1, panX: 0, panY: 0 },
};

/** Loads a front (once it is close to the screen) and the range of each objective. */
function useFront(url, visible) {
  const [state, setState] = useState({ url: null, front: null, failed: false });

  useEffect(() => {
    if (!visible) return undefined;
    let active = true;

    fetch(url)
      .then((response) => {
        if (!response.ok) throw new Error(response.statusText);
        return response.json();
      })
      .then((points) => {
        const ranges = points[0].map((_, i) => {
          const values = points.map((p) => p[i]);
          const low = Math.min(...values);
          const high = Math.max(...values);
          return high > low ? [low, high] : [low - 0.5, high + 0.5];
        });
        if (active) setState({ url, front: { points, ranges }, failed: false });
      })
      .catch(() => active && setState({ url, front: null, failed: true }));

    return () => {
      active = false;
    };
  }, [url, visible]);

  return state;
}

/**
 * Interactive Pareto front of a benchmark problem.
 *
 * Props:
 *   problem: name of the problem, as in `static/fronts/<problem>_<M>.json`.
 *   objectives: numbers of objectives available. The last one is shown first.
 */
export default function ParetoFront({ problem, objectives = [2, 3] }) {
  const { colorMode } = useColorMode();
  const [m, setM] = useState(objectives[objectives.length - 1]);
  const [axes, setAxes] = useState([0, 1, 2]);
  const [parallel, setParallel] = useState(false);
  const [visible, setVisible] = useState(false);
  const [width, setWidth] = useState(0);
  const [hover, setHover] = useState(null);

  const mode = m === 2 ? 'scatter2D' : 'scatter3D';
  const [view, setView] = useState(VIEWS[mode]);

  const boxRef = useRef(null);
  const canvasRef = useRef(null);
  const projectedRef = useRef([]);
  const pointersRef = useRef(new Map());

  const url = useBaseUrl(`/fronts/${problem}_${m}.json`);
  const { front, failed } = useFront(url, visible);
  // The previous front stays on the screen until the next one is loaded
  const current = front?.points[0].length === m ? front : null;
  const height = Math.round(Math.min(460, Math.max(280, width * 0.72)));

  // Fronts are only downloaded when they are about to be seen
  useEffect(() => {
    const box = boxRef.current;
    const size = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    const screen = new IntersectionObserver(
      ([entry]) => entry.isIntersecting && setVisible(true),
      { rootMargin: '400px' },
    );
    size.observe(box);
    screen.observe(box);

    return () => {
      size.disconnect();
      screen.disconnect();
    };
  }, []);

  useEffect(() => {
    if (!width || (!current && !failed)) return;
    const canvas = canvasRef.current;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    const context = canvas.getContext('2d');
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    if (!current) return;

    const css = getComputedStyle(boxRef.current);
    const theme = {
      mark: css.getPropertyValue('--front-mark').trim(),
      ink: css.getPropertyValue('--front-ink').trim(),
      grid: css.getPropertyValue('--front-grid').trim(),
      surface: css.getPropertyValue('--front-surface').trim(),
      font: css.fontFamily,
    };
    const scene = { context, width, height, theme, view, axes, hover, ...current };

    if (parallel) projectedRef.current = drawParallel(scene);
    else projectedRef.current = mode === 'scatter2D' ? draw2D(scene) : draw3D(scene);
  }, [width, height, current, failed, view, axes, hover, parallel, mode, colorMode]);

  const zoomBy = useCallback((factor) => {
    setView((v) => ({ ...v, zoom: Math.min(12, Math.max(0.5, v.zoom * factor)) }));
  }, []);

  const move = useCallback(
    (dx, dy) => {
      setView((v) => {
        if (mode === 'scatter2D') return { ...v, panX: v.panX + dx, panY: v.panY + dy };
        const pitch = Math.min(1.57, Math.max(-1.57, v.pitch + dy * 0.008));
        return { ...v, yaw: v.yaw + dx * 0.008, pitch };
      });
    },
    [mode],
  );

  // The wheel only zooms after the chart is clicked, so that the page still scrolls
  useEffect(() => {
    const canvas = canvasRef.current;
    const onWheel = (event) => {
      if (parallel || document.activeElement !== canvas) return;
      event.preventDefault();
      zoomBy(Math.exp(-event.deltaY * 0.0015));
    };
    canvas.addEventListener('wheel', onWheel, { passive: false });

    return () => canvas.removeEventListener('wheel', onWheel);
  }, [parallel, zoomBy]);

  const reset = () => {
    setView(VIEWS[mode]);
    setHover(null);
  };

  const selectM = (value) => {
    setM(value);
    setHover(null);
    setView(VIEWS[value === 2 ? 'scatter2D' : 'scatter3D']);
  };

  const onPointerDown = (event) => {
    event.currentTarget.setPointerCapture(event.pointerId);
    pointersRef.current.set(event.pointerId, [event.clientX, event.clientY]);
  };

  const onPointerUp = (event) => pointersRef.current.delete(event.pointerId);

  const onPointerMove = (event) => {
    const pointers = pointersRef.current;
    const previous = pointers.get(event.pointerId);

    if (previous && !parallel) {
      const now = [event.clientX, event.clientY];
      if (pointers.size === 2) {
        // Pinch: the other finger is the reference of the distance
        const [other] = [...pointers].filter(([id]) => id !== event.pointerId);
        const distance = (p) => Math.hypot(p[0] - other[1][0], p[1] - other[1][1]);
        zoomBy(distance(now) / Math.max(1, distance(previous)));
      } else {
        move(now[0] - previous[0], now[1] - previous[1]);
      }
      pointers.set(event.pointerId, now);
      setHover(null);
      return;
    }

    const box = event.currentTarget.getBoundingClientRect();
    setHover(
      pick(projectedRef.current, event.clientX - box.left, event.clientY - box.top),
    );
  };

  const onKeyDown = (event) => {
    const steps = {
      ArrowLeft: [-20, 0],
      ArrowRight: [20, 0],
      ArrowUp: [0, -20],
      ArrowDown: [0, 20],
    };
    if (steps[event.key]) move(...steps[event.key]);
    else if (event.key === '+' || event.key === '=') zoomBy(1.2);
    else if (event.key === '-') zoomBy(1 / 1.2);
    else if (event.key === '0') reset();
    else return;
    event.preventDefault();
  };

  const tooltip = useMemo(() => {
    if (!hover || !current || !current.points[hover.index]) return null;
    return current.points[hover.index];
  }, [hover, current]);

  let hint = 'Drag to rotate, click and scroll to zoom, hover to read a point.';
  if (mode === 'scatter2D') hint = hint.replace('rotate', 'move');
  if (parallel) hint = 'Each line is a solution. Hover to read its objectives.';

  return (
    <figure className={styles.front} ref={boxRef}>
      <div className={styles.controls}>
        {objectives.length > 1 && (
          <div className={styles.group} role="group" aria-label="Number of objectives">
            {objectives.map((value) => (
              <button
                key={value}
                type="button"
                aria-pressed={value === m}
                onClick={() => selectM(value)}
              >
                M = {value}
              </button>
            ))}
          </div>
        )}
        {m > 3 && (
          <>
            <div className={styles.group} role="group" aria-label="Type of chart">
              <button type="button" aria-pressed={!parallel} onClick={() => setParallel(false)}>
                3D
              </button>
              <button type="button" aria-pressed={parallel} onClick={() => setParallel(true)}>
                All objectives
              </button>
            </div>
            {!parallel &&
              axes.map((axis, position) => (
                <select
                  key={position}
                  aria-label={`Objective of axis ${position + 1}`}
                  value={axis}
                  onChange={(event) => {
                    const chosen = Number(event.target.value);
                    // Choosing an objective in use swaps the two axes
                    setAxes((old) =>
                      old.map((a, i) => {
                        if (i === position) return chosen;
                        return a === chosen ? old[position] : a;
                      }),
                    );
                    setHover(null);
                  }}
                >
                  {Array.from({ length: m }, (_, i) => (
                    <option key={i} value={i}>
                      {objectiveName(i)}
                    </option>
                  ))}
                </select>
              ))}
          </>
        )}
        {!parallel && (
          <div className={`${styles.group} ${styles.right}`}>
            <button type="button" aria-label="Zoom out" onClick={() => zoomBy(1 / 1.3)}>
              −
            </button>
            <button type="button" aria-label="Zoom in" onClick={() => zoomBy(1.3)}>
              +
            </button>
            <button type="button" onClick={reset}>
              Reset
            </button>
          </div>
        )}
      </div>
      <div className={styles.plot} style={{ height }}>
        <canvas
          ref={canvasRef}
          tabIndex={0}
          role="img"
          aria-label={`Pareto front of ${problem} with ${m} objectives`}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerUp}
          onPointerLeave={() => setHover(null)}
          onDoubleClick={reset}
          onKeyDown={onKeyDown}
        />
        {!current && (
          <p className={styles.message}>
            {failed ? 'The Pareto front could not be loaded.' : 'Loading the Pareto front...'}
          </p>
        )}
        {tooltip && (
          <div
            className={styles.tooltip}
            style={{
              top: Math.min(hover.y + 12, Math.max(0, height - 30 - 21 * tooltip.length)),
              ...(hover.x > width / 2
                ? { right: width - hover.x + 12 }
                : { left: hover.x + 12 }),
            }}
          >
            {tooltip.map((value, i) => (
              <div key={i}>
                <span>{objectiveName(i)}</span>
                <strong>{value}</strong>
              </div>
            ))}
          </div>
        )}
      </div>
      <figcaption>
        Pareto front of <code>{problem}</code>
        {current && ` (${current.points.length} points)`}. {hint}{' '}
        <a href={url} download>
          Data
        </a>
      </figcaption>
    </figure>
  );
}
