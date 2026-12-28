import React, { useEffect, useRef, useState } from 'react';
import clsx from 'clsx';
import useBaseUrl from '@docusaurus/useBaseUrl';

import createScenes from './scenes';
import styles from './styles.module.css';

// Shown while the recording is being downloaded
const LABELS = ['Single objective', 'Multi-objective', 'Genetic Programming'];

// The view goes from one side to the other while the task is running
const START = { yaw: -0.55, tilt: 0 };

/** Optimization tasks executed by Opytimizer, replayed on a canvas. */
export default function HeroAnimation() {
  const url = useBaseUrl('/home/animation.json');
  const [scenes, setScenes] = useState(null);
  const [current, setCurrent] = useState(0);
  const [playing, setPlaying] = useState(true);

  const canvasRef = useRef(null);
  const statusRef = useRef(null);
  const barsRef = useRef([]);
  // Changes at every frame, so it is kept out of the state of React
  const clockRef = useRef({ time: 0, ...START, drag: null });

  useEffect(() => {
    let active = true;
    fetch(url)
      .then((response) => (response.ok ? response.json() : Promise.reject(response.status)))
      .then((recording) => active && setScenes(createScenes(recording)))
      .catch(() => {});

    return () => {
      active = false;
    };
  }, [url]);

  // Without animations, shows the result of each task
  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      clockRef.current.time = Infinity;
      setPlaying(false);
    }
  }, []);

  useEffect(() => {
    if (!scenes) return undefined;

    const canvas = canvasRef.current;
    const context = canvas.getContext('2d');
    const clock = clockRef.current;
    const scene = scenes[current];
    let request = null;
    let previous = null;
    let visible = true;

    const draw = () => {
      const { width, height } = canvas.getBoundingClientRect();
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      if (!width) return;
      if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
      if (canvas.height !== Math.round(height * ratio)) canvas.height = Math.round(height * ratio);

      const progress = Math.min(1, clock.time / scene.duration);
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      context.clearRect(0, 0, width, height);
      scene.draw({ context, width, height, yaw: clock.yaw, tilt: clock.tilt, progress });

      statusRef.current.textContent = scene.status(progress);
      barsRef.current.forEach((bar, i) => {
        if (bar) bar.style.transform = `scaleX(${i === current ? progress : 0})`;
      });
    };

    const tick = (now) => {
      // Long gaps, such as those of a hidden tab, do not skip the animation
      const elapsed = previous === null ? 0 : Math.min(now - previous, 60);
      previous = now;
      clock.time += elapsed;
      if (!clock.drag) clock.yaw += elapsed * 0.00012;

      if (clock.time > scene.duration + scene.hold) {
        Object.assign(clock, START, { time: 0 });
        setCurrent((current + 1) % scenes.length);
        return;
      }
      draw();
      request = requestAnimationFrame(tick);
    };

    const update = () => {
      cancelAnimationFrame(request);
      previous = null;
      if (playing && visible) request = requestAnimationFrame(tick);
      else draw();
    };

    const size = new ResizeObserver(draw);
    const screen = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      update();
    });
    size.observe(canvas);
    screen.observe(canvas);
    clock.draw = draw;
    update();

    return () => {
      cancelAnimationFrame(request);
      size.disconnect();
      screen.disconnect();
    };
  }, [scenes, current, playing]);

  const select = (i) => {
    Object.assign(clockRef.current, START, { time: playing ? 0 : Infinity });
    setCurrent(i);
    if (i === current) clockRef.current.draw?.();
  };

  const toggle = () => {
    // Playing a task that is over starts it again
    if (!playing && scenes && clockRef.current.time >= scenes[current].duration) {
      clockRef.current.time = 0;
    }
    setPlaying(!playing);
  };

  const scene = scenes?.[current];
  const rotates = scene?.rotates;

  const onPointerDown = (event) => {
    if (!rotates) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    clockRef.current.drag = [event.clientX, event.clientY];
  };
  const onPointerMove = (event) => {
    const clock = clockRef.current;
    if (!clock.drag) return;
    clock.yaw += (event.clientX - clock.drag[0]) * 0.008;
    clock.tilt = Math.min(0.6, Math.max(-0.4, clock.tilt + (event.clientY - clock.drag[1]) * 0.005));
    clock.drag = [event.clientX, event.clientY];
    if (!playing) clock.draw?.();
  };
  const onPointerUp = () => {
    clockRef.current.drag = null;
  };

  return (
    <div className={styles.player}>
      <canvas
        ref={canvasRef}
        className={clsx(styles.canvas, rotates && styles.rotates)}
        role="img"
        aria-label={scene ? `${scene.title}. ${scene.description}` : 'Optimization tasks'}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
      />
      <div className={styles.caption}>
        <span>{scene?.title ?? ' '}</span>
        <span ref={statusRef} className={styles.status} />
      </div>
      <div className={styles.controls}>
        <button
          type="button"
          className={styles.play}
          onClick={toggle}
          aria-label={playing ? 'Pause the animation' : 'Play the animation'}>
          <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
            <path d={playing ? 'M4 3h3v10H4zM9 3h3v10H9z' : 'M4.5 2.5v11l9-5.5z'} fill="currentColor" />
          </svg>
        </button>
        {LABELS.map((label, i) => (
          <button
            key={label}
            type="button"
            aria-pressed={i === current}
            className={clsx(styles.scene, i === current && styles.active)}
            onClick={() => select(i)}>
            {label}
            <span className={styles.track}>
              <span
                className={styles.bar}
                ref={(element) => {
                  barsRef.current[i] = element;
                }}
              />
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}
