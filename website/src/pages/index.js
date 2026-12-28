import React, { useState } from 'react';
import clsx from 'clsx';
import Link from '@docusaurus/Link';
import CodeBlock from '@theme/CodeBlock';
import Layout from '@theme/Layout';

import HeroAnimation from '@site/src/components/HeroAnimation';
import ParetoFront from '@site/src/components/ParetoFront';

const INSTALL = 'pip install opytimizer';
const REPOSITORY = 'https://github.com/recogna-lab/opytimizer';

const TASKS = [
  {
    title: 'Solve',
    description:
      'A space, an optimizer and a function. Your problem is any Python function that returns the value to be minimized.',
    to: '/docs/guides/standard-optimization',
    link: 'Standard optimization',
    code: `import numpy as np

from opytimizer import Opytimizer
from opytimizer.core import Function
from opytimizer.core.stopping import MaxIterations
from opytimizer.optimizers.single_objective.swarm import PSO
from opytimizer.spaces import SearchSpace


def sphere(x):
    return np.sum(x**2)


# 20 agents, 2 variables and 1 objective, between -10 and 10
space = SearchSpace(20, 2, 1, [-10, -10], [10, 10])

opt = Opytimizer(space, PSO(), Function(sphere))
opt.start(MaxIterations(100))

print(opt.space.best_agent.position, opt.space.best_agent.fit)`,
  },
  {
    title: 'Compare',
    description:
      'Give every algorithm the same budget of evaluations, whatever its population size, over standard benchmarks and several seeds.',
    to: '/docs/concepts/stopping-criteria',
    link: 'Stopping criteria',
    code: `BUDGET = 20_000
problem = CEC2022F4(10)
bounds = problem.lower_bound, problem.upper_bound

# Population size and how to create each optimizer
algorithms = {
    "PSO": (50, PSO),
    "CMA-ES": (50, CMAES),
    "L-SHADE": (180, lambda: LSHADE(MAX_NFE=BUDGET)),
}

for name, (n_agents, create) in algorithms.items():
    errors = []
    for seed in range(10):
        np.random.seed(seed)
        space = SearchSpace(n_agents, 10, 1, *bounds)
        opt = Opytimizer(space, create(), Function(problem))
        opt.start(MaxEvaluations(BUDGET))
        best = opt.space.best_agent.fit.item()
        errors.append(best - problem.optimal_value)

    print(f"{name:8} median error: {np.median(errors):.2f}")

# PSO      median error: 15.92
# CMA-ES   median error: 2.98
# L-SHADE  median error: 4.66`,
  },
  {
    title: 'Create',
    description:
      'Write only how the agents move. Evaluations, bounds, histories, plots and stopping criteria already work with your algorithm.',
    to: '/docs/guides/custom-optimizer',
    link: 'Creating a custom optimizer',
    code: `class LocalSampling(Optimizer):
    """Samples around the best solution, with steps that shrink over time."""

    def __init__(self, params=None):
        super().__init__()
        self.sigma = 1.0
        self.decay = 0.95
        self.build(params)

    def update(self, space):
        for agent in space.agents:
            noise = np.random.normal(0, self.sigma, agent.position.shape)
            agent.position = space.best_agent.position + noise
        self.sigma *= self.decay


opt = Opytimizer(space, LocalSampling({"sigma": 2.0}), function)`,
  },
];

const FRONTS = [
  { problem: 'DTLZ7', about: 'disconnected regions' },
  { problem: 'WFG2', about: 'convex and disconnected' },
  { problem: 'ZCAT18', about: 'mixed and partly degenerate' },
  { problem: 'RE37', about: 'design of a rocket injector' },
];

const NUMBERS = [
  { value: '161', label: 'benchmark problems', to: '/docs/benchmarks' },
  { value: '8', label: 'multi-objective metrics', to: '/docs/guides/multi-objective-metrics' },
  { value: '6', label: 'types of search space', to: '/docs/concepts/search-spaces' },
  { value: '2', label: 'backends: CPU and GPU', to: '/docs/concepts/environment-and-backends' },
];

const FEATURES = [
  {
    title: 'Established methods',
    Svg: require('@site/static/img/feature_dna.svg').default,
    to: '/docs/concepts/optimizers-taxonomy',
    description:
      'From GA, DE, PSO and CMA-ES to L-SHADE and L-SRTDE.',
  },
  {
    title: 'Multi and many objectives',
    Svg: require('@site/static/img/feature_front.svg').default,
    to: '/docs/guides/multi-objective-optimization',
    description:
      'NSGA-II, NSGA-III, MOEA/D and its CMA-ES variants, RVEA, SPEA2 and KnEA, with exact hypervolume, IGD and six other metrics.',
  },
  {
    title: 'CPU or GPU',
    Svg: require('@site/static/img/feature_cpu.svg').default,
    to: '/docs/guides/gpu-acceleration',
    description:
      'Tensorized optimizers and benchmarks run on NumPy or CuPy: change the environment, keep the code.',
  },
  {
    title: 'Ready-to-use benchmarks',
    Svg: require('@site/static/img/feature_benchmark.svg').default,
    to: '/docs/benchmarks',
    description:
      'Classic functions, CEC 2017 and 2022, ZDT, DTLZ, WFG and ZCAT, plus the real-world suites CEC 2011, CEC 2020 RC and RE.',
  },
  {
    title: 'More than real vectors',
    Svg: require('@site/static/img/feature_tree.svg').default,
    to: '/docs/concepts/search-spaces',
    description:
      'Boolean, grid, graph, tree and hypercomplex search spaces, including Genetic Programming.',
  },
  {
    title: 'Made for experiments',
    Svg: require('@site/static/img/feature_layers.svg').default,
    to: '/docs/concepts/callbacks-and-history',
    description:
      'Hyper-heuristics, histories, callbacks, checkpoints, evaluation budgets and export to IOHprofiler.',
  },
];

// The images are shared with the README and come from `scripts/generate_showcase.py`
const GALLERY = [
  {
    image: require('../../../assets/gallery_front.png').default,
    caption: 'Pareto front in 3D',
  },
  {
    image: require('../../../assets/gallery_many.png').default,
    caption: 'Six objectives in parallel coordinates',
  },
  {
    image: require('../../../assets/gallery_convergence.png').default,
    caption: 'Convergence of several optimizers',
  },
  {
    image: require('../../../assets/gallery_tree.png').default,
    caption: 'Formula found by Genetic Programming',
  },
];

function Install() {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(INSTALL);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Without access to the clipboard, the command can still be selected
    }
  };

  return (
    <div className="home-install">
      <code>{INSTALL}</code>
      <button type="button" onClick={copy}>
        {copied ? 'Copied' : 'Copy'}
      </button>
    </div>
  );
}

function Hero() {
  return (
    <header className="home-hero">
      <div className="container home-hero__grid">
        <div>
          <h1>Solve, compare and create metaheuristics</h1>
          <p>
            Opytimizer is a Python library that goes from evolution strategies to
            many-objective optimization. One API, from CPU to GPU.
          </p>
          <div className="home-hero__buttons">
            <Link className="button button--lg home-hero__primary" to="/docs">
              Get started
            </Link>
            <Link className="button button--lg home-hero__secondary" to="/docs/benchmarks">
              Explore the benchmarks
            </Link>
          </div>
          <Install />
        </div>
        <HeroAnimation />
      </div>
    </header>
  );
}

function Numbers() {
  return (
    <section className="home-numbers">
      <div className="container home-numbers__grid">
        {NUMBERS.map(({ value, label, to }) => (
          <Link key={label} to={to}>
            <strong>{value}</strong>
            <span>{label}</span>
          </Link>
        ))}
      </div>
    </section>
  );
}

function Tasks() {
  const [current, setCurrent] = useState(0);
  const { code, to, link } = TASKS[current];

  return (
    <section className="home-section">
      <div className="container home-tasks">
        <div>
          <h2>What do you need to do?</h2>
          {TASKS.map(({ title, description }, i) => (
            <button
              key={title}
              type="button"
              aria-pressed={i === current}
              className={clsx('home-task', i === current && 'home-task--active')}
              onClick={() => setCurrent(i)}>
              <strong>{title}</strong>
              <span>{description}</span>
            </button>
          ))}
        </div>
        <div className="home-tasks__code">
          <CodeBlock language="python">{code}</CodeBlock>
          <Link to={to}>Read the guide: {link}</Link>
        </div>
      </div>
    </section>
  );
}

function Fronts() {
  const [problem, setProblem] = useState(FRONTS[0].problem);

  return (
    <section className="home-section home-section--alt">
      <div className="container home-fronts">
        <div>
          <h2>Look at a problem from every side</h2>
          <p>
            Every benchmark is{' '}
            <Link to="/docs/benchmarks">documented with its equations</Link>, and the
            multi-objective ones have a Pareto front that you can rotate, zoom and read point
            by point.
          </p>
          <div className="home-chips">
            {FRONTS.map(({ problem: name, about }) => (
              <button
                key={name}
                type="button"
                aria-pressed={name === problem}
                className={clsx('home-chip', name === problem && 'home-chip--active')}
                onClick={() => setProblem(name)}>
                <strong>{name}</strong>
                <span>{about}</span>
              </button>
            ))}
          </div>
        </div>
        <ParetoFront problem={problem} objectives={[3]} />
      </div>
    </section>
  );
}

function Features() {
  return (
    <section className="home-section">
      <div className="container">
        <h2>What's inside</h2>
        <div className="home-features">
          {FEATURES.map(({ title, Svg, to, description }) => (
            <Link key={title} to={to} className="home-feature">
              <Svg aria-hidden="true" />
              <h3>{title}</h3>
              <p>{description}</p>
            </Link>
          ))}
        </div>
      </div>
    </section>
  );
}

function Gallery() {
  return (
    <section className="home-section home-section--alt">
      <div className="container">
        <h2>Plots for your paper, in one line</h2>
        <p>
          In <Link to="/docs/guides/visualization">Matplotlib or Plotly</Link>, from the history
          of any task.
        </p>
        <div className="home-gallery">
          {GALLERY.map(({ image, caption }) => (
            <figure key={caption}>
              <img src={image} alt="" loading="lazy" />
              <figcaption>{caption}</figcaption>
            </figure>
          ))}
        </div>
      </div>
    </section>
  );
}

function Support() {
  return (
    <section className="home-support">
      <div className="container">
        <h2>Help Opytimizer reach more people</h2>
        <p>
          If it is useful to you, leave a star on GitHub. Found a bug, or an implementation
          that differs from its paper? Open an issue.
        </p>
        <div className="home-hero__buttons">
          <Link className="button button--lg home-hero__primary" href={REPOSITORY}>
            <span aria-hidden="true">★</span> Star on GitHub
          </Link>
          <Link
            className="button button--lg home-hero__secondary"
            href={`${REPOSITORY}/issues`}>
            Open an issue
          </Link>
        </div>
      </div>
    </section>
  );
}

export default function Home() {
  return (
    <Layout
      title="Metaheuristic optimization in Python"
      description="Python library of metaheuristics, benchmark problems and metrics, for single, multi and many-objective optimization on CPU and GPU.">
      <div className="home">
        <Hero />
        <main>
          <Numbers />
          <Tasks />
          <Fronts />
          <Features />
          <Gallery />
          <Support />
        </main>
      </div>
    </Layout>
  );
}
