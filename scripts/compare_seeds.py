#!/usr/bin/env python3
"""Compare the matched PPO variants (3 angles, 5 angles, continuous) over all seeds.

Every run in ``models/<variant>/seed_*`` follows the same calm water paths, the
same wind and wave cases, the spiral, and the model test square. The variants
differ only in the rudder command set and every seed counts as one sample, so
the spread between seeds shows how much of a difference is due to chance.

Two things to keep in mind when reading the output:

* An episode stops at the first missed waypoint. The error of an unfinished
  path covers only the part that was sailed, so completion is reported with it.
* ``--checkpoint`` selects the same saved version for every run. No run is
  selected on its results.

Example::

    uv run scripts/compare_seeds.py --checkpoint ep_60   # after episode 3000
    uv run scripts/compare_seeds.py --checkpoint final

    # Print the tables and draw the figures again from the stored simulations;
    # the learning curves are read from the training history of each run
    uv run scripts/compare_seeds.py --checkpoint ep_60 --from-results
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from asv_rl import settings  # noqa: E402
from asv_rl.evaluation.trajectories import EVALUATION_ARRIVAL_RADIUS, PAPER_CALM_PATHS  # noqa: E402

VARIANTS = {"ppo_3_action": "3 angles", "ppo_5_action": "5 angles", "ppo_continuous": "Continuous"}

#: (path, wind speed, wind direction, wave height, wave period, wave direction);
#: directions in degrees.
DISTURBANCE_CASES = {
    "I": ("figure_eight", 6, 90, 3, 10, 45),
    "II": ("figure_eight", 6, -90, 3, 10, -90),
    "III": ("cardioid", 3, 0, 2, 15, 0),
    "IV": ("cardioid", 5, 45, 2, 15, 0),
    "V": ("sine_wave", 6, 180, 3, 8, 180),
    "VI": ("sine_wave", 3, 90, 3, 8, 90),
    "VII": ("astroid", 4, 135, 2, 10, 135),
    "VIII": ("astroid", 4, 45, 3, 20, -45),
}
#: Wide enough for the model test square, whose turns start well before the corner.
SQUARE_ARRIVAL_RADIUS = 3.0

METRICS = {
    "rmse": "RMS cross-track error (L)",
    "rudder": "Mean absolute rudder angle (rad)",
    "travel": "Rudder travel (rad per L/U)",
    "changes": "Command changes over 1 deg (per L/U)",
    "waypoints": "Waypoints reached (fraction)",
    "completed": "Paths completed (fraction)",
}


def scenarios():
    """All (group, name, path, disturbance, arrival radius) to simulate."""
    rows = [("calm", p, p, None, EVALUATION_ARRIVAL_RADIUS) for p in PAPER_CALM_PATHS]
    rows += [("disturbed", f"case {k}", c[0], c[1:], EVALUATION_ARRIVAL_RADIUS)
             for k, c in DISTURBANCE_CASES.items()]
    rows.append(("spiral", "spiral", "spiral", None, EVALUATION_ARRIVAL_RADIUS))
    rows.append(("square", "square", "square", None, SQUARE_ARRIVAL_RADIUS))
    return rows


def evaluate_run(job):
    """Simulate every scenario with one saved policy."""
    variant, run_dir, policy_dir = job
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from asv_rl.agents.registry import load_config
    from asv_rl.evaluation import trajectories
    from asv_rl.evaluation.rollout import run_rollout

    rows = []
    started_at = time.time()
    for group, name, path_name, disturbance, radius in scenarios():
        config, _ = load_config(run_dir / "config.yaml")
        env_config = config.environment
        env_config.arrival_radius = radius
        if disturbance is not None:
            wind, wave = env_config.conditions.wind, env_config.conditions.wave
            wind.enabled = wave.enabled = True
            wind.speed, wind.direction_deg, wave.height, wave.period, wave.direction_deg = disturbance
        result, env = run_rollout(policy_dir, env_config, trajectories.get(path_name))
        rudder, command = np.asarray(env.delta_traj), np.asarray(env.action_traj)
        duration = result.steps * env_config.integration_dt
        rows.append({
            "variant": variant, "seed": run_dir.name, "group": group, "scenario": name,
            "rmse": result.cross_track_rmse,
            "rudder": float(np.radians(result.mean_absolute_rudder_deg)),
            "travel": float(np.abs(np.diff(rudder, prepend=0.0)).sum() / duration),
            "changes": float((np.abs(np.diff(command)) > np.radians(1)).sum() / duration),
            "waypoints": result.waypoints_reached / (result.waypoints_total - 1),
            "completed": float(result.completed),
            "waypoints_reached": result.waypoints_reached,
            "waypoints_total": result.waypoints_total - 1, "steps": result.steps,
        })
    print(f"evaluated {variant} {run_dir.name} in {time.time() - started_at:.0f} s", file=sys.stderr, flush=True)
    return rows


def permutation_p(a, b):
    """Exact two-sided permutation test on the difference of means."""
    pooled, observed = np.concatenate([a, b]), abs(np.mean(a) - np.mean(b))
    total, hits, count = pooled.sum(), 0, 0
    for index in itertools.combinations(range(len(pooled)), len(a)):
        part = pooled[list(index)].sum()
        hits += abs(part / len(a) - (total - part) / len(b)) >= observed - 1e-12
        count += 1
    return hits / count


def seed_number(name):
    """Sort key that puts seed_10 after seed_9."""
    return int(name.rsplit("_", 1)[-1])


def seed_values(rows, variant, metric, groups, seeds=None):
    """Mean of ``metric`` over the scenarios in ``groups``, one value per seed."""
    found = sorted({r["seed"] for r in rows if r["variant"] == variant}, key=seed_number)
    return np.array([
        np.mean([r[metric] for r in rows
                 if r["variant"] == variant and r["seed"] == s and r["group"] in groups])
        for s in found if seeds is None or s in seeds
    ])


def report(rows, variants):
    """Print every table."""
    views = [("Calm water, 9 paths", ("calm",)), ("Wind and waves, 8 cases", ("disturbed",)),
             ("Calm water and disturbances, 17 cases", ("calm", "disturbed")),
             ("Spiral", ("spiral",)), ("Square at 3 L arrival radius", ("square",))]
    for title, groups in views:
        print(f"\n{title}: mean over seeds +/- standard deviation between seeds")
        for metric, label in METRICS.items():
            values = {v: seed_values(rows, v, metric, groups) for v in variants}
            cells = "  ".join(f"{VARIANTS[v]} {x.mean():6.3f} +/- {x.std(ddof=1):5.3f}" for v, x in values.items())
            tests = "  ".join(f"p({VARIANTS[a]} vs {VARIANTS[b]})={permutation_p(values[a], values[b]):.3f}"
                              for a, b in itertools.combinations(variants, 2))
            print(f"  {label:<38} {cells}  | {tests}")
    print("\nEach seed over the 17 calm water and disturbance cases")
    for v in variants:
        for s in sorted({r["seed"] for r in rows if r["variant"] == v}, key=seed_number):
            cells = "  ".join(f"{m}={seed_values(rows, v, m, ('calm', 'disturbed'), {s})[0]:.3f}" for m in METRICS)
            print(f"  {VARIANTS[v]:<11} {s}  {cells}")
    print("\nEach scenario: seeds that completed it, and mean over seeds of RMSE (L) and rudder angle (rad)")
    for _, name, *_ in scenarios():
        cells = []
        for v in variants:
            sel = [r for r in rows if r["variant"] == v and r["scenario"] == name]
            cells.append(f"{VARIANTS[v]} {sum(r['completed'] for r in sel):.0f}/{len(sel)} "
                         f"{np.mean([r['rmse'] for r in sel]):6.3f} {np.mean([r['rudder'] for r in sel]):5.3f}")
        print(f"  {name:<12} " + "   ".join(cells))


def simulate(args):
    """Evaluate every run in parallel; ``None`` when a saved policy is missing."""
    jobs = []
    for variant in VARIANTS:
        for run_dir in sorted((args.models_root / variant).glob("seed_*"), key=lambda d: seed_number(d.name)):
            policy = run_dir / ("policy" if args.checkpoint == "final" else f"checkpoints/{args.checkpoint}")
            if not policy.exists():
                print(f"No saved policy at {policy}", file=sys.stderr)
                return None
            jobs.append((variant, run_dir, policy))
    if not jobs:
        print(f"No seed runs under {args.models_root}; train them with scripts/train_seeds.sh", file=sys.stderr)
        return None
    # One thread per worker: the simulator gains nothing from more, and the
    # workers would otherwise compete for the same cores.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        return [row for result in pool.map(evaluate_run, jobs) for row in result]


def seed_figure(rows, variants, metric):
    """One dot per seed over the calm water and disturbance cases, with the mean as a line.

    An open dot marks a run that completed fewer than half of the cases, whose
    values describe a controller that did not learn the task.
    """
    import plotly.graph_objects as go

    from asv_rl.evaluation.plotting import SURFACE, TEXT_PRIMARY, base_layout

    groups, colour = ("calm", "disturbed"), "#2a78d6"
    fig = go.Figure()
    for x, v in enumerate(variants):
        values = seed_values(rows, v, metric, groups)
        done = seed_values(rows, v, "completed", groups)
        offsets = x + np.linspace(-0.16, 0.16, len(values))
        fig.add_trace(go.Scatter(
            x=[x - 0.3, x + 0.3], y=[values.mean()] * 2, mode="lines", name="Mean",
            line=dict(color=TEXT_PRIMARY, width=2), showlegend=x == 0, hoverinfo="skip",
        ))
        for solid, name in ((True, "Seed"), (False, "Under half completed")):
            chosen = [i for i in range(len(values)) if (done[i] >= 0.5) == solid]
            fig.add_trace(go.Scatter(
                x=offsets[chosen] if chosen else [None], y=values[chosen] if chosen else [None],
                mode="markers", name=name, showlegend=x == 0, legendgroup=name,
                marker=dict(size=13, color=colour if solid else SURFACE,
                            line=dict(color=SURFACE if solid else colour, width=2 if solid else 3)),
                customdata=[[i + 1, 100 * done[i]] for i in chosen],
                hovertemplate=f"{VARIANTS[v]}, seed %{{customdata[0]}}<br>%{{y:.3f}}"
                              "<br>%{customdata[1]:.0f}% of cases completed<extra></extra>",
            ))
    fig.update_layout(**base_layout("", METRICS[metric]))
    fig.update_xaxes(tickvals=list(range(len(variants))), ticktext=[VARIANTS[v] for v in variants],
                     range=[-0.5, len(variants) - 0.5], showgrid=False, zeroline=False)
    # The figure is printed at half the page width, so its small text is enlarged.
    fig.update_yaxes(rangemode="tozero", tickfont_size=20, title_font_size=22)
    fig.update_xaxes(tickfont_size=22)
    fig.update_layout(legend=dict(font_size=17, x=-0.12), margin=dict(l=85, r=15, t=45, b=45))
    return fig


def stacked_figure(variants, x_title, y_title):
    """One panel per variant with shared axes and the text size of a full-width figure."""
    from plotly.subplots import make_subplots

    from asv_rl.evaluation.plotting import GRID, base_layout

    fig = make_subplots(rows=1, cols=len(variants), shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=[VARIANTS[v] for v in variants])
    fig.update_layout(**base_layout("", ""))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, ticks="outside", tickcolor=GRID, ticklen=4,
                     tickfont_size=15, title=dict(text=x_title, font_size=17))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, ticks="", tickfont_size=15)
    fig.update_yaxes(title=dict(text=y_title, font_size=17), col=1)
    fig.update_annotations(font_size=18)
    fig.update_layout(legend=dict(y=-0.24, yanchor="top", x=0.5, xanchor="center", font_size=15),
                      margin=dict(l=80, r=15, t=35, b=95))
    return fig


def learning_figure(rows, variants, models_root, checkpoint):
    """Mean return of every training batch, one line per seed.

    A dashed line marks a run that completed fewer than half of the cases with
    the evaluated version.
    """
    import plotly.graph_objects as go

    from asv_rl.evaluation.plotting import TEXT_SECONDARY

    fig = stacked_figure(variants, "Training episode", "Mean return per batch")
    for col, v in enumerate(variants, start=1):
        seeds = sorted({r["seed"] for r in rows if r["variant"] == v}, key=seed_number)
        done = seed_values(rows, v, "completed", ("calm", "disturbed"))
        for seed, share in zip(seeds, done):
            run = models_root / v / seed
            returns = json.loads((run / "training_history.json").read_text())["returns"]
            episodes = json.loads((run / "metrics.json").read_text())["episodes"]
            fig.add_trace(go.Scatter(
                x=np.arange(1, len(returns) + 1) * episodes / len(returns), y=returns, mode="lines",
                line=dict(color="#2a78d6" if share >= 0.5 else "#eb6834", width=1.6,
                          dash="solid" if share >= 0.5 else "4px,3px"),
                showlegend=False, name=seed,
                hovertemplate=f"{VARIANTS[v]}, {seed}<br>episode %{{x}}<br>%{{y:.0f}}<extra></extra>",
            ), row=1, col=col)
        if checkpoint != "final":
            fig.add_vline(x=int(checkpoint.rsplit("_", 1)[-1]) * episodes / len(returns), row=1, col=col,
                          line=dict(color=TEXT_SECONDARY, width=1.5, dash="dot"))
    for name, colour, dash in (("Completed at least half of the cases", "#2a78d6", "solid"),
                               ("Completed fewer than half", "#eb6834", "4px,3px"),
                               ("Evaluated version", TEXT_SECONDARY, "dot")):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=name,
                                 line=dict(color=colour, width=2, dash=dash)), row=1, col=1)
    fig.update_yaxes(tickformat=".0f")
    return fig


def typical_seeds(rows, variants):
    """The seed with the median mean rudder angle of each variant (the lower one of two)."""
    chosen = {}
    for v in variants:
        seeds = sorted({r["seed"] for r in rows if r["variant"] == v}, key=seed_number)
        values = seed_values(rows, v, "rudder", ("calm", "disturbed"))
        chosen[v] = seeds[int(np.argsort(values)[(len(values) - 1) // 2])]
    return chosen


def rudder_series(chosen, args, path_name="cardioid"):
    """Rudder angle over time on one calm water path, for one seed per variant."""
    from asv_rl.agents.registry import load_config
    from asv_rl.evaluation import trajectories
    from asv_rl.evaluation.rollout import run_rollout

    series = {}
    for v, seed in chosen.items():
        run = args.models_root / v / seed
        config, _ = load_config(run / "config.yaml")
        config.environment.arrival_radius = EVALUATION_ARRIVAL_RADIUS
        policy = run / ("policy" if args.checkpoint == "final" else f"checkpoints/{args.checkpoint}")
        result, env = run_rollout(policy, config.environment, trajectories.get(path_name))
        series[v] = {"seed": seed, "path": path_name, "dt": config.environment.integration_dt,
                     "rmse": result.cross_track_rmse, "completed": bool(result.completed),
                     "rudder_deg": np.degrees(np.asarray(env.delta_traj, dtype=float)).round(4).tolist()}
    return series


def rudder_figure(series, variants):
    """Rudder angle over time, one panel per variant."""
    import plotly.graph_objects as go

    fig = stacked_figure(variants, "Time (L/U)", "Rudder angle (deg)")
    for col, v in enumerate(variants, start=1):
        values = series[v]["rudder_deg"]
        fig.add_trace(go.Scatter(
            x=np.arange(1, len(values) + 1) * series[v]["dt"], y=values, mode="lines", showlegend=False,
            line=dict(color="#2a78d6", width=1.5), name=VARIANTS[v],
            hovertemplate="%{x:.1f} L/U<br>%{y:.1f} deg<extra></extra>",
        ), row=1, col=col)
    fig.update_yaxes(range=[-37, 37], tickvals=[-35, -20, 0, 20, 35], tickformat=".0f")
    fig.update_layout(margin_b=60)
    return fig


def column(metric, runs):
    """``metric`` of every run in ``runs`` as an array."""
    return np.array([run[metric] for run in runs.values()])


def summary(rows, variants):
    """Print medians, relative differences, ranges and failed runs over the 17 cases."""
    per_run = {}
    for v in variants:
        names = sorted({r["seed"] for r in rows if r["variant"] == v}, key=seed_number)
        main = [r for r in rows if r["variant"] == v and r["group"] in ("calm", "disturbed")]
        cases = {n: [r for r in main if r["seed"] == n] for n in names}
        per_run[v] = {n: {m: float(np.mean([r[m] for r in c])) for m in ("rmse", "rudder", "travel", "completed")}
                      for n, c in cases.items()}
    print("\nSummary over the 17 calm water and disturbance cases; a failed run completed fewer than half of them")
    for v in variants:
        runs = per_run[v]
        good = {n: r for n, r in runs.items() if r["completed"] >= 0.5}
        failed = [n for n in runs if n not in good]
        print(f"  {VARIANTS[v]:<11} failed {len(failed)} of {len(runs)}: {failed}")
        rmse, rudder, travel = (column(m, runs) for m in ("rmse", "rudder", "travel"))
        print(f"    all runs: median RMSE {np.median(rmse):.3f} L, rudder angle {rudder.min():.4f} to "
              f"{rudder.max():.4f} rad, rudder travel {travel.min():.3f} to {travel.max():.3f}")
        rmse, rudder, travel = (column(m, good) for m in ("rmse", "rudder", "travel"))
        print(f"    without failed runs: RMSE {rmse.mean():.3f} (median {np.median(rmse):.3f}) L, "
              f"rudder angle {rudder.mean():.4f} rad, rudder travel {travel.mean():.3f}")
        if "ppo_continuous" in variants and v != "ppo_continuous":
            reference = per_run["ppo_continuous"]
            for m, label in (("rudder", "rudder angle"), ("travel", "rudder travel")):
                every = 100 * (1 - column(m, reference).mean() / column(m, runs).mean())
                trained = 100 * (1 - column(m, reference).mean() / column(m, good).mean())
                p = permutation_p(column(m, runs), column(m, reference))
                print(f"    continuous {label} lower by {every:.1f}% (all runs, p={p:.6f}), "
                      f"{trained:.1f}% (without failed runs)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="ep_60", help="Checkpoint name, or 'final'. Default: ep_60")
    parser.add_argument("--models-root", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "analysis" / "compare_seeds")
    parser.add_argument("--jobs", type=int, default=4, help="Runs evaluated at a time")
    parser.add_argument("--from-results", action="store_true", help="Reuse the stored results; no simulation")
    args = parser.parse_args(argv)
    settings.configure_logging("compare_seeds")

    path = args.output_dir / f"results_{args.checkpoint}.json"
    if args.from_results:
        rows = json.loads(path.read_text())
        print(f"Read from the stored results in {path}")
    else:
        rows = simulate(args)
        if rows is None:
            return 2
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=2))

    variants = [v for v in VARIANTS if any(r["variant"] == v for r in rows)]
    runs = {(r["variant"], r["seed"]) for r in rows}
    print(f"Saved version: {args.checkpoint}; {len(runs)} runs, {len(scenarios())} scenarios each")
    report(rows, variants)
    summary(rows, variants)
    print(f"\nEvery simulated case: {path}")

    chosen = typical_seeds(rows, variants)
    series_path = args.output_dir / f"rudder_series_{args.checkpoint}.json"
    series = json.loads(series_path.read_text()) if args.from_results and series_path.exists() else {}
    if {v: item["seed"] for v, item in series.items()} != chosen:
        series = rudder_series(chosen, args)
        series_path.write_text(json.dumps(series))
    print("\nRudder angle over time on the calm water cardioid, seed with the median mean rudder angle")
    for v, item in series.items():
        angles = np.radians(item["rudder_deg"])
        print(f"  {VARIANTS[v]:<11} {item['seed']}  completed={item['completed']}  RMSE={item['rmse']:.3f} L  "
              f"mean absolute rudder angle={np.abs(angles).mean():.3f} rad")

    from asv_rl.evaluation.plotting import save_figure

    figures = {f"seeds_{m}": (seed_figure(rows, variants, m), (600, 450)) for m in ("rudder", "travel")}
    figures["learning_curves"] = (learning_figure(rows, variants, args.models_root, args.checkpoint), (1000, 380))
    figures["rudder_over_time"] = (rudder_figure(series, variants), (1000, 330))
    for name, (figure, size) in figures.items():
        figure.update_layout(paper_bgcolor="white", plot_bgcolor="white")
        stem = args.output_dir / f"{name}_{args.checkpoint}"
        try:
            save_figure(figure, stem, size=size)
        except RuntimeError as exc:  # static export needs a working Chrome
            print(f"note: {stem.name} written as HTML only ({str(exc).splitlines()[0][:120]})")
            save_figure(figure, stem, formats=("html",))
        print(f"Figure: {stem}.*")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
