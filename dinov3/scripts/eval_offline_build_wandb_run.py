"""Turn the offline 3-classifier sweep JSONs into one W&B run plus its panel layout.

Reads the per-checkpoint JSONs written by eval_offline_3classifiers.sh, logs every
metric against `epoch`, then builds a saved workspace view:

  * one panel for the (static) dataset count
  * one panel per classifier for mean accuracy vs epoch
  * one panel per dataset, each carrying all three classifiers as coloured lines

Building the layout after logging is deliberate: the sweep finishes checkpoints in
whatever order they were run, and this way epochs land on the x-axis in order.

Usage:
    python dinov3/scripts/eval_offline_build_wandb_run.py \
        --json_dir /cs/azencot_fsas/yanivgra/dinov3/eval_offline_3clf/json
    python dinov3/scripts/eval_offline_build_wandb_run.py --dry_run   # no W&B calls
"""

import argparse
import json
import os
import re
from pathlib import Path

import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.workspaces as ws

import wandb

# wandb_workspaces 0.4.5 calls wandb.util.generate_id when naming a saved view,
# but wandb >= 0.28 moved it to wandb.sdk.lib.runid. Without this shim,
# Workspace.save() dies with AttributeError *after* the run has already been
# logged. Restore the alias rather than pinning wandb back for the whole project.
if not hasattr(wandb.util, "generate_id"):
    from wandb.sdk.lib.runid import generate_id as _generate_id

    wandb.util.generate_id = _generate_id

# Categorical slots 1-3 of the reference palette, in fixed order. The same
# classifier keeps the same hue in all ~130 panels: colour follows the entity,
# never its rank within a panel.
CLASSIFIERS: list[tuple[str, str, str]] = [
    ("ours", "ours (linear + AdamW)", "#2a78d6"),
    ("logreg", "logreg (StandardScaler + LR)", "#eb6834"),
    ("rf", "rf (RandomForest 200)", "#1baf7a"),
]
KEYS = [c[0] for c in CLASSIFIERS]


def load_sweep(json_dir: Path, epoch_length: int) -> dict[int, dict[str, dict[str, float]]]:
    """-> {epoch: {dataset: {classifier: acc}}}"""
    by_epoch: dict[int, dict[str, dict[str, float]]] = {}
    for path in sorted(json_dir.glob("eval_offline_iter*.json")):
        m = re.search(r"iter(\d+)\.json$", path.name)
        if not m:
            continue
        iteration = int(m.group(1))
        # Checkpoints are named by the LAST iteration of the epoch, so iter 3124
        # with epoch_length 3125 is the end of epoch 1; iter 0 is the untrained init.
        epoch = (iteration + 1) // epoch_length
        payload = json.loads(path.read_text())
        per_dataset = {}
        for name, res in payload.get("results", {}).items():
            accs = {k: res[f"acc1_{k}"] for k in KEYS if isinstance(res.get(f"acc1_{k}"), (int, float))}
            if accs:
                per_dataset[name] = accs
        by_epoch[epoch] = per_dataset
        print(f"  iter {iteration:>6} -> epoch {epoch}: {len(per_dataset)} datasets ({path.name})")
    return by_epoch


def common_datasets(by_epoch: dict[int, dict[str, dict[str, float]]]) -> list[str]:
    """Datasets where every classifier produced a number at every epoch.

    The three mean curves must average over an identical set, otherwise a head
    failing on one dataset shifts its curve for a reason that has nothing to do
    with accuracy -- and a set that changes between epochs puts a step in all
    three curves at once.
    """
    sets = [{d for d, a in per.items() if all(k in a for k in KEYS)} for per in by_epoch.values()]
    return sorted(set.intersection(*sets)) if sets else []


def build_rows(by_epoch, common, all_seen) -> list[dict[str, float]]:
    rows = []
    for epoch in sorted(by_epoch):
        per = by_epoch[epoch]
        row: dict[str, float] = {"epoch": epoch, "num_datasets": len(common)}
        for key in KEYS:
            vals = [per[d][key] for d in common if key in per.get(d, {})]
            if vals:
                row[f"mean_acc/{key}"] = sum(vals) / len(vals)
        for d in all_seen:
            for key, acc in per.get(d, {}).items():
                row[f"ds/{d}/{key}"] = acc
        rows.append(row)
    return rows


def _three_line_panel(title: str, metric_of, run_id: str) -> wr.LinePlot:
    """One panel carrying all three classifiers, styled per series.

    line_colors/line_titles are keyed "{runId}:{metricName}", so the panels can
    only be built once the run exists.
    """
    return wr.LinePlot(
        title=title,
        x="epoch",
        y=[metric_of(k) for k in KEYS],
        line_titles={f"{run_id}:{metric_of(k)}": label for k, label, _ in CLASSIFIERS},
        line_colors={f"{run_id}:{metric_of(k)}": color for k, _, color in CLASSIFIERS},
    )


def build_panels(all_seen: list[str], run_id: str):
    overview = [wr.LinePlot(title="datasets evaluated", x="epoch", y=["num_datasets"])]
    overview += [
        wr.LinePlot(
            title=f"mean accuracy — {label}",
            x="epoch",
            y=[f"mean_acc/{key}"],
            line_colors={f"{run_id}:mean_acc/{key}": color},
        )
        for key, label, color in CLASSIFIERS
    ]
    overview.append(_three_line_panel("mean accuracy — all classifiers", lambda k: f"mean_acc/{k}", run_id))
    per_dataset = [_three_line_panel(name, lambda k, n=name: f"ds/{n}/{k}", run_id) for name in all_seen]
    return overview, per_dataset


def main(args):
    json_dir = Path(args.json_dir)
    print(f"reading {json_dir}")
    by_epoch = load_sweep(json_dir, args.epoch_length)
    if not by_epoch:
        raise SystemExit(f"no eval_offline_iter*.json found in {json_dir}")

    common = common_datasets(by_epoch)
    all_seen = sorted({d for per in by_epoch.values() for d in per})
    dropped = [d for d in all_seen if d not in common]
    print(f"\n{len(common)} datasets complete across all epochs and classifiers")
    if dropped:
        print(f"{len(dropped)} dropped from the means (incomplete): {', '.join(dropped)}")

    rows = build_rows(by_epoch, common, all_seen)
    for row in rows:
        means = " ".join(f"{k}={row[f'mean_acc/{k}']:.2f}" if f"mean_acc/{k}" in row else f"{k}=--" for k in KEYS)
        print(f"  epoch {row['epoch']}: {means}")

    if args.dry_run:
        overview, per_dataset = build_panels(all_seen, "dryrun")
        series = max(len(r) - 1 for r in rows)  # -1 for the epoch key itself
        print(f"\n[dry-run] {len(rows)} epochs, up to {series} series per epoch")
        print(f"[dry-run] {len(overview)} overview panels + {len(per_dataset)} per-dataset panels")
        return

    run = wandb.init(
        entity=args.entity,
        project=args.project,
        name=args.run_name,
        job_type="offline_eval",
        config={
            "run_dir": args.run_dir,
            "epoch_length": args.epoch_length,
            "classifiers": KEYS,
            "num_datasets": len(common),
            "datasets_dropped": dropped,
            "logreg": "make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))",
            "rf": "RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0)",
            "ours": "nn.Linear + AdamW lr=1e-3 wd=0.0, 300 epochs",
        },
    )
    # Everything is a function of epoch, not of wandb's internal step counter.
    wandb.define_metric("epoch")
    wandb.define_metric("*", step_metric="epoch")
    for row in rows:
        wandb.log(row)
    run_id, run_url = run.id, run.url
    wandb.finish()

    print("\nbuilding workspace panels...")
    overview, per_dataset = build_panels(all_seen, run_id)
    workspace = ws.Workspace(
        entity=args.entity,
        project=args.project,
        name=args.workspace_name,
        sections=[
            ws.Section(name="Overview", panels=overview, is_open=True),
            ws.Section(name=f"Per dataset ({len(all_seen)})", panels=per_dataset, is_open=True),
        ],
        # Scope the runset to this run by name, so the per-dataset panels don't
        # try to draw every run in the project.
        runset_settings=ws.RunsetSettings(query=args.run_name, pinned_runs=[run_id]),
    )
    saved = workspace.save()

    print(f"\nrun:       {run_url}")
    print(f"workspace: {saved.url}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json_dir", default="/cs/azencot_fsas/yanivgra/dinov3/eval_offline_3clf/json")
    p.add_argument("--run_dir", default="/cs/azencot_fsas/yanivgra/dinov3/output/20260812_123107")
    p.add_argument("--entity", default=os.environ.get("WANDB_ENTITY", "yanivgra-ben-gurion-university"))
    p.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "dinov3"))
    p.add_argument("--run_name", default="offline_eval_3classifiers")
    p.add_argument("--workspace_name", default="offline eval - 3 classifiers")
    p.add_argument("--epoch_length", default=3125, type=int)
    p.add_argument("--dry_run", action="store_true", help="Parse and build panels without touching W&B.")
    main(p.parse_args())
