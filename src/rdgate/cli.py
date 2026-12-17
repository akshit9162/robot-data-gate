"""rdgate command line: check, sweep, release, diff."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rdgate.checks import Finding, run_all
from rdgate.harmonise import harmonise
from rdgate.registry import load_registry
from rdgate.release import ORDER, diff_manifests, gate, make_manifest
from rdgate.source import Snapshot, load_hub, load_local


def load(src: str, max_frames: int) -> Snapshot:
    return load_local(src, max_frames) if Path(src).exists() else load_hub(src, max_frames=max_frames)


def summarise(s: Snapshot, findings: list[Finding], robot: str | None) -> dict[str, Any]:
    by = {f.code: f for f in findings}
    lag = by.get("lag.action_to_state")
    units = sorted({f.evidence["inferred"] for f in findings if f.code.startswith("units.")})
    return {
        "dataset": s.repo_id,
        "robot_type": s.info.get("robot_type"),
        "registry": robot,
        "fps": s.fps,
        "state_dim": s.arrays["observation.state"].shape[1] if "observation.state" in s.arrays else None,
        "action_dim": s.arrays["action"].shape[1] if "action" in s.arrays else None,
        "units": "/".join(units) or "-",
        "lag_ms": round(lag.evidence["ms"]) if lag else None,
        "episodes": len(s.episodes()),
        "frames": len(s.timestamp),
        "counts": {k: sum(f.severity == k for f in findings) for k in ORDER},
        "findings": [asdict(f) for f in findings],
    }


def cross_dataset(rows: list[dict[str, Any]]) -> list[str]:
    """Disagreements between datasets of the same physical robot."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["registry"]:
            groups[r["registry"]].append(r)
    notes = []
    for robot, rs in sorted(groups.items()):
        if len(rs) < 2:
            continue
        for key in ("units", "fps", "action_dim", "robot_type"):
            vals = sorted({str(r[key]) for r in rs if r[key] not in (None, "-")})  # blank = not checked
            if len(vals) > 1:
                notes.append(f"{robot}: {len(rs)} datasets disagree on {key}: {', '.join(vals)}")
        lags = [r["lag_ms"] for r in rs if r["lag_ms"] is not None]
        if len(lags) > 1 and max(lags) - min(lags) >= 50:
            notes.append(f"{robot}: action-to-state lag ranges {min(lags)}-{max(lags)} ms across datasets")
    return notes


def render_markdown(rows: list[dict[str, Any]], notes: list[str]) -> str:
    out = [
        "| dataset | robot_type | registry | fps | state/action | units | lag ms | high | med | sample |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if "error" in r:
            out.append(f"| {r['dataset']} | load failed: {r['error'][:60]} |||||||||")
            continue
        c = r["counts"]
        out.append(
            f"| {r['dataset']} | {r['robot_type']} | {r['registry'] or '-'} | {r['fps']:g} | "
            f"{r['state_dim']}/{r['action_dim']} | {r['units']} | {r['lag_ms'] if r['lag_ms'] is not None else '-'}"
            f" | {c['high']} | {c['medium']} | {r['episodes']} eps |"
        )
    out += ["", "## Across datasets of the same robot", ""] + [f"- {n}" for n in notes or ["none"]]
    out += ["", "## Findings", ""]
    for r in rows:
        for f in r.get("findings", []):
            if f["severity"] in ("high", "medium"):
                out.append(f"- **{r['dataset']}** [{f['severity']}] `{f['code']}` {f['message']}")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rdgate")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="check datasets (Hub ids or local folders)")
    c.add_argument("sources", nargs="+")
    c.add_argument("--max-frames", type=int, default=100_000)
    c.add_argument("--json", action="store_true")
    w = sub.add_parser("sweep", help="check every dataset listed in a file and compare datasets of the same robot")
    w.add_argument("listfile")
    w.add_argument("--out", default="results")
    w.add_argument("--max-frames", type=int, default=30_000)
    r = sub.add_parser("release", help="write a snapshot manifest and exit 1 if the gate fails")
    r.add_argument("source")
    r.add_argument("--version", required=True)
    r.add_argument("--fail-on", default="high", choices=ORDER)
    r.add_argument("--harmonise", action="store_true", help="also record the conversion to the registry schema")
    r.add_argument("--out", default="manifest.json")
    r.add_argument("--max-frames", type=int, default=100_000)
    d = sub.add_parser("diff", help="compare two manifests")
    d.add_argument("a")
    d.add_argument("b")
    a = p.parse_args(argv)
    reg = load_registry()

    if a.cmd == "check":
        worst = 0
        for src in a.sources:
            s = load(src, a.max_frames)
            fs = run_all(s, reg)
            if a.json:
                print(json.dumps({"dataset": src, "findings": [asdict(f) for f in fs]}))
            else:
                print(f"{src}: {len(s.timestamp)} frames, {len(s.episodes())} episodes sampled")
                for f in fs:
                    print(f"  [{f.severity}] {f.code} {f.feature or ''}: {f.message}")
            worst = max(worst, int(any(f.severity == "high" for f in fs)))
        return worst

    if a.cmd == "sweep":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for src in [ln.strip() for ln in Path(a.listfile).read_text().splitlines() if ln.strip() and ln[0] != "#"]:
            try:
                s = load(src, a.max_frames)
            except Exception as e:  # one broken dataset must not stop the sweep
                rows.append({"dataset": src, "error": f"{type(e).__name__}: {e}"})
                print(f"{src}: load failed: {e}", file=sys.stderr)
                continue
            emb = reg.resolve(s.info.get("robot_type"))
            rows.append(summarise(s, run_all(s, reg), emb.id if emb else None))
            print(f"{src}: done", file=sys.stderr)
        good = [r for r in rows if "error" not in r]
        notes = cross_dataset(good)
        (out / "sweep.json").write_text(json.dumps({"rows": rows, "cross_dataset": notes}, indent=1))
        (out / "sweep.md").write_text(render_markdown(rows, notes))
        print(out / "sweep.md")
        return 0

    if a.cmd == "release":
        s = load(a.source, a.max_frames)
        fs = run_all(s, reg)
        steps = None
        emb = reg.resolve(s.info.get("robot_type"))
        if a.harmonise and emb:
            _, steps = harmonise(s, emb)
        m = make_manifest(s, fs, a.version, steps)
        m["gate"] = {"fail_on": a.fail_on, "passed": gate(m, a.fail_on)}
        Path(a.out).write_text(json.dumps(m, indent=1))
        print(f"{a.out}: {'PASS' if m['gate']['passed'] else 'FAIL'} {m['counts']}")
        return 0 if m["gate"]["passed"] else 1

    print(json.dumps(diff_manifests(json.loads(Path(a.a).read_text()), json.loads(Path(a.b).read_text())), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
