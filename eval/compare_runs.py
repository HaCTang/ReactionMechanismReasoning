#!/usr/bin/env python3
"""
Side-by-side summary of several pathway inference runs.

Unlike eval_infer_pathway.py, a response that yields no pathway (cut off, no
`## Result`, unparsable JSON) counts as a wrong sample here instead of leaving
the pass@k denominator. Runs that differ in how often they fail to answer, such
as thinking runs that hit the token limit, stay comparable. API errors are
infrastructure failures and are left out of both counts.

Usage (from the repo root):
    python eval/compare_runs.py RESULT.json [RESULT.json ...] [--label NAME ...] [--markdown OUT.md]

Files given the same --label are pooled into one run (e.g. its Set A, B and C files).
"""

import argparse
import json
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_infer_pathway import (  # noqa: E402
    compare_pathways,
    extract_pathway_from_response,
    load_checkpoints,
    load_mechanism_labels,
    pass_at_k,
)

DEFAULT_MECH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fukuyama_bench", "mechanisms")


def score_run(paths, mechanisms_dir):
    items = []
    for path in paths:
        items += json.load(open(path, encoding="utf-8")).get("results", [])
    per_set = defaultdict(lambda: defaultdict(float))
    cases = defaultdict(list)  # set -> [(n, c_exact, c_any)]
    tokens = defaultdict(list)
    for item in items:
        cid = item["case_id"]
        group = cid[0]
        gt = item.get("ground_truth_pathway", [])
        ckpts = load_checkpoints(mechanisms_dir, cid)
        labels = load_mechanism_labels(mechanisms_dir, cid)
        n = c_exact = c_any = 0
        for pred in item.get("predictions", []):
            s = per_set[group]
            if pred.get("error"):
                s["api_errors"] += 1
                continue
            n += 1
            s["samples"] += 1
            usage = pred.get("usage") or {}
            if usage.get("completion_tokens") is not None:
                tokens[group].append(usage["completion_tokens"])
            if pred.get("finish_reason") == "length":
                s["truncated"] += 1
            pathway = extract_pathway_from_response(pred.get("model_response") or "")
            n_ckpt = len(ckpts) if ckpts else len(gt)
            s["checkpoints"] += n_ckpt
            if not pathway:
                s["no_pathway"] += 1
                continue
            comp = compare_pathways(pathway, gt, True, ckpts, labels)
            matched = comp.get("checkpoints_correct", comp.get("steps_correct", 0))
            s["matched"] += matched
            c_exact += bool(comp["exact_match"])
            c_any += matched > 0
        cases[group].append((n, c_exact, c_any))

    out = {}
    groups = sorted(per_set) + (["all"] if len(per_set) > 1 else [])
    for g in groups:
        keys = sorted(per_set) if g == "all" else [g]
        s = defaultdict(float)
        cs, tk = [], []
        for k in keys:
            for kk, v in per_set[k].items():
                s[kk] += v
            cs += cases[k]
            tk += tokens[k]
        row = {
            "cases": len(cs),
            "samples": int(s["samples"]),
            "api_errors": int(s["api_errors"]),
            "truncated": s["truncated"] / s["samples"] if s["samples"] else 0.0,
            "no_pathway": s["no_pathway"] / s["samples"] if s["samples"] else 0.0,
            "ckpt_recall": s["matched"] / s["checkpoints"] if s["checkpoints"] else 0.0,
            "median_tokens": statistics.median(tk) if tk else None,
        }
        for k in (1, 8):
            usable = [(n, c, a) for n, c, a in cs if n >= k]
            if not usable:
                continue
            row[f"exact@{k}"] = sum(pass_at_k(n, c, k) for n, c, _ in usable) / len(usable)
            row[f"any@{k}"] = sum(pass_at_k(n, a, k) for n, _, a in usable) / len(usable)
        out[g] = row
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+")
    ap.add_argument("--label", nargs="*", default=None, help="One name per result file")
    ap.add_argument("--mechanisms_dir", default=DEFAULT_MECH)
    ap.add_argument("--markdown", default=None, help="Also write the table to this file")
    args = ap.parse_args()
    labels = args.label or [os.path.basename(p) for p in args.results]
    if len(labels) != len(args.results):
        ap.error("--label needs one name per result file")

    head = ["run", "set", "cases", "samples", "api err", "truncated", "no pathway", "median tokens",
            "exact@1", "exact@8", "any@1", "ckpt recall"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    pct = lambda x: "-" if x is None else f"{100 * x:.1f}"
    runs = {}
    for label, path in zip(labels, args.results):
        runs.setdefault(label, []).append(path)
    for label, paths in runs.items():
        for g, r in score_run(paths, args.mechanisms_dir).items():
            lines.append("| " + " | ".join([
                label, g, str(r["cases"]), str(r["samples"]), str(r["api_errors"]),
                pct(r["truncated"]), pct(r["no_pathway"]),
                "-" if r["median_tokens"] is None else str(int(r["median_tokens"])),
                pct(r.get("exact@1")), pct(r.get("exact@8")), pct(r.get("any@1")), pct(r["ckpt_recall"]),
            ]) + " |")
    table = "\n".join(lines)
    print("All values except counts and tokens are percentages. A sample without a parsable "
          "pathway counts as wrong; API errors are excluded.\n")
    print(table)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(table + "\n")


if __name__ == "__main__":
    main()
