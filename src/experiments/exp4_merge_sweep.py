"""Merge instrumented baseline batches, preserving failures and final-core qualifications."""
import json
import os
import sys
from collections import Counter
from datetime import datetime

from src.experiments.exp4_select_matched import DATA_DIR, aggregate, load_sweep
from src.scenarios.scenario_flexible import STRUCTURES

OUT_TEMPLATE = "results_n{n}_sweep_merged.json"


def build(n):
    """``(merged_dict, out_basename)`` for the batch files in DATA_DIR."""
    out_name = OUT_TEMPLATE.format(n=n)
    pool, failed, used, skipped = load_sweep(n, exclude={out_name})
    if not pool:
        sys.exit(f"no instrumented exp4_v3 batch files for n={n} in {DATA_DIR}")

    # load_sweep reduces each failure to its source filename; re-read those
    # sources for the full records, so the merge keeps the tracebacks.
    want = {(k, s) for k, seeds in failed.items() for s in seeds}
    fail_recs, wall = {}, 0.0
    for fname, _ts, _kept in used:
        with open(os.path.join(DATA_DIR, fname)) as f:
            d = json.load(f)
        wall += d.get("total_wall_s") or 0.0
        for rec in d.get("failures") or []:
            key = (rec["structure"], rec["seed"])
            if key in want:
                fail_recs[key] = rec
    failures = [fail_recs[k] for k in sorted(want) if k in fail_recs]

    per_structure, aggregates = {}, {}
    for name in STRUCTURES:
        recs = [pool[name][s] for s in sorted(pool.get(name, {}))]
        if not recs:
            continue
        per_structure[name] = recs
        agg = aggregate(recs, STRUCTURES[name][0])
        agg["n_seeds_completed"] = len(recs)
        agg["seeds_completed"] = [r["seed"] for r in recs]
        aggregates[name] = agg

    seeds = sorted({r["seed"] for recs in per_structure.values() for r in recs}
                   | {s for _k, s in want})
    merged = {
        "experiment": "exp4_baselines_v3",
        "n_forwarders": n,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "structures": list(per_structure),
        "timestamp": datetime.now().isoformat(),
        "total_wall_s": wall,
        "n_failed_cells": len(failures),
        "failures": failures,
        "aggregates": aggregates,
        "per_structure": per_structure,
        "merge_provenance": {
            "note": ("Merged by src.experiments.exp4_merge_sweep; dedup comes "
                     "from exp4_select_matched.load_sweep. NOTE the "
                     "'aggregates' here span every screened seed. Section "
                     "7.1's unconditional numbers are the seeds 42-51 subset "
                     "(exp4_select_matched.REF_SEEDS), and Table 1 is the "
                     "matched subset -- neither is this block."),
            "merged_at": datetime.now().isoformat(),
            "source_files": [{"file": f, "timestamp": t, "records": k}
                             for f, t, k in used],
            "skipped_files": [{"file": f, "timestamp": t,
                               "reason": "no fc_final_reason (superseded run)"}
                              for f, t, _ in skipped],
            "screened": {
                name: {"completed": len(per_structure[name]),
                       "failed": sum(1 for f in failures
                                     if f["structure"] == name),
                       "seed_span": [per_structure[name][0]["seed"],
                                     per_structure[name][-1]["seed"]]}
                for name in per_structure},
        },
    }
    return merged, out_name


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    merged, out_name = build(n)
    prov = merged["merge_provenance"]

    print(f"Merged {len(prov['source_files'])} batch file(s) at n={n}:")
    for s in prov["source_files"]:
        print(f"  {s['file']}  ({s['timestamp'][:19]}, {s['records']} records)")
    for s in prov["skipped_files"]:
        print(f"  SKIPPED {s['file']} ({s['timestamp'][:19]}) -- {s['reason']}")

    print(f"\n{'='*70}\nMERGED SWEEP\n{'='*70}")
    for name, c in prov["screened"].items():
        recs = merged["per_structure"][name]
        q = sum(1 for r in recs if r.get("fc_final_reason") == "ok")
        att = c["completed"] + c["failed"]
        print(f"{STRUCTURES[name][0]:<26} completed={c['completed']:>4} "
              f"failed={c['failed']}  screened={att:<4} "
              f"qualify={q} ({q / att * 100:.1f}%)  "
              f"seeds {c['seed_span'][0]}-{c['seed_span'][1]}")
    if merged["failures"]:
        print(f"\n{merged['n_failed_cells']} unresolved cell(s) carried over "
              f"(counted as screened, outcome unknown):")
        for f in merged["failures"]:
            last = f["error"].strip().splitlines()[-1][:64]
            print(f"  {f['structure']}/{f['seed']}: {last}")

    path = os.path.join(DATA_DIR, out_name)
    with open(path, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"\nSaved {path} ({os.path.getsize(path) / 1e6:.2f} MB)")
    print("The sources above are now redundant for downstream use; move them "
          "to an archive/ subdirectory (not globbed) rather than deleting.")


if __name__ == "__main__":
    main()
