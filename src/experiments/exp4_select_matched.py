"""Select the first ten final-core-nonempty seeds per structure and aggregate Table 1."""
from src.paths import OUTPUT

import glob
import json
import os
import sys
from datetime import datetime

from src.experiments.exp4_v3 import MECHS, _mean, _std
from src.scenarios.scenario_flexible import STRUCTURES

DATA_DIR = OUTPUT / "exp4_v3"
OUT_DIR = OUTPUT / "exp4_v3_matched"
AGG_KEYS = ("final_subsidy_pct", "final_l2", "max_stab_pct",
            "n_cons_violations", "cum_stab_pct", "n_stab_viol_steps")
REF_SEEDS = list(range(42, 52))   # the unconditioned set the paper's prose uses

# Table 1 display names, in the paper's row order.
STRUCT_LABEL = {"A_top_heavy": "Conc.", "B_fragmented": "Frag.",
                "C_homogeneous": "Homog."}
MECH_LABEL = {"dsfap": "DSFAP", "shapley_only": "Shapley",
              "fairest_core": "Fair.\\ core", "static_cos": "CoS",
              "online_mc": "Online MC"}


def qualifies(rec):
    """True when fairest core returned a genuine allocation at the final step.

    Reads the recorded ``fc_final_reason``. Records without that field are
    dropped upstream in ``load_sweep`` rather than having their status
    inferred: ``generated/exp4_v3/`` also holds superseded runs, and inferring would
    silently mix code versions into one table, which is exactly the failure
    this check exists to prevent. (The inference rule, for reference, is that
    a fallback shows ``final_l2 == 0`` *and* a positive final-step violation;
    ``final_l2 == 0`` alone is not enough, because phi is sometimes itself the
    closest core point -- Fragmented seed 43.)
    """
    return rec["fc_final_reason"] == "ok"


def load_sweep(n, exclude=()):
    """``(pool, failed, used, skipped)`` merged over every batch file for size n.

    ``pool`` is {structure: {seed: record}}; on a duplicate (structure, seed) the
    record from the later-timestamped file wins, so a re-run supersedes an
    earlier one.

    ``exclude`` is a set of basenames to skip. ``exp4_merge_sweep`` passes its
    own output so a re-merge reads only genuine batches, never the previous
    merge (which would otherwise list itself as one of its own sources).

    ``failed`` is {structure: {seed: batch filename}} for cells ``exp4_v3``
    recorded under its ``failures`` key (a worker raised, e.g. a CPLEX
    ``Basis singular`` in the fairest-core QP). Those cells are stripped from
    ``per_structure`` by the driver, so without reading ``failures`` they would
    vanish from *both* the numerator and the denominator of the qualification
    rate below. That drop is not random: numerical fragility tracks core
    degeneracy, so a crashed seed is disproportionately one where fairest core
    would *not* have qualified, and silently dropping it inflates the reported
    rate. Pre-``failures`` files simply have no such key, and every file that
    has one also has ``fc_final_reason``, so no version guard is needed.
    """
    pool, stamp, failed = {}, {}, {}
    files = sorted(glob.glob(os.path.join(DATA_DIR, "results*.json")))
    used, skipped = [], []
    for path in files:
        if os.path.basename(path) in exclude:
            continue
        with open(path) as f:
            d = json.load(f)
        if d.get("n_forwarders") != n:
            continue
        ts = d.get("timestamp", "")
        kept = 0
        for name, recs in d["per_structure"].items():
            for rec in recs:
                # Only records from the instrumented driver; see qualifies().
                if "fc_final_reason" not in rec:
                    continue
                kept += 1
                key = (name, rec["seed"])
                # Membership must be tested against `stamp`, which is keyed by
                # this tuple; `pool[name]` is keyed by bare seed, so testing
                # `key not in pool[name]` is always true and short-circuits the
                # timestamp check, making the winner the last file in glob order
                # rather than the latest run.
                if key not in stamp or ts >= stamp[key]:
                    pool.setdefault(name, {})
                    pool[name][rec["seed"]] = rec
                    stamp[key] = ts
        for fail in d.get("failures") or []:
            failed.setdefault(fail["structure"], {})
            failed[fail["structure"]][fail["seed"]] = os.path.basename(path)
        (used if kept else skipped).append((os.path.basename(path), ts, kept))
    # A seed that failed in one batch and was later re-run successfully is
    # resolved, not missing -- keep only the ones no batch ever completed.
    failed = {name: {s: f for s, f in seeds.items() if s not in pool.get(name, {})}
              for name, seeds in failed.items()}
    return pool, {k: v for k, v in failed.items() if v}, used, skipped


def aggregate(recs, label):
    """Same aggregate shape exp4_v3.main() writes, so downstream readers and
    the Table 1 verifier consume either file identically."""
    agg = {"label": label,
           "n_core_empty_mean": _mean([r["n_core_empty"] for r in recs]),
           "n_numeric_fallback_mean": _mean([r["n_numeric_fallback"] for r in recs]),
           "n_cos_delta_pos_mean": _mean([r["n_cos_delta_pos"] for r in recs]),
           "n_static_cos_fallback_mean": _mean([r["n_static_cos_fallback"] for r in recs])}
    for m in MECHS:
        for key in AGG_KEYS:
            vals = [r["mechanisms"][m][key] for r in recs]
            agg[f"{m}.{key}.mean"] = _mean(vals)
            agg[f"{m}.{key}.std"] = _std(vals)
    return agg


def _thousands(x):
    v = round(x)
    return f"{v or 0:,}".replace(",", "{,}")   # `v or 0` kills a signed zero


def _dec(x):
    """Two decimals, without a '-0.00' that is really zero."""
    s = f"{x:.2f}"
    return "0.00" if s == "-0.00" else s


def latex_rows(name, agg, n_sel, with_subsidy=False):
    """One structure's table block, at the printed precision.

    ``with_subsidy`` prepends the subsidy column. Main Table 1 dropped it on
    2026-07-29: its four baseline cells were 0.00 by construction, and its DSFAP
    cell duplicated main \\S7.1 at a *different* conditioning (matched here,
    unconditioned there). The subsidy level is now reported only in \\S7.1, so
    the default is off. The extended-results robustness table passes True, to
    show how the conditioning moves that one number.
    """
    out = []
    for k, m in enumerate(MECHS):
        struct = STRUCT_LABEL[name] if k == 0 else ""
        cells = []
        if with_subsidy:
            cells.append(f"${_dec(agg[f'{m}.final_subsidy_pct.mean'])} \\pm "
                         f"{_dec(agg[f'{m}.final_subsidy_pct.std'])}$")
        cells.append(f"${_thousands(agg[f'{m}.final_l2.mean'])} \\pm "
                     f"{_thousands(agg[f'{m}.final_l2.std'])}$")
        cells.append(f"${_dec(agg[f'{m}.max_stab_pct.mean'])} \\pm "
                     f"{_dec(agg[f'{m}.max_stab_pct.std'])}$")
        cells.append(f"${round(agg[f'{m}.n_cons_violations.mean'])} \\pm "
                     f"{round(agg[f'{m}.n_cons_violations.std'])}$")
        note = "" if m != "fairest_core" else f"   % {n_sel} matched instances"
        out.append(f"{struct:<6}& {MECH_LABEL[m]:<14}& " + " & ".join(cells)
                   + f" \\\\{note}")
    return out


def main():
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    bad = [a for a in flags if a != "--all-qualified"]
    if bad:
        sys.exit(f"unknown flag(s): {' '.join(bad)}")
    all_qualified = "--all-qualified" in flags
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    n = int(pos[0]) if pos else 30
    n_select = int(pos[1]) if len(pos) > 1 else 10

    pool, failed, used, skipped = load_sweep(n)
    if not pool:
        sys.exit(f"no instrumented exp4_v3 batch files for n={n} in {DATA_DIR}")
    print(f"Merged {len(used)} batch file(s) at n={n}:")
    for fname, ts, kept in used:
        print(f"  {fname}  ({ts[:19]}, {kept} records)")
    for fname, ts, _ in skipped:
        print(f"  SKIPPED {fname} ({ts[:19]}) -- no fc_final_reason "
              f"(superseded run)")

    selection, per, aggregates = {}, {}, {}
    short = []
    for name in STRUCTURES:
        by_seed = pool.get(name, {})
        seeds = sorted(by_seed)
        # Seeds attempted but never completed count as screened: they consumed a
        # draw from the same seed stream, and excluding them would condition the
        # rate on the solve having succeeded. See load_sweep() on why that drop
        # is biased rather than merely noisy.
        lost = sorted(failed.get(name, {}))
        attempted = sorted(set(seeds) | set(lost))
        qual = [s for s in seeds if qualifies(by_seed[s])]
        chosen = qual if all_qualified else qual[:n_select]
        if not all_qualified and len(chosen) < n_select:
            # Carry the unresolved count: "4 qualify" and "4 qualify, 11 cells
            # never completed" call for different actions (report vs. re-run).
            short.append((name, len(chosen), len(lost)))
        if not chosen:
            continue
        recs = [by_seed[s] for s in chosen]
        per[name] = recs
        aggregates[name] = aggregate(recs, STRUCTURES[name][0])
        selection[name] = {
            "screened": len(attempted),
            # [min, max] of the attempted seeds, not a dense interval: batches
            # can leave gaps, so read this as a span, not a coverage claim.
            "screened_seeds": [attempted[0], attempted[-1]],
            "completed": len(seeds),
            "failed": len(lost), "failed_seeds": lost,
            "qualified": len(qual),
            # Denominator is every seed attempted, so an unresolved cell can only
            # lower the rate, never silently disappear from it.
            "qualification_rate": len(qual) / len(attempted),
            "qualification_rate_completed_only": len(qual) / len(seeds),
            "selected_seeds": chosen, "n_selected": len(chosen)}

    mode = "ALL qualifying" if all_qualified else f"first {n_select} qualifying"
    print(f"\n{'='*74}\nSELECTION [{mode}] (fairest core returns a core point "
          f"at the final step)\n{'='*74}")
    for name, s in selection.items():
        print(f"{STRUCTURES[name][0]:<26} {s['qualified']:>4}/{s['screened']:<4} "
              f"qualify ({s['qualification_rate']*100:5.1f}%)  "
              f"seeds {s['screened_seeds'][0]}-{s['screened_seeds'][1]}"
              + (f"  [{s['failed']} unresolved]" if s["failed"] else ""))
        print(f"{'':<26} selected ({s['n_selected']}): {s['selected_seeds']}")

    # Reported outside the selection loop so a structure with no qualifying
    # instance (which `continue`s above) still surfaces its failed cells.
    if failed:
        n_lost = sum(len(v) for v in failed.values())
        print(f"\n{'!'*74}\n{n_lost} screened cell(s) never completed and are "
              f"counted in the denominator above, NOT dropped:")
        for name, seeds_map in failed.items():
            print(f"  {STRUCTURES[name][0]:<26} seeds {sorted(seeds_map)}")
        print("Their fairest-core outcome is unknown. Because solver failures\n"
              "concentrate on core-degenerate instances, they are more likely\n"
              "non-qualifying than average, so the printed rate is an UPPER\n"
              "bound on the true qualification rate. Re-run these seeds before\n"
              f"quoting a rate.\n{'!'*74}")

    # Self-check: every selected record must be a genuine final-step solve.
    # Deliberately NOT also asserting final_l2 > 0 -- a genuine zero happens
    # whenever phi is itself the closest core point (Fragmented seed 43), so
    # that condition would reject a valid instance.
    bad = [(name, r["seed"]) for name, recs in per.items() for r in recs
           if not qualifies(r)]
    dupes = [(name, len(recs), len({r['seed'] for r in recs}))
             for name, recs in per.items() if len({r['seed'] for r in recs}) != len(recs)]
    print(f"\nself-check: non-qualifying or zero-l2 selections = {bad or 'none'};"
          f" duplicate seeds = {dupes or 'none'}")
    if short:
        print(f"WARNING: fewer than {n_select} qualifying instances -- "
              "report the achieved count, do not pad it.")
        for name, got, n_lost in short:
            print(f"  {STRUCTURES[name][0]:<26} {got} qualifying"
                  + (f"; {n_lost} cell(s) never completed, outcome unknown -- "
                     "re-run before treating this as final" if n_lost else ""))

    print(f"\n{'='*74}\nTable 1 body ({mode} instances)\n{'='*74}")
    for name in STRUCTURES:
        if name in aggregates:
            print("\\midrule" if name != "A_top_heavy" else "")
            # Subsidy column only in the all-qualified (extended-results) table;
            # main Table 1 no longer carries one. See latex_rows().
            for line in latex_rows(name, aggregates[name],
                                   selection[name]["n_selected"],
                                   with_subsidy=all_qualified):
                print(line)

    # Unconditional reference: what the abstract / Sec 7.1 keep quoting.
    print(f"\n{'='*74}\nUNCONDITIONAL reference (seeds {REF_SEEDS[0]}-"
          f"{REF_SEEDS[-1]}, all instances) -- for the caption\n{'='*74}")
    for name in STRUCTURES:
        recs = [pool[name][s] for s in REF_SEEDS if s in pool.get(name, {})]
        if not recs:
            continue
        vals = [r["mechanisms"]["dsfap"]["final_subsidy_pct"] for r in recs]
        sel = aggregates.get(name, {}).get("dsfap.final_subsidy_pct.mean")
        print(f"{STRUCTURES[name][0]:<26} DSFAP Sub.% uncond "
              f"{_mean(vals):.2f} +- {_std(vals):.2f} (max {max(vals):.2f}, "
              f"{len(recs)} inst.)"
              + (f"   matched {sel:.2f}" if sel is not None else ""))

    os.makedirs(OUT_DIR, exist_ok=True)
    # Separate filename so a robustness run never overwrites Table 1's data.
    out_path = os.path.join(OUT_DIR, "results_all_qualified.json"
                            if all_qualified else "results.json")
    with open(out_path, "w") as f:
        json.dump({"experiment": "exp4_baselines_v3_matched", "n_forwarders": n,
                   "selection_mode": "all_qualified" if all_qualified else "first_n",
                   # null under --all-qualified: no cap was applied, so reading
                   # this as one would misstate how the set was built.
                   "n_select": None if all_qualified else n_select,
                   "timestamp": datetime.now().isoformat(),
                   "source_files": [fn for fn, _, _ in used],
                   # Screened cells whose worker raised; counted in each
                   # structure's "screened" but of unknown outcome.
                   "failed_cells": {name: sorted(seeds)
                                    for name, seeds in failed.items()},
                   "selection": selection, "aggregates": aggregates,
                   "per_structure": per}, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
