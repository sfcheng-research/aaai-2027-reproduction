"""Verify all 45 displayed Table 1 cells at their printed precision."""
import json
import os
import re
import sys

from src.paths import RESULTS, ROOT

DEFAULT_JSON = RESULTS / "exp4_v3_matched/results.json"
DEFAULT_TEX = RESULTS / "paper_tables/table1.tex"

STRUCT_KEY = {"Conc.": "A_top_heavy", "Frag.": "B_fragmented",
              "Homog.": "C_homogeneous"}
MECH_KEY = {"DSFAP": "dsfap", "Shapley": "shapley_only",
            "Fair.\\ core": "fairest_core", "CoS": "static_cos",
            "Online MC": "online_mc"}
# (column label, aggregate metric, formatter) in the table's column order.
# Sub.% was dropped from Table 1 on 2026-07-29 (its baseline cells were 0.00 by
# construction, its DSFAP cell duplicated main sec. 7.1 at a different
# conditioning). Re-adding it here alone is enough -- the expected field count
# below is derived from this list, not hard-coded.
COLUMNS = [("l2", "final_l2", lambda v: f"{round(v):d}"),
           ("maxStab%", "max_stab_pct", lambda v: f"{v:.2f}"),
           ("#Cons.", "n_cons_violations", lambda v: f"{round(v):d}")]
N_FIELDS = 2 + len(COLUMNS)     # struct and mechanism precede the metric cells


def strip_rev(s):
    """Remove ``\\rev{...}`` wrappers, keeping their contents.

    Brace-matched rather than regex, because cell contents carry braces of
    their own (``6{,}642``).
    """
    while True:
        i = s.find("\\rev{")
        if i < 0:
            return s
        depth, j = 0, i + 4
        while j < len(s):
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        s = s[:i] + s[i + 5:j] + s[j + 1:]


def normalize(num):
    """Digits of a printed number, for precision-faithful comparison.

    Drops LaTeX thousands separators and a sign that only survives because the
    value rounds to zero (``-0.00`` and ``0.00`` are the same cell).
    """
    num = num.replace("{,}", "").replace(",", "").strip()
    if num.lstrip("-").strip("0.") == "":
        num = num.lstrip("-")
    return num


def parse_cell(cell):
    """``$6{,}642 \\pm 936$\\,(5)`` -> ('6642', '936', 5)."""
    cell = strip_rev(cell).strip()
    m = re.search(r"\\,\((\d+)\)", cell)
    count = int(m.group(1)) if m else None
    cell = re.sub(r"\\,\(\d+\)", "", cell).replace("$", "").strip()
    parts = cell.split("\\pm")
    if len(parts) != 2:
        return None, None, count
    return normalize(parts[0]), normalize(parts[1]), count


def parse_table(tex_path):
    """[(struct_key, mech_key, [(mean, std, count), ...])] in printed order."""
    with open(tex_path) as f:
        tex = f.read()
    anchor = tex.index("\\label{tab:baselines}")
    body = tex[tex.index("\\begin{tabular}", anchor):
               tex.index("\\end{tabular}", anchor)]

    rows, struct = [], None
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("%") or "&" not in line:
            continue
        line = re.sub(r"\\\\.*$", "", line)          # drop \\ and trailing comment
        cells = line.split("&")
        if len(cells) != N_FIELDS:
            continue
        s_raw = strip_rev(cells[0]).strip()
        if s_raw in STRUCT_KEY:
            struct = STRUCT_KEY[s_raw]
        mech_raw = strip_rev(cells[1]).strip()
        if mech_raw not in MECH_KEY or struct is None:
            continue
        rows.append((struct, MECH_KEY[mech_raw],
                     [parse_cell(c) for c in cells[2:N_FIELDS]]))
    return rows


def main():
    json_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_JSON
    tex_path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_TEX
    with open(json_path) as f:
        agg = json.load(f)["aggregates"]

    rows = parse_table(tex_path)
    print(f"tex : {os.path.relpath(tex_path, ROOT)}")
    print(f"json: {os.path.relpath(json_path, ROOT)}")
    print(f"parsed {len(rows)} rows / {sum(len(r[2]) for r in rows)} cells\n")

    # A row filter that silently matches nothing would otherwise report "0
    # mismatches" and exit 0 -- a green light for an unverified table. Every
    # structure must contribute every mechanism.
    want_rows = len(STRUCT_KEY) * len(MECH_KEY)
    if len(rows) != want_rows:
        sys.exit(f"ABORT: parsed {len(rows)} rows, expected {want_rows}. The "
                 f"tabular's shape no longer matches this script's "
                 f"expectations ({N_FIELDS} '&'-separated fields per row, "
                 f"columns {[c[0] for c in COLUMNS]}). Nothing was verified.")

    checked, bad = 0, []
    for struct, mech, cells in rows:
        if struct not in agg:
            bad.append(f"{struct}: absent from the JSON's aggregates")
            continue
        a = agg[struct]
        for (label, metric, fmt), (mean_s, std_s, _count) in zip(COLUMNS, cells):
            if mean_s is None:
                bad.append(f"{struct:<14} {mech:<13} {label:<9} "
                           f"no '\\pm' in cell -- cannot verify as mean +- std")
                continue
            want_mean = normalize(fmt(a[f"{mech}.{metric}.mean"]))
            want_std = normalize(fmt(a[f"{mech}.{metric}.std"]))
            checked += 1
            if (mean_s, std_s) != (want_mean, want_std):
                bad.append(f"{struct:<14} {mech:<13} {label:<9} "
                           f"tex {mean_s} +- {std_s}   json {want_mean} +- {want_std}")

    for line in bad:
        print("MISMATCH  " + line)
    print(f"\n{len(bad)} mismatch(es) in {checked} cells checked")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
