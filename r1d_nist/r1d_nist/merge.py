"""Merge placement CSVs; a later file's row replaces an earlier one with the same (shoulder, fwd, lat).

python -m r1d_nist.merge results/placements.csv results/placements_close.csv results/placements_top_maps.csv \
    --out results/placements_all.csv
"""
import argparse
import csv


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    key = lambda r: (float(r["shoulder"]), float(r["fwd"]), float(r["lat"]))
    rows = {}
    for p in a.csvs:
        for r in csv.DictReader(open(p)):
            rows[key(r)] = r
    out = [rows[k] for k in sorted(rows)]
    keys = list(dict.fromkeys(k for r in out for k in r))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(out)
    print(f"wrote {a.out}: {len(out)} placements")


if __name__ == "__main__":
    main()
