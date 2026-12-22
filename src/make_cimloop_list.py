"""List of distinct designs for Stage 3: the design every method returns on every benchmark, and every design
HyperOPT evaluated (for the Stage 1 versus CiMLoop comparison). Designs are distinct per class count.

  python src/make_cimloop_list.py                                   # results/search -> results/cimloop_designs.csv
  python src/make_cimloop_list.py --results results/search results/search_s43
"""

import argparse
import csv
from pathlib import Path

import params

KEYS = ("D", "ob", "CB", "db", "QB")


def rd(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=[str(params.RESULTS / ("search" + params.RESULTS_SUFFIX))])
    ap.add_argument("--out", default=str(params.RESULTS / "cimloop_designs.csv"))
    a = ap.parse_args()
    found = {}

    def add(ds, row, src):
        k = (params.CLASSES[ds],) + tuple(int(float(row[k])) for k in KEYS)
        found.setdefault(k, {"dataset": ds, "sources": set()})["sources"].add(src)

    for root in a.results:
        for sp in sorted(Path(root).glob("*/area*/loss*/*/summary.csv")):
            method, ds = sp.parent.name, sp.parents[3].name
            add(ds, rd(sp)[0], method)
            if method == "hyperopt":
                for r in rd(sp.parent / "status.csv"):
                    add(ds, r, "hyperopt_eval")
    rows = [
        {
            "design_id": f"d{i:04d}",
            "representative_dataset": v["dataset"],
            "class_count": k[0],
            "D": k[1],
            "ob": k[2],
            "CB": k[3],
            "db": k[4],
            "QB": k[5],
            "sources": "|".join(sorted(v["sources"])),
        }
        for i, (k, v) in enumerate(sorted(found.items()), start=1)
    ]
    if not rows:
        raise SystemExit(f"no search results under {a.results}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} distinct designs -> {a.out}")


if __name__ == "__main__":
    main()
