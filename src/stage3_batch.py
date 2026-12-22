"""Stage 3 for a list of designs (CiMLoop container). Resumable: designs already in the output file are skipped.

python3 src/stage3_batch.py --designs results/cimloop_designs.csv --out results/stage3_cimloop.csv
"""

import argparse
import csv
import os
import time

import params
import stage3_cimloop as s3


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", required=True)
    ap.add_argument("--out", default="results/stage3_cimloop.csv")
    a = ap.parse_args()
    if params.CIMLOOP_MACRO != "basic_analog_128" or (params.R, params.K) != (128, 128):
        raise SystemExit(
            "expected the basic_analog_128 macro and a 128 x 128 array (the stock basic_analog macro is 32 x 32)"
        )

    key = lambda r: (int(r["class_count"]), *(int(float(r[k])) for k in ("D", "ob", "CB", "db", "QB")))
    designs = read(a.designs)
    done = {key(r) for r in read(a.out)} if os.path.exists(a.out) else set()
    print(f"{len(designs)} designs, {sum(key(d) in done for d in designs)} already done")
    fields = ["design_id", "class_count", "sources", "macro", "array"] + s3.FIELDS + ["wall_s"]
    with open(a.out, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if f.tell() == 0:
            writer.writeheader()
        for n, d in enumerate(designs, start=1):
            if key(d) in done:
                continue
            t0 = time.time()
            res = s3.run_candidate(
                int(d["D"]), int(d["ob"]), int(d["CB"]), int(d["db"]), int(d["QB"]), d["representative_dataset"]
            )
            row = {
                "design_id": d["design_id"],
                "class_count": d["class_count"],
                "sources": d.get("sources", ""),
                "macro": params.CIMLOOP_MACRO,
                "array": f"{params.R}x{params.K}",
                **res,
                "wall_s": round(time.time() - t0, 2),
            }
            writer.writerow(row)
            f.flush()
            print(
                f"[{n}/{len(designs)}] {d['design_id']} success={res['success']} energy={res.get('system_energy_pJ')}",
                flush=True,
            )


if __name__ == "__main__":
    main()
