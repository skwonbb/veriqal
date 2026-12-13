"""Collect the hardware runs of hw_main.py job by job.
Usage: python src/hw_fetch.py [<dir> ...]
"""
import csv
import datetime as dt
import glob
import json
import os
import sys

import numpy as np

from hw_main import DEVICES, OUT, save_properties

TABLE = "data/hw/jobs.csv"
COLS = ["condition", "backend", "rep", "job_id", "submitted", "status", "running", "usage_s", "calibration_last_update",
        "n_pubs"]


def fetch_dir(s, d, backends):
    meta = json.load(open(f"{d}/meta.json"))
    os.makedirs(f"{d}/bits", exist_ok=True)
    for jm in meta["jobs"]:
        out = f"{d}/bits/{jm['backend']}_r{jm['rep']}.npz"
        if os.path.exists(out):
            continue
        job = s.job(jm["job_id"])
        jm["status"] = str(job.status())
        if jm["status"] != "DONE":
            continue
        res = job.result()
        arrs = {}
        for j, r in zip(jm["pubs"], res):
            ba = r.data.meas
            assert ba.num_bits == meta["n"] and ba.num_shots == meta["shots"], (d, jm["job_id"])
            arrs[f"p{j}"] = ba.array
        m = job.metrics()
        jm["metrics"] = m
        jm["usage_s"] = job.usage()
        jm["running"] = m["timestamps"]["running"]
        run = dt.datetime.fromisoformat(jm["running"].replace("Z", "+00:00"))
        b = backends.setdefault(jm["backend"], s.backend(DEVICES[jm["backend"]]))
        pr = b.properties(datetime=run)
        base = f"{d}/run_{b.name}_r{jm['rep']}"
        save_properties(b, pr, base)
        jm["calibration"] = {"base": base, "last_update": str(pr.last_update_date)}
        np.savez_compressed(out, pubs=np.array(jm["pubs"]), num_bits=meta["n"], **arrs)
        json.dump(meta, open(f"{d}/meta.json", "w"), indent=1, default=str)
    if all(os.path.exists(f"{d}/bits/{jm['backend']}_r{jm['rep']}.npz") for jm in meta["jobs"]):
        for k in DEVICES:
            arrs = {}
            for jm in meta["jobs"]:
                if jm["backend"] == k:
                    z = np.load(f"{d}/bits/{k}_r{jm['rep']}.npz")
                    arrs.update({f"p{j}": z[f"p{j}"] for j in jm["pubs"]})
            idx = sorted(int(x[1:]) for x in arrs)
            np.savez_compressed(f"{d}/bits_{k}.npz", pubs=np.array(idx), num_bits=meta["n"], **arrs)
        meta["complete"] = True
    json.dump(meta, open(f"{d}/meta.json", "w"), indent=1, default=str)
    return meta


def main():
    from qiskit_ibm_runtime import QiskitRuntimeService
    s = QiskitRuntimeService()
    dirs = sys.argv[1:] or [d for d in sorted(glob.glob(f"{OUT}/n*")) if "reps" in json.load(open(f"{d}/meta.json"))]
    backends, rows = {}, []
    names = {os.path.basename(d) for d in dirs}
    if os.path.exists(TABLE):
        rows = [r for r in csv.DictReader(open(TABLE, newline="")) if r["condition"] not in names]
    for d in dirs:
        meta = fetch_dir(s, d, backends)
        for jm in meta["jobs"]:
            rows.append({"condition": os.path.basename(d), "backend": jm["backend"], "rep": jm["rep"],
                         "job_id": jm["job_id"], "submitted": jm.get("submitted"), "status": jm.get("status"),
                         "running": jm.get("running"), "usage_s": jm.get("usage_s"),
                         "calibration_last_update": (jm.get("calibration") or {}).get("last_update"),
                         "n_pubs": len(jm["pubs"])})
        done = sum(os.path.exists(f"{d}/bits/{jm['backend']}_r{jm['rep']}.npz") for jm in meta["jobs"])
        cals = sorted({(jm["backend"], (jm.get("calibration") or {}).get("last_update")) for jm in meta["jobs"]
                       if jm.get("calibration")})
        print(f"{os.path.basename(d)}: {done}/{len(meta['jobs'])} saved; calibrations {cals}", flush=True)
    with open(TABLE, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["condition"], r["backend"], int(r["rep"]))))


if __name__ == "__main__":
    main()
