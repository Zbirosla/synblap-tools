"""Consistency checker for released SYNBLAP-1k buildings (works on the released files alone).

    python synblap_check.py <seed folder> [<seed folder> ...]      exit code 0 when every building passes

Checks per building:
 1. the instance table hash recorded in the LAZ ("SYNBLAP labels" VLR) equals the hash of point_instances.csv;
 2. every class id in the cloud is in the legend; every instance id in the cloud is in the instance table (0 = none);
 3. every point's class equals the class of its instance in the table;
 4. the point count of every instance in the cloud equals n_points in the table, and the total equals the header;
 5. GlobalIds are 22-character IFC GlobalIds and unique per (GlobalId, class);
 6. the IFC model and the label summary are present.
The full label check against the scene geometry needs the full-resolution cloud and the per-point triangle file,
which are not part of the release; it was run on test buildings (see the article).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys

import numpy as np

GID = re.compile(r"^[0-9A-Za-z_$]{22}$")


def instances_sha256_from_csv(path: str) -> str:
    with open(path, encoding="utf-8", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["instance_id"]))
    h = hashlib.sha256()
    for r in rows:
        h.update(f"{int(r['instance_id'])},{r['global_id']},{int(r['class_id'])},{int(r['element_index'])}\n"
                 .encode("utf-8"))
    return h.hexdigest()


def check(folder: str) -> list:
    import laspy
    errs = []
    out = os.path.join(folder, "output")
    gen = os.path.join(folder, "generated_IFC_house")
    laz = os.path.join(out, "random_building_labelled.laz")
    inst_csv = os.path.join(out, "point_instances.csv")
    for p in (laz, inst_csv, os.path.join(out, "point_labels_legend.csv"), os.path.join(gen, "random_building.ifc"),
              os.path.join(out, "point_labels_summary.json")):
        if not os.path.isfile(p):
            errs.append(f"missing {os.path.relpath(p, folder)}")
    if errs:
        return errs
    with open(os.path.join(out, "point_labels_legend.csv"), encoding="utf-8", newline="") as fh:
        legend = {int(r["class_id"]) for r in csv.DictReader(fh)}
    with open(inst_csv, encoding="utf-8", newline="") as fh:
        table = {int(r["instance_id"]): r for r in csv.DictReader(fh)}
    las = laspy.read(laz)
    payload = None
    for v in las.header.vlrs:
        if getattr(v, "description", "") == "SYNBLAP labels":
            payload = json.loads(bytes(v.record_data).decode("utf-8").rstrip("\x00"))
    if payload is None:
        errs.append("no 'SYNBLAP labels' record in the LAZ header")
    elif payload.get("instances_sha256") != instances_sha256_from_csv(inst_csv):
        errs.append("instance table hash differs from the hash recorded in the LAZ")
    cls = np.asarray(las.class_id)
    inst = np.asarray(las.instance_id)
    bad_cls = sorted(set(np.unique(cls).tolist()) - legend)
    if bad_cls:
        errs.append(f"class ids not in the legend: {bad_cls[:10]}")
    ids, counts = np.unique(inst, return_counts=True)
    missing = [int(i) for i in ids if int(i) != 0 and int(i) not in table]
    if missing:
        errs.append(f"{len(missing)} instance ids not in the instance table, e.g. {missing[:5]}")
    # class of every point = class of its instance
    lut = np.zeros(int(max(ids.max(), max(table) if table else 0)) + 1, dtype=np.int32) - 1
    for k, r in table.items():
        lut[k] = int(r["class_id"])
    with_inst = inst > 0
    wrong = int(np.count_nonzero(lut[inst[with_inst]] != cls[with_inst]))
    if wrong:
        errs.append(f"{wrong} points whose class differs from their instance's class")
    cnt = dict(zip(ids.tolist(), counts.tolist()))
    diff = [k for k, r in table.items() if int(r.get("n_points") or 0) != cnt.get(k, 0)]
    if diff:
        errs.append(f"{len(diff)} instances whose point count differs from the table, e.g. {diff[:5]}")
    if int(las.header.point_count) != len(cls):
        errs.append("header point count differs from the points read")
    bad_gid = [r["global_id"] for r in table.values() if not GID.match(r["global_id"] or "")]
    if bad_gid:
        errs.append(f"{len(bad_gid)} malformed GlobalIds, e.g. {bad_gid[:3]}")
    pairs = [(r["global_id"], r["class_id"]) for r in table.values()]
    if len(pairs) != len(set(pairs)):
        errs.append("duplicate (GlobalId, class) pairs in the instance table")
    return errs


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    bad = 0
    for f in argv:
        e = check(f)
        print(f"{os.path.basename(os.path.abspath(f))}: {'OK' if not e else 'FAIL'}")
        for x in e:
            print("   ", x)
        bad += bool(e)
    print(f"{len(argv) - bad} of {len(argv)} buildings pass")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
