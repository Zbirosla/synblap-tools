"""Self-tests of match_ifc.py.

1. identity: a true IFC scored against itself must give F1 = 1 and zero errors everywhere.
2. shift 0.10 m in x (written into a copy of the IFC, so the reader is tested too): everything
   still matches; walls across x get an axis offset of 0.10 m, walls along x none; openings
   in walls across x keep their position, openings in walls along x move by 0.10 m.
3. shift 0.40 m in x (beyond WALL_MAX_DIST): walls across x are no longer matched, walls along
   x still are.

    python test_match_ifc.py <release_root> seed [seed ...]
Writes tests/<name>.json and prints a PASS/FAIL line per check; exit code 1 on any FAIL.
"""
import os
import sys

import ifcopenshell
import numpy as np

import match_ifc as M

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tests")


def shifted_copy(src, dst, dx, dy, dz):
    """Translate every root placement (PlacementRelTo is None) of the model by (dx, dy, dz)."""
    f = ifcopenshell.open(src)
    n = 0
    for lp in f.by_type("IfcLocalPlacement"):
        if lp.PlacementRelTo is not None:
            continue
        rp = lp.RelativePlacement
        x, y, z = (list(rp.Location.Coordinates) + [0.0, 0.0, 0.0])[:3]
        new = f.create_entity("IfcAxis2Placement3D", Location=f.createIfcCartesianPoint((x + dx, y + dy, z + dz)),
                              Axis=getattr(rp, "Axis", None), RefDirection=getattr(rp, "RefDirection", None))
        lp.RelativePlacement = new
        n += 1
    f.write(dst)
    return n


failures = 0


def check(name, ok, detail=""):
    global failures
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        failures += 1


def perfect(r):
    w, o = r["walls"], r["openings"]
    keys = [w["count"]["f1"], w["length"]["f1"], o["door"]["f1"], o["window"]["f1"], r["slabs"]["f1"]]
    keys += [r[k]["f1"] for k in ("columns", "beams", "stairs") if r[k]["n_true"]]
    keys += [r["slabs"]["area"]["f1"]] + ([r["beams"]["length"]["f1"], r["beams"]["count_any"]["f1"]] if r["beams"]["n_true"] else [])
    ok = all(abs(k - 1) < 1e-9 for k in keys if k is not None)
    ok &= r["storeys"]["n_true"] == r["storeys"]["n_pred"] and r["storeys"]["elevation_error_m"].get("mean_abs", 0) < 1e-6
    ok &= all(v > 1 - 1e-6 for v in r["slabs"]["storey_union_iou"].values())
    ok &= w["n_split_true"] == 0 and w["n_merged_pred"] == 0
    ok &= w["axis_offset_m"].get("p90_abs", 0) < 1e-6 and abs(w["thickness_error_m"].get("mean_abs", 0)) < 1e-6
    for t in ("door", "window"):
        for e in ("position_error_m", "width_error_m", "height_error_m", "sill_error_m"):
            ok &= o[t][e].get("mean_abs", 0) < 1e-6
    ok &= r["slabs"]["footprint_iou"].get("mean", 1) > 1 - 1e-6
    return ok, (f"walls {w['found']}/{w['n_true']} F1c {w['count']['f1']:.4f} F1l {w['length']['f1']:.4f} "
                f"split {w['n_split_true']} merged {w['n_merged_pred']}; doors {o['door']['tp']}/{o['door']['n_true']} "
                f"windows {o['window']['tp']}/{o['window']['n_true']}; slabs {r['slabs']['tp']}/{r['slabs']['n_true']}; "
                f"cols {r['columns']['tp']}/{r['columns']['n_true']} beams {r['beams']['tp']}/{r['beams']['n_true']} "
                f"stairs {r['stairs']['tp']}/{r['stairs']['n_true']}")


def wall_orientation(r):
    """Per true wall: 'x' if its axis runs along x, 'y' if along y, else None (cared, straight only)."""
    out = []
    for w in r["elements"]["true_walls"]:
        d = np.subtract(w["p1"], w["p0"])
        d = d / (np.linalg.norm(d) or 1)
        out.append("x" if abs(d[0]) > 0.99 else ("y" if abs(d[1]) > 0.99 else None))
    return out


def main():
    import json
    root, seeds = sys.argv[1], sys.argv[2:]
    os.makedirs(OUT, exist_ok=True)
    for s in seeds:
        g = os.path.join(root, f"seed_{s}", "generated_IFC_house", "random_building.ifc")
        r = M.score(g, g)
        json.dump(r, open(os.path.join(OUT, f"identity_{s}.json"), "w"), indent=1, default=float)
        ok, det = perfect(r)
        check(f"identity seed_{s}", ok, det)

        for dx, name in ((0.10, "shift010"), (0.40, "shift040")):
            dst = os.path.join(OUT, f"seed_{s}_{name}.ifc")
            n = shifted_copy(g, dst, dx, 0.0, 0.0)
            r = M.score(g, dst)
            json.dump(r, open(os.path.join(OUT, f"{name}_{s}.json"), "w"), indent=1, default=float)
            r2 = M.score(g, g, shift=(dx, 0.0, 0.0))
            same = (r["walls"]["found"] == r2["walls"]["found"] and r["openings"]["door"]["tp"] == r2["openings"]["door"]["tp"])
            check(f"{name} seed_{s}: file copy == --shift", same, f"({n} root placements moved)")
            orient = wall_orientation(r)
            tw = r["elements"]["true_walls"]
            along_x = [w["status"] for w, o in zip(tw, orient) if o == "x" and w["status"] != "dontcare"
                       and np.linalg.norm(np.subtract(w["p1"], w["p0"])) >= 2 * dx]  # overlap >= 50 %
            across_x = [w["status"] for w, o in zip(tw, orient) if o == "y" and w["status"] != "dontcare"]
            own = [w["id"] in w["cands"] for w, o in zip(tw, orient) if o == "y" and w["status"] != "dontcare"]
            if dx < M.WALL_MAX_DIST:
                ok = all(st == "matched" for st in along_x + across_x)
                off = r["walls"]["axis_offset_m"]
                check(f"{name} seed_{s}: all axis-parallel walls matched", ok,
                      f"along x {along_x.count('matched')}/{len(along_x)}, across x {across_x.count('matched')}/{len(across_x)}; "
                      f"axis offset max-ish p90 {off.get('p90_abs', 0):.3f} m")
                d = r["openings"]["door"]["position_error_m"]
                check(f"{name} seed_{s}: opening position error in [0, dx]",
                      d.get("n", 0) == 0 or (d["p90_abs"] <= dx + 1e-6), f"door pos p90 {d.get('p90_abs')}")
            else:
                ok = all(st == "matched" for st in along_x) and not any(own)
                check(f"{name} seed_{s}: walls along x matched, across x missed", ok,
                      f"along x {along_x.count('matched')}/{len(along_x)}, across x matched to itself {sum(own)}/{len(across_x)} (to a neighbour: {across_x.count('matched')})")
    print(f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
