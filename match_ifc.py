"""Element-wise scorer for scan-to-BIM output against a SYNBLAP-1k ground-truth IFC.

    python match_ifc.py TRUE.ifc PRED.ifc -o result.json [--shift DX DY DZ]

Both models are read with IfcOpenShell. Every quantity is computed from the geometric
representation in world coordinates (``use-world-coords``, openings not subtracted); names,
GlobalIds and predefined types are not used for matching. The two models must share one
coordinate frame (SYNBLAP scans and IFCs do; a scan-to-BIM tool that keeps the scan
coordinates writes its IFC in the same frame). ``--shift`` translates the predicted model
before scoring and exists only to test the scorer.

Element sets (the same rules on both sides)
-------------------------------------------
storeys        IfcBuildingStorey.Elevation of the true model. Each element is put on the
               highest true level <= its lowest point + STOREY_TOL. Predicted elements are
               put on the TRUE levels too, so "same storey" means the same true storey.
slab           IfcSlab that is not a stair part (aggregated into an IfcStair) and not a
               LANDING, is flat (vertical extent <= SLAB_MAX_DZ) and covers >= SLAB_MIN_AREA.
               True slabs under SLAB_SCORE_AREA (balconies, flat roof pieces) are don't care.
floor levels   Storey elevations are a convention (SYNBLAP: bottom of the floor slab; many
               tools: its top), so levels are compared from geometry: the level of a storey
               is the top of its largest slab, in both models. The IfcBuildingStorey counts
               and elevations are reported as well, but not used as an error.
wall           IfcWall / IfcWallStandardCase. Plan footprint = union of the projected mesh
               triangles; axis = long centre line of its minimum rotated rectangle; length =
               long side; thickness = footprint area / length. A wall whose footprint fills
               less than RECT_MIN of that rectangle is "irregular" (curved, L-shaped) and is
               matched by footprint overlap instead of by axis.
               True walls lower than WALL_MIN_H or shorter than WALL_MIN_LEN (lintel infills,
               knee walls, parapets), and true walls lying >= WALL_CONTAINED inside the
               footprint of another true wall of the same storey (pocket-door infills), are
               "don't care": they are not counted as missed, and a prediction that matches
               only such walls is neither correct nor false.
opening        IfcOpeningElement that voids a wall. Type: the filling's class (IfcDoor ->
               door, IfcWindow -> window); an unfilled opening is a door when its bottom is
               less than DOOR_MAX_SILL above the host wall base, else a window. Width =
               extent along the host wall axis, height = vertical extent, sill = bottom
               elevation (absolute z, so errors compare like with like).
column         IfcColumn: plan centroid of its footprint.
beam           IfcBeam: axis as for walls.
stair          IfcStair: union of the footprints of its parts (or its own body).

Matching (fixed thresholds below)
---------------------------------
walls     candidate pair: same storey, vertical overlap >= WALL_MIN_OVERLAP x the lower
          wall's height, axis angle <= WALL_MAX_ANGLE, mean distance of the
          overlap part of the predicted axis to the true axis line <= WALL_MAX_DIST, overlap
          along the true axis >= WALL_MIN_OVERLAP x the shorter of the two lengths.
          Irregular walls: same storey and plan intersection >= WALL_MIN_OVERLAP x the
          smaller footprint.
          Count metrics are many-to-many: a true wall is found if it has a candidate, a
          predicted wall is correct if it has one. A true wall with >= 2 predicted candidates
          is "split" when the candidates together cover >= SPLIT_MIN_GAIN more of its axis than
          the best single one; "merged" is the same for a predicted wall and its true candidates.
          Length metrics: recall = true axis length covered by the union of the projections
          of its candidates / total true length; precision likewise for predicted walls.
          Errors (axis offset, thickness) on one-to-one pairs (greedy by overlap length).
openings  candidate pair: the two host walls are a wall candidate pair, plan centre distance
          <= OPENING_MAX_DIST. One-to-one, greedy by distance, type-agnostic; per-type
          precision / recall count a pair only when the types agree (the confusion matrix is
          reported).
columns   same storey, plan centroid distance <= COLUMN_MAX_DIST; one-to-one greedy.
beams     as walls, plus |top elevation difference| <= BEAM_MAX_DZ; one-to-one greedy, and
          many-to-many (a beam modelled as several pieces): count found / correct and
          precision / recall by length (length of each axis covered by compatible beams).
stairs    same storey, plan intersection >= STAIR_MIN_OVERLAP x the smaller footprint.
slabs     same storey (of the slab top), one-to-one greedy by footprint IoU (>= SLAB_MIN_IOU);
          also, per storey, the IoU of the union of all true and of all predicted slab
          footprints, and floor-area precision / recall of these unions (common area / predicted
          area, common area / true area), both insensitive to how a floor is divided into slabs.
"""
import argparse
import json
import math
import sys
from collections import defaultdict

import ifcopenshell
import ifcopenshell.geom
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

# --- fixed thresholds (do not tune per method) ---------------------------------------------
STOREY_TOL = 0.5          # m, element base may sit this far below a level
STOREY_MATCH = 0.5        # m, a predicted storey within this of a true one is the same storey
SLAB_MAX_DZ = 0.5         # m, vertical extent of a flat slab
SLAB_MIN_AREA = 2.0       # m2, smaller slabs are not read at all
SLAB_SCORE_AREA = 10.0    # m2, smaller true slabs (balconies, roof pieces) are don't care
SLAB_MIN_IOU = 0.10
RECT_MIN = 0.80           # footprint / min-rotated-rectangle area of a straight wall
WALL_MIN_H = 1.5          # m, shorter true walls are don't care
WALL_MIN_LEN = 0.5        # m
WALL_MAX_ANGLE = 10.0     # deg
WALL_MAX_DIST = 0.30      # m
WALL_MIN_OVERLAP = 0.50   # share of the shorter wall (plan) and of the lower wall (height)
WALL_CONTAINED = 0.80     # true wall this much inside another true wall's footprint: don't care
SPLIT_MIN_GAIN = 0.30     # m, extra coverage that makes a second candidate a split / merge
DOOR_MAX_SILL = 0.15      # m
OPENING_MAX_DIST = 0.50   # m
COLUMN_MAX_DIST = 0.50    # m
BEAM_MAX_DZ = 0.50        # m
STAIR_MIN_OVERLAP = 0.30
THRESHOLDS = {k: v for k, v in globals().items() if k.isupper()}


# --- geometry -------------------------------------------------------------------------------
def _settings():
    s = ifcopenshell.geom.settings()
    s.set("use-world-coords", True)
    s.set("disable-opening-subtractions", True)
    return s


class Mesh:
    def __init__(self, verts, faces):
        self.v = verts
        self.f = faces

    @property
    def zmin(self):
        return float(self.v[:, 2].min())

    @property
    def zmax(self):
        return float(self.v[:, 2].max())

    def footprint(self):
        tris = []
        for a, b, c in self.f:
            p = self.v[[a, b, c], :2]
            area2 = abs((p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1]))
            if area2 > 1e-8:
                tris.append(Polygon(p))
        if not tris:
            return Polygon()
        return unary_union(tris).buffer(0.002).buffer(-0.002)


def shape_of(elem, settings, shift):
    try:
        sh = ifcopenshell.geom.create_shape(settings, elem)
    except Exception:
        return None
    g = sh.geometry
    v = np.asarray(g.verts, dtype=float).reshape(-1, 3)
    f = np.asarray(g.faces, dtype=int).reshape(-1, 3)
    if len(v) == 0 or len(f) == 0:
        return None
    return Mesh(v + shift, f)


def merge_meshes(meshes):
    meshes = [m for m in meshes if m is not None]
    if not meshes:
        return None
    off, vs, fs = 0, [], []
    for m in meshes:
        vs.append(m.v)
        fs.append(m.f + off)
        off += len(m.v)
    return Mesh(np.vstack(vs), np.vstack(fs))


def axis_of(fp):
    """Long centre line of the minimum rotated rectangle: (p0, p1, length, thickness, rectangularity)."""
    if fp.is_empty or fp.area <= 0:
        return None
    rect = fp.minimum_rotated_rectangle
    c = np.asarray(rect.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
    if l1 >= l2:
        p0, p1, length = (c[0] + c[3]) / 2, (c[1] + c[2]) / 2, l1
    else:
        p0, p1, length = (c[0] + c[1]) / 2, (c[3] + c[2]) / 2, l2
    if length <= 0:
        return None
    rectness = fp.area / rect.area if rect.area > 0 else 0.0
    return p0, p1, float(length), float(fp.area / length), float(rectness)


def storey_index(z, levels):
    idx = 0
    for i, e in enumerate(levels):
        if e <= z + STOREY_TOL:
            idx = i
    return idx


# --- reading --------------------------------------------------------------------------------
def _parent_is_stair(e):
    for rel in getattr(e, "Decomposes", []) or []:
        if rel.RelatingObject.is_a("IfcStair"):
            return True
    return False


def read_model(path, levels=None, shift=(0.0, 0.0, 0.0)):
    f = ifcopenshell.open(path)
    st = _settings()
    shift = np.asarray(shift, dtype=float)
    storeys = sorted(float(s.Elevation or 0.0) + shift[2] for s in f.by_type("IfcBuildingStorey"))
    if levels is None:
        levels = storeys
    m = {"path": path, "storey_elevations": storeys, "skipped_no_geometry": defaultdict(int)}

    walls = []
    wall_by_id = {}
    for w in f.by_type("IfcWall"):
        mesh = shape_of(w, st, shift)
        if mesh is None:
            m["skipped_no_geometry"]["IfcWall"] += 1
            continue
        fp = mesh.footprint()
        ax = axis_of(fp)
        if ax is None:
            m["skipped_no_geometry"]["IfcWall"] += 1
            continue
        p0, p1, length, thick, rectness = ax
        d = {"id": w.id(), "gid": w.GlobalId, "p0": p0, "p1": p1, "length": length, "thickness": thick,
             "rect": rectness, "irregular": rectness < RECT_MIN, "fp": fp,
             "zmin": mesh.zmin, "zmax": mesh.zmax, "height": mesh.zmax - mesh.zmin,
             "storey": storey_index(mesh.zmin, levels)}
        walls.append(d)
        wall_by_id[w.id()] = d
    m["walls"] = walls

    openings = []
    for o in f.by_type("IfcOpeningElement"):
        hosts = [r.RelatingBuildingElement for r in (o.VoidsElements or [])]
        if not hosts or hosts[0].id() not in wall_by_id:
            continue
        host = wall_by_id[hosts[0].id()]
        mesh = shape_of(o, st, shift)
        if mesh is None:
            m["skipped_no_geometry"]["IfcOpeningElement"] += 1
            continue
        u = (host["p1"] - host["p0"]) / host["length"]
        t = (mesh.v[:, :2] - host["p0"]) @ u
        t0, t1 = float(t.min()), float(t.max())
        fill = [r.RelatedBuildingElement for r in (o.HasFillings or [])]
        if fill and fill[0].is_a("IfcDoor"):
            typ = "door"
        elif fill and fill[0].is_a("IfcWindow"):
            typ = "window"
        else:
            typ = "door" if mesh.zmin - host["zmin"] < DOOR_MAX_SILL else "window"
        c = host["p0"] + u * (t0 + t1) / 2
        openings.append({"id": o.id(), "host": host["id"], "type": typ, "filled": bool(fill),
                         "centre": c, "a": host["p0"] + u * t0, "b": host["p0"] + u * t1, "width": t1 - t0, "height": mesh.zmax - mesh.zmin,
                         "sill": mesh.zmin, "storey": host["storey"]})
    m["openings"] = openings

    slabs = []
    for s in f.by_type("IfcSlab"):
        if s.PredefinedType == "LANDING" or _parent_is_stair(s):
            continue
        mesh = shape_of(s, st, shift)
        if mesh is None:
            m["skipped_no_geometry"]["IfcSlab"] += 1
            continue
        if mesh.zmax - mesh.zmin > SLAB_MAX_DZ:
            continue
        fp = mesh.footprint()
        if fp.area < SLAB_MIN_AREA:
            continue
        slabs.append({"id": s.id(), "fp": fp, "top": mesh.zmax, "bottom": mesh.zmin,
                      "thickness": mesh.zmax - mesh.zmin, "storey": storey_index(mesh.zmax, levels)})
    m["slabs"] = slabs

    cols = []
    for c in f.by_type("IfcColumn"):
        mesh = shape_of(c, st, shift)
        if mesh is None:
            m["skipped_no_geometry"]["IfcColumn"] += 1
            continue
        fp = mesh.footprint()
        if fp.is_empty:
            continue
        cols.append({"id": c.id(), "centre": np.asarray(fp.centroid.coords[0]), "area": fp.area,
                     "zmin": mesh.zmin, "zmax": mesh.zmax, "storey": storey_index(mesh.zmin, levels)})
    m["columns"] = cols

    beams = []
    for b in f.by_type("IfcBeam"):
        mesh = shape_of(b, st, shift)
        ax = axis_of(mesh.footprint()) if mesh is not None else None
        if ax is None:
            m["skipped_no_geometry"]["IfcBeam"] += 1
            continue
        p0, p1, length, thick, rectness = ax
        beams.append({"id": b.id(), "p0": p0, "p1": p1, "length": length, "thickness": thick,
                      "zmin": mesh.zmin, "zmax": mesh.zmax, "storey": storey_index(mesh.zmin, levels)})
    m["beams"] = beams

    stairs = []
    for s in f.by_type("IfcStair"):
        parts = [p for rel in (s.IsDecomposedBy or []) for p in rel.RelatedObjects]
        mesh = merge_meshes([shape_of(p, st, shift) for p in parts] + [shape_of(s, st, shift)])
        if mesh is None:
            m["skipped_no_geometry"]["IfcStair"] += 1
            continue
        fp = mesh.footprint()
        stairs.append({"id": s.id(), "fp": fp, "zmin": mesh.zmin, "zmax": mesh.zmax,
                       "storey": storey_index(mesh.zmin, levels)})
    m["stairs"] = stairs

    m["counts_other"] = {k: len(f.by_type(k)) for k in ("IfcCurtainWall", "IfcRailing", "IfcRoof", "IfcCovering")}
    m["skipped_no_geometry"] = dict(m["skipped_no_geometry"])
    return m


# --- matching helpers -----------------------------------------------------------------------
def prf(tp_pred, n_pred, tp_true, n_true):
    p = tp_pred / n_pred if n_pred else None
    r = tp_true / n_true if n_true else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if (p is not None and r is not None) else None)
    return {"precision": p, "recall": r, "f1": f1}


def stats(vals):
    a = np.asarray([v for v in vals if v is not None], dtype=float)
    if len(a) == 0:
        return {"n": 0}
    return {"n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
            "p90_abs": float(np.percentile(np.abs(a), 90)), "mean_abs": float(np.abs(a).mean()),
            "values": [round(float(x), 4) for x in a]}  # kept so that buildings can be pooled


def axis_pair(t, p, max_angle=WALL_MAX_ANGLE, max_dist=WALL_MAX_DIST, min_overlap=WALL_MIN_OVERLAP):
    """Return (overlap_len, mean_dist, (s0, s1) overlap interval on the true axis, (q0, q1) on the predicted) or None."""
    ut = (t["p1"] - t["p0"]) / t["length"]
    up = (p["p1"] - p["p0"]) / p["length"]
    ang = math.degrees(math.acos(min(1.0, abs(float(ut @ up)))))
    if ang > max_angle:
        return None
    a = float((p["p0"] - t["p0"]) @ ut)
    b = float((p["p1"] - t["p0"]) @ ut)
    lo, hi = max(0.0, min(a, b)), min(t["length"], max(a, b))
    ov = hi - lo
    if ov <= 0 or ov < min_overlap * min(t["length"], p["length"]):
        return None
    nrm = np.array([-ut[1], ut[0]])
    # points of the predicted axis at the ends of the overlap
    da, db = float((p["p0"] - t["p0"]) @ nrm), float((p["p1"] - t["p0"]) @ nrm)

    def d_at(s):
        if abs(b - a) < 1e-9:
            return da
        return da + (db - da) * (s - a) / (b - a)

    signed = (d_at(lo) + d_at(hi)) / 2
    dist = (abs(d_at(lo)) + abs(d_at(hi))) / 2
    if dist > max_dist:
        return None
    return ov, dist, signed, (lo, hi), (min(a, b), max(a, b))


def _band(w):
    if "band" not in w:
        w["band"] = w["fp"].buffer(WALL_MAX_DIST)
    return w["band"]


def band_share(t, p):
    """Irregular walls: share of the smaller footprint lying within WALL_MAX_DIST of the other
    footprint; returns it when >= WALL_MIN_OVERLAP, else None."""
    if not _band(t).intersects(p["fp"]):
        return None
    small, big = (p, t) if p["fp"].area <= t["fp"].area else (t, p)
    sh = small["fp"].intersection(_band(big)).area / max(small["fp"].area, 1e-12)
    return sh if sh >= WALL_MIN_OVERLAP else None


def covered_share(w, others):
    """Share of w's footprint within WALL_MAX_DIST of the union of the others' footprints."""
    band = unary_union([o["fp"] for o in others]).buffer(WALL_MAX_DIST)
    return min(1.0, w["fp"].intersection(band).area / max(w["fp"].area, 1e-12))


def interval_union_len(iv):
    iv = sorted(iv)
    tot, cur = 0.0, None
    for lo, hi in iv:
        if cur is None or lo > cur[1]:
            if cur:
                tot += cur[1] - cur[0]
            cur = [lo, hi]
        else:
            cur[1] = max(cur[1], hi)
    if cur:
        tot += cur[1] - cur[0]
    return tot


def greedy(pairs):
    """pairs: list of (score, i_true, j_pred, payload), higher score first -> one-to-one list."""
    used_t, used_p, out = set(), set(), []
    for s, i, j, pl in sorted(pairs, key=lambda x: -x[0]):
        if i in used_t or j in used_p:
            continue
        used_t.add(i)
        used_p.add(j)
        out.append((i, j, pl))
    return out


# --- scoring --------------------------------------------------------------------------------
def score_walls(T, P):
    Tw = [w for w in T["walls"]]
    Pw = [w for w in P["walls"]]
    care = [w["height"] >= WALL_MIN_H and w["length"] >= WALL_MIN_LEN for w in Tw]
    for i, w in enumerate(Tw):
        for k, o in enumerate(Tw):
            if k != i and care[i] and o["storey"] == w["storey"] and o["fp"].area > w["fp"].area                     and o["fp"].intersects(w["fp"])                     and o["fp"].intersection(w["fp"]).area >= WALL_CONTAINED * w["fp"].area:
                care[i] = False
                break
    cand = []  # (i, j, overlap, dist, signed, iv_true, iv_pred)
    for i, t in enumerate(Tw):
        for j, p in enumerate(Pw):
            if t["storey"] != p["storey"]:
                continue
            zov = min(t["zmax"], p["zmax"]) - max(t["zmin"], p["zmin"])
            if zov < WALL_MIN_OVERLAP * min(t["height"], p["height"]):
                continue
            if t["irregular"] or p["irregular"]:
                sh = band_share(t, p)
                if sh is not None:
                    cand.append((i, j, sh * min(t["length"], p["length"]), None, None, None, None))
                continue
            r = axis_pair(t, p)
            if r:
                ov, dist, signed, ivt, ivp = r
                cand.append((i, j, ov, dist, signed, ivt, ivp))
    by_t, by_p = defaultdict(list), defaultdict(list)
    for c in cand:
        by_t[c[0]].append(c)
        by_p[c[1]].append(c)
    n_true = sum(care)
    found = sum(1 for i in range(len(Tw)) if care[i] and by_t[i])
    # predicted: correct if it matches a cared-for wall; ignored if it matches only don't-care walls
    correct, ignored, false = 0, 0, 0
    pred_status = []
    for j in range(len(Pw)):
        cs = by_p[j]
        if any(care[c[0]] for c in cs):
            correct += 1
            pred_status.append("matched")
        elif cs:
            ignored += 1
            pred_status.append("ignored")
        else:
            false += 1
            pred_status.append("false")
    n_pred_eval = len(Pw) - ignored
    def gain(ivs):
        return interval_union_len(ivs) - max(hi - lo for lo, hi in ivs) if len(ivs) >= 2 else 0.0

    split = sum(1 for i in range(len(Tw)) if care[i]
                and gain([c[5] for c in by_t[i] if c[5] is not None]) >= SPLIT_MIN_GAIN)
    merged = 0
    for j in range(len(Pw)):
        ivs = []
        for c in by_p[j]:
            if care[c[0]] and c[5] is not None:
                r = axis_pair(Pw[j], Tw[c[0]], 90.0, 1e9, 0.0)
                if r:
                    ivs.append(r[3])
        if gain(ivs) >= SPLIT_MIN_GAIN:
            merged += 1
    # length metrics
    true_len = sum(Tw[i]["length"] for i in range(len(Tw)) if care[i])
    cov_t = 0.0
    for i in range(len(Tw)):
        if not care[i]:
            continue
        ivs = [c[5] for c in by_t[i] if c[5] is not None]
        if ivs:
            cov_t += interval_union_len(ivs)
        elif by_t[i]:  # irregular: covered share of the footprint
            cov_t += Tw[i]["length"] * covered_share(Tw[i], [Pw[c[1]] for c in by_t[i]])
    pred_len = sum(Pw[j]["length"] for j in range(len(Pw)) if pred_status[j] != "ignored")
    cov_p = 0.0
    for j in range(len(Pw)):
        if pred_status[j] != "matched":
            continue
        ivs = []
        for c in by_p[j]:
            if not care[c[0]]:
                continue
            if c[6] is None:
                ivs = None
                break
            r = axis_pair(Pw[j], Tw[c[0]], 90.0, 1e9, 0.0)
            if r:
                ivs.append(r[3])  # overlap interval on the predicted axis
        if ivs is None:
            cov_p += Pw[j]["length"] * covered_share(Pw[j], [Tw[c[0]] for c in by_p[j] if care[c[0]]])
        else:
            cov_p += interval_union_len(ivs) if ivs else 0.0
    one = greedy([(c[2], c[0], c[1], c) for c in cand if care[c[0]]])
    offs = [pl[3] for _, _, pl in one if pl[3] is not None]
    signed = [pl[4] for _, _, pl in one if pl[4] is not None]
    dthk = [Pw[j]["thickness"] - Tw[i]["thickness"] for i, j, pl in one if pl[3] is not None]
    true_status = ["dontcare" if not care[i] else ("matched" if by_t[i] else "missed") for i in range(len(Tw))]
    res = {
        "n_true": n_true, "n_true_dontcare": len(Tw) - n_true, "n_pred": len(Pw), "n_pred_ignored": ignored,
        "n_true_irregular": sum(1 for i, w in enumerate(Tw) if care[i] and w["irregular"]),
        "n_pred_irregular": sum(1 for w in Pw if w["irregular"]),
        "found": found, "correct": correct, "false": false,
        "count": prf(correct, n_pred_eval, found, n_true),
        "length": prf(cov_p, pred_len, cov_t, true_len),
        "true_length_m": true_len, "pred_length_m": pred_len,
        "n_split_true": split, "n_merged_pred": merged,
        "axis_offset_m": stats(offs), "axis_offset_signed_m": stats(signed),
        "thickness_error_m": stats(dthk),
    }
    pairs = {(i, j) for i, j, _ in one}
    return res, true_status, pred_status, by_t, by_p, care, one


def score_openings(T, P, wall_by_t, wall_care, pred_wall_status):
    To, Po = T["openings"], P["openings"]
    tw_index = {w["id"]: i for i, w in enumerate(T["walls"])}
    pw_index = {w["id"]: j for j, w in enumerate(P["walls"])}
    wall_pairs = {(c[0], c[1]) for cs in wall_by_t.values() for c in cs}
    t_care = [wall_care[tw_index[o["host"]]] for o in To]
    cand = []
    for i, t in enumerate(To):
        ti = tw_index[t["host"]]
        for j, p in enumerate(Po):
            if (ti, pw_index[p["host"]]) not in wall_pairs:
                continue
            d = float(np.linalg.norm(t["centre"] - p["centre"]))
            if d <= OPENING_MAX_DIST:
                cand.append((-d, i, j, d))
    one = greedy(cand)
    matched_t = {i: (j, d) for i, j, d in one}
    matched_p = {j: i for i, j, d in one}
    # a predicted opening is ignored (neither correct nor false) when it is matched to an opening
    # of a don't-care true wall, or when its host wall matches only don't-care walls
    p_ign = [(j in matched_p and not t_care[matched_p[j]]) or
             (j not in matched_p and pred_wall_status[pw_index[p["host"]]] == "ignored")
             for j, p in enumerate(Po)]
    res = {"confusion_true_vs_pred": {}, "n_pred_ignored": int(sum(p_ign))}
    for typ in ("door", "window"):
        nt = sum(1 for i, o in enumerate(To) if o["type"] == typ and t_care[i])
        npred = sum(1 for j, o in enumerate(Po) if o["type"] == typ and not p_ign[j])
        tp = [(i, j, d) for i, j, d in one if To[i]["type"] == typ and Po[j]["type"] == typ and t_care[i]]
        r = prf(len(tp), npred, len(tp), nt)
        r.update({"n_true": nt, "n_pred": npred, "tp": len(tp),
                  "position_error_m": stats([d for _, _, d in tp]),
                  "width_error_m": stats([Po[j]["width"] - To[i]["width"] for i, j, _ in tp]),
                  "height_error_m": stats([Po[j]["height"] - To[i]["height"] for i, j, _ in tp]),
                  "sill_error_m": stats([Po[j]["sill"] - To[i]["sill"] for i, j, _ in tp])})
        res[typ] = r
    for tt in ("door", "window"):
        for pt in ("door", "window"):
            res["confusion_true_vs_pred"][f"{tt}->{pt}"] = sum(
                1 for i, j, _ in one if To[i]["type"] == tt and Po[j]["type"] == pt and t_care[i])
    nt_all = sum(t_care)
    n_ok = sum(1 for i, _, _ in one if t_care[i])
    res["any_type"] = prf(n_ok, len(Po) - sum(p_ign), n_ok, nt_all)
    # diagnostic: recall among true openings whose host wall was found (separates opening
    # detection from wall detection)
    found_host = [t_care[i] and bool(wall_by_t.get(tw_index[o["host"]])) for i, o in enumerate(To)]
    for typ in ("door", "window"):
        n_h = sum(1 for i, o in enumerate(To) if o["type"] == typ and found_host[i])
        res[typ]["n_true_host_found"] = n_h
        res[typ]["recall_given_host_found"] = (res[typ]["tp"] / n_h) if n_h else None
    res["n_true_dontcare_host"] = len(To) - nt_all
    t_status = ["dontcare" if not t_care[i] else ("matched" if i in matched_t else "missed") for i in range(len(To))]
    p_status = ["ignored" if p_ign[j] else ("matched" if j in matched_p else "false") for j in range(len(Po))]
    return res, t_status, p_status


def score_points(T, P, key, max_dist):
    cand = []
    for i, t in enumerate(T[key]):
        for j, p in enumerate(P[key]):
            if t["storey"] != p["storey"]:
                continue
            d = float(np.linalg.norm(t["centre"] - p["centre"]))
            if d <= max_dist:
                cand.append((-d, i, j, d))
    one = greedy(cand)
    r = prf(len(one), len(P[key]), len(one), len(T[key]))
    r.update({"n_true": len(T[key]), "n_pred": len(P[key]), "tp": len(one),
              "position_error_m": stats([d for _, _, d in one])})
    return r


def score_beams(T, P):
    cand = []
    for i, t in enumerate(T["beams"]):
        for j, p in enumerate(P["beams"]):
            if t["storey"] != p["storey"] or abs(t["zmax"] - p["zmax"]) > BEAM_MAX_DZ:
                continue
            a = axis_pair(t, p)
            if a:
                cand.append((a[0], i, j, a))
    one = greedy(cand)
    r = prf(len(one), len(P["beams"]), len(one), len(T["beams"]))
    # many-to-many: a beam may be modelled as several pieces (or several beams as one); score by length
    tb, pb = T["beams"], P["beams"]
    iv_t, iv_p = {i: [] for i in range(len(tb))}, {j: [] for j in range(len(pb))}
    for _, i, j, a in cand:
        iv_t[i].append(a[3])
        b = axis_pair(pb[j], tb[i], min_overlap=0.0, max_dist=2 * WALL_MAX_DIST)
        if b:
            iv_p[j].append(b[3])
    len_t, len_p = sum(t["length"] for t in tb), sum(p["length"] for p in pb)
    cov_t = sum(interval_union_len(v) for v in iv_t.values() if v)
    cov_p = sum(min(pb[j]["length"], interval_union_len(v)) for j, v in iv_p.items() if v)
    found, correct = sum(1 for v in iv_t.values() if v), sum(1 for v in iv_p.values() if v)
    r.update({"found": found, "correct": correct, "count_any": prf(correct, len(pb), found, len(tb)),
              "length": prf(cov_p, len_p, cov_t, len_t), "true_length_m": len_t, "pred_length_m": len_p,
              "covered_true_length_m": cov_t, "covered_pred_length_m": cov_p})
    r.update({"n_true": len(T["beams"]), "n_pred": len(P["beams"]), "tp": len(one),
              "axis_offset_m": stats([pl[1] for _, _, pl in one]),
              "top_error_m": stats([P["beams"][j]["zmax"] - T["beams"][i]["zmax"] for i, j, _ in one]),
              "depth_error_m": stats([(P["beams"][j]["zmax"] - P["beams"][j]["zmin"]) -
                                      (T["beams"][i]["zmax"] - T["beams"][i]["zmin"]) for i, j, _ in one])})
    return r


def score_stairs(T, P):
    cand = []
    for i, t in enumerate(T["stairs"]):
        for j, p in enumerate(P["stairs"]):
            if t["storey"] != p["storey"] or not t["fp"].intersects(p["fp"]):
                continue
            inter = t["fp"].intersection(p["fp"]).area
            if inter >= STAIR_MIN_OVERLAP * min(t["fp"].area, p["fp"].area) and inter > 0:
                cand.append((inter, i, j, inter / t["fp"].union(p["fp"]).area))
    one = greedy(cand)
    r = prf(len(one), len(P["stairs"]), len(one), len(T["stairs"]))
    r.update({"n_true": len(T["stairs"]), "n_pred": len(P["stairs"]), "tp": len(one),
              "footprint_iou": stats([iou for _, _, iou in one])})
    return r


def score_slabs(T, P):
    cand = []
    for i, t in enumerate(T["slabs"]):
        for j, p in enumerate(P["slabs"]):
            if t["storey"] != p["storey"] or not t["fp"].intersects(p["fp"]):
                continue
            iou = t["fp"].intersection(p["fp"]).area / t["fp"].union(p["fp"]).area
            if iou >= SLAB_MIN_IOU:
                cand.append((iou, i, j, iou))
    one = greedy(cand)
    care = [t["fp"].area >= SLAB_SCORE_AREA for t in T["slabs"]]
    one = [(i, j, x) for i, j, x in one if care[i]] + [(i, j, None) for i, j, x in one if not care[i]]
    ign = sum(1 for i, j, x in one if x is None)
    one = [q for q in one if q[2] is not None]
    nt = sum(care)
    r = prf(len(one), len(P["slabs"]) - ign, len(one), nt)
    uni = {}
    a_t = a_p = a_i = 0.0  # floor area per storey: union of all slabs of the storey, both models
    for k in sorted({t["storey"] for t in T["slabs"]} | {p["storey"] for p in P["slabs"]}):
        ut = unary_union([t["fp"] for t in T["slabs"] if t["storey"] == k] or [Polygon()])
        up = unary_union([p["fp"] for p in P["slabs"] if p["storey"] == k] or [Polygon()])
        inter = ut.intersection(up).area if not (ut.is_empty or up.is_empty) else 0.0
        a_t, a_p, a_i = a_t + ut.area, a_p + up.area, a_i + inter
        if not ut.is_empty:
            uni[k] = round(inter / ut.union(up).area, 4)
    r.update({"n_true": nt, "n_true_dontcare": len(T["slabs"]) - nt, "n_pred": len(P["slabs"]) - ign,
              "n_pred_ignored": ign, "tp": len(one), "storey_union_iou": uni,
              "area": prf(a_i, a_p, a_i, a_t), "true_area_m2": a_t, "pred_area_m2": a_p, "common_area_m2": a_i,
              "footprint_iou": stats([iou for _, _, iou in one]),
              "top_error_m": stats([P["slabs"][j]["top"] - T["slabs"][i]["top"] for i, j, _ in one]),
              "thickness_error_m": stats([P["slabs"][j]["thickness"] - T["slabs"][i]["thickness"]
                                          for i, j, _ in one])})
    return r


def floor_levels(M):
    lv = {}
    for s in M["slabs"]:
        k = s["storey"]
        if k not in lv or s["fp"].area > lv[k][1]:
            lv[k] = (s["top"], s["fp"].area)
    return {k: v[0] for k, v in lv.items()}


def score_storeys(T, P):
    te, pe = T["storey_elevations"], P["storey_elevations"]
    lt, lp = floor_levels(T), floor_levels(P)
    err = {k: lp[k] - lt[k] for k in lt if k in lp and abs(lp[k] - lt[k]) <= STOREY_MATCH}
    return {"n_true": len(te), "n_pred": len(pe), "matched": len(err),
            "true_elevations_m": te, "pred_elevations_m": pe,
            "true_floor_levels_m": {k: round(v, 4) for k, v in sorted(lt.items())},
            "pred_floor_levels_m": {k: round(v, 4) for k, v in sorted(lp.items())},
            "elevation_error_mm": [round(1000 * d, 1) for _, d in sorted(err.items())],
            "elevation_error_m": stats(list(err.values()))}


def score(true_path, pred_path, shift=(0.0, 0.0, 0.0)):
    T = read_model(true_path)
    P = read_model(pred_path, levels=T["storey_elevations"], shift=shift)
    walls, t_ws, p_ws, by_t, by_p, care, one = score_walls(T, P)
    openings, t_os, p_os = score_openings(T, P, by_t, care, p_ws)
    one_t = {i: P["walls"][j]["id"] for i, j, _ in one}
    out = {
        "true_ifc": true_path, "pred_ifc": pred_path, "shift_applied": list(shift),
        "thresholds": THRESHOLDS,
        "storeys": score_storeys(T, P),
        "slabs": score_slabs(T, P),
        "walls": walls,
        "openings": openings,
        "columns": score_points(T, P, "columns", COLUMN_MAX_DIST),
        "beams": score_beams(T, P),
        "stairs": score_stairs(T, P),
        "other_counts": {"true": T["counts_other"], "pred": P["counts_other"]},
        "skipped_no_geometry": {"true": T["skipped_no_geometry"], "pred": P["skipped_no_geometry"]},
    }
    # per-element status for figures
    el = {"true_walls": [], "pred_walls": [], "true_openings": [], "pred_openings": []}
    for i, (w, s) in enumerate(zip(T["walls"], t_ws)):
        el["true_walls"].append({"id": w["id"], "storey": w["storey"], "status": s,
                                 "cands": [P["walls"][c[1]]["id"] for c in by_t[i]], "pair": one_t.get(i),
                                 "p0": w["p0"].tolist(), "p1": w["p1"].tolist(), "thickness": w["thickness"],
                                 "irregular": w["irregular"], "fp": _poly_coords(w["fp"])})
    for w, s in zip(P["walls"], p_ws):
        el["pred_walls"].append({"id": w["id"], "storey": w["storey"], "status": s,
                                 "p0": w["p0"].tolist(), "p1": w["p1"].tolist(), "thickness": w["thickness"],
                                 "irregular": w["irregular"], "fp": _poly_coords(w["fp"])})
    for o, s in zip(T["openings"], t_os):
        el["true_openings"].append({"id": o["id"], "storey": o["storey"], "type": o["type"], "status": s,
                                    "centre": o["centre"].tolist(), "a": o["a"].tolist(), "b": o["b"].tolist(),
                                    "width": o["width"]})
    for o, s in zip(P["openings"], p_os):
        el["pred_openings"].append({"id": o["id"], "storey": o["storey"], "type": o["type"], "status": s,
                                    "centre": o["centre"].tolist(), "a": o["a"].tolist(), "b": o["b"].tolist(),
                                    "width": o["width"]})
    out["elements"] = el
    return out


def _poly_coords(g):
    if g.is_empty:
        return []
    geoms = getattr(g, "geoms", [g])
    return [np.round(np.asarray(p.exterior.coords), 4).tolist() for p in geoms if hasattr(p, "exterior")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("true_ifc")
    ap.add_argument("pred_ifc")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--shift", nargs=3, type=float, default=(0.0, 0.0, 0.0), metavar=("DX", "DY", "DZ"))
    a = ap.parse_args(argv)
    res = score(a.true_ifc, a.pred_ifc, tuple(a.shift))
    with open(a.output, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    w, o = res["walls"], res["openings"]
    print(f"storeys {res['storeys']['matched']}/{res['storeys']['n_true']} (pred {res['storeys']['n_pred']}); "
          f"slabs F1 {res['slabs']['f1']}; walls F1 count {w['count']['f1']} length {w['length']['f1']}; "
          f"doors F1 {o['door']['f1']} windows F1 {o['window']['f1']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
