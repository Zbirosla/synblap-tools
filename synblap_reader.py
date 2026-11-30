"""Reader for one SYNBLAP-1k building folder (seed_<s>/).  Requires numpy and laspy[lazrs].

    from synblap_reader import Building
    b = Building("seed_10000")
    xyz, cls, inst = b.points()                 # (n, 3) float64, (n,) uint8 class id, (n,) uint32 instance id
    gid = b.global_ids(inst)                    # (n,) IFC GlobalId per point ('' for no instance)
    b.legend                                    # class id -> name
    b.instances                                 # instance id -> dict(global_id, ifc_class, class_id, storey, n_points ...)
    b.ifc_path                                  # the IFC4 model

    python synblap_reader.py <seed folder>      # prints a short summary
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np


class Building:
    def __init__(self, folder: str):
        self.folder = os.path.abspath(folder)
        self.gen = os.path.join(self.folder, "generated_IFC_house")
        self.out = os.path.join(self.folder, "output")
        self.ifc_path = os.path.join(self.gen, "random_building.ifc")
        self.laz_path = os.path.join(self.out, "random_building_labelled.laz")
        with open(os.path.join(self.out, "point_labels_legend.csv"), encoding="utf-8", newline="") as fh:
            self.legend = {int(r["class_id"]): r["class_name"] for r in csv.DictReader(fh)}
        with open(os.path.join(self.out, "point_instances.csv"), encoding="utf-8", newline="") as fh:
            self.instances = {int(r["instance_id"]): r for r in csv.DictReader(fh)}

    def json(self, name: str) -> dict:
        """One of the metadata files: phaseB_summary, scan_metadata, generation_metadata, floor_output,
        bounding_boxes (generated_IFC_house/) or point_labels_summary (output/)."""
        for d in (self.gen, self.out):
            p = os.path.join(d, name if name.endswith(".json") else name + ".json")
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as fh:
                    return json.load(fh)
        raise FileNotFoundError(name)

    def points(self, every: int = 1):
        """Coordinates, class ids and instance ids of the labelled cloud (every n-th point)."""
        import laspy
        las = laspy.read(self.laz_path)
        sl = slice(None, None, max(1, int(every)))
        xyz = np.c_[np.asarray(las.x)[sl], np.asarray(las.y)[sl], np.asarray(las.z)[sl]]
        return xyz, np.asarray(las.class_id)[sl], np.asarray(las.instance_id)[sl]

    def global_ids(self, inst) -> np.ndarray:
        """IFC GlobalId for each instance id ('' for instance 0 = no element)."""
        table = {k: v["global_id"] for k, v in self.instances.items()}
        ids = np.unique(inst)
        lut = {int(i): table.get(int(i), "") for i in ids}
        return np.array([lut[int(i)] for i in inst], dtype=object)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    b = Building(argv[0])
    s = b.json("point_labels_summary")
    print(f"{os.path.basename(b.folder)}: {s.get('n_points'):,} points, {len(b.instances)} instances, "
          f"{len(b.legend)} classes, IFC: {os.path.basename(b.ifc_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
