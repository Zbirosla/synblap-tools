# synblap-tools

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24679614.svg)](https://doi.org/10.5281/zenodo.24679614)

Tools for **SYNBLAP-1k**, a dataset of 1,005 synthetic IFC building models with element-labelled terrestrial laser
scans:

| Script | What it does | Needs |
|---|---|---|
| `synblap_reader.py` | loads a building as arrays of coordinates, classes and instances and resolves instances to IFC GlobalIds | numpy, laspy[lazrs] |
| `synblap_check.py` | verifies a building from its released files: instance-table hash, class and instance ids, point counts, GlobalIds | numpy, laspy[lazrs] |
| `match_ifc.py` | scores an IFC model, e.g. the output of a scan-to-BIM method, against the true model of a building, element by element | numpy, shapely, ifcopenshell |
| `test_match_ifc.py` | self-tests of the scorer (identity and shifted copies) | as `match_ifc.py` |

Dataset: [10.5281/zenodo.24680409](https://doi.org/10.5281/zenodo.24680409) (CC BY-NC 4.0). The tools are MIT-licensed.

## Install

```bash
pip install -r requirements.txt
```

Python 3.10 or newer. The reader and the checker need only `numpy` and `laspy[lazrs]`. `ifcopenshell` and `shapely`
are needed only for the scorer.

## Data layout

Each building is a folder `seed_<s>/`:

```
seed_<s>/
  generated_IFC_house/random_building.ifc        IFC4 model (ground truth)
  generated_IFC_house/*.json, *.txt              generation and scan metadata
  output/random_building_labelled.laz            LAS 1.4 scan; extra dimensions class_id, instance_id, scan_id
  output/point_labels_legend.csv                 class ids, names, colours
  output/point_instances.csv                     instance id -> IFC GlobalId, IFC class, storey, class, point count
  output/point_labels_summary.json               labelling statistics
  output/scanners/                               station positions
```

The model and the scan share one coordinate frame, in metres.

> **Do not train on colour or classification.** The RGB colour of each point is the colour of its class, and the
> LAS classification field holds the class code. Both exist for viewing only. A model given either as input reads
> its own labels. The coordinates and the station id (`scan_id`) are the only measured attributes.

## Reader

```python
from synblap_reader import Building

b = Building("seed_10000")
xyz, cls, inst = b.points()      # (n, 3) float64, (n,) uint8 class id, (n,) uint32 instance id
gid = b.global_ids(inst)         # (n,) IFC GlobalId of each point ('' if none)
b.legend                         # class id -> name
b.instances                      # instance id -> GlobalId, IFC class, class id, storey, n_points, ...
b.ifc_path                       # path of the IFC4 model
```

```bash
python synblap_reader.py seed_10000        # short summary
```

## Consistency checker

```bash
python synblap_check.py seed_10000 seed_10001 ...      # exit code 0 when every building passes
```

## Scoring scan-to-BIM output

Write your method's IFC in the coordinate frame of the scan (the frame of the LAZ file), then:

```bash
python match_ifc.py seed_10000/generated_IFC_house/random_building.ifc my_output.ifc -o result.json
```

The scorer matches storeys, slabs (and floor area), walls, doors, windows, columns, beams and stairs by geometry
alone, with fixed tolerances. Names, GlobalIds and IFC types are not used for matching. For walls the tolerances are
an angle of 10° and 0.30 m between the axes. It reports precision, recall and F1 per class (walls also by length) and
the geometric errors of matched elements: axis offset, thickness, opening position and size, storey level. The rules
and thresholds are documented in the header of `match_ifc.py`.

Self-test on released buildings (writes `tests/*.json`):

```bash
python test_match_ifc.py <folder with seed_<s>/ folders> 10200 10440 10881
```

A model scored against itself gives F1 = 1 for every class. A copy shifted by 0.10 m still matches, with the axis
offset equal to the shift, and a copy shifted by 0.40 m loses the matches of walls across the shift.

## Citation

If you use the dataset or the tools, please cite the article (see `CITATION.cff`), the dataset ([10.5281/zenodo.24680409](https://doi.org/10.5281/zenodo.24680409)) and the tools
(DOI [10.5281/zenodo.24679614](https://doi.org/10.5281/zenodo.24679614), all versions).

## Licence

Code: MIT (see `LICENSE`). Data: CC BY-NC 4.0, as stated in the dataset record.
