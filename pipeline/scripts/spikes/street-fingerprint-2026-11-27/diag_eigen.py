"""SPIKE debugging: from the same placement (today's, as scale/turn/shift, then the trimmed crossing fit), compare
step 3's matches with the outward matching's (locate.grow): how many pairs differ, each one's final centre against
today's, and how strongly the differing pairs agree with the rest."""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import eigen  # noqa: E402
import calibrate  # noqa: E402
import geom  # noqa: E402
import locate as loc  # noqa: E402
import place_sheet  # noqa: E402
import seeded  # noqa: E402
import vote as oldvote  # noqa: E402
from sfzmaps import config  # noqa: E402
from sfzmaps.transform import GCP, SheetTransform  # noqa: E402

city = sheetdata.city()
nums = place_sheet.training_numbers()
nb = len(nums["table"]["bands"]) - 1
cvec = oldvote.cells_vec_from_table(nums["table"], nb)
tree = cKDTree(city["xy"])
for sid in sys.argv[1:] or sheetdata.SHEETS:
    sc = sheetdata.scan(sid)
    scan = sc["xy"]
    truth_pl, _, home = sheetdata.truth(sid, sc["h"], sc["w"])
    centre = np.array([[sc["w"] / 2, -sc["h"] / 2]])
    pl = seeded.tricp(scan, truth_pl, city["xy"], tree, 1 - nums["extra"])[0]
    page = scan * [1, -1]

    def final(pairs):
        g = [GCP(float(page[i, 0]), float(page[i, 1]), float(city["xy"][a, 0]), float(city["xy"][a, 1]), "auto")
             for i, a in pairs]
        return math.dist(SheetTransform(g, config.TPS_SMOOTHING).to_world(centre * [1, -1])[0], home)
    res = eigen.match(scan, pl, city["xy"], tree, cvec)
    out = {}
    for name, bi in (("old band 2", 2), ("largest band", nb)):
        g = loc.grow(scan, pl, city["xy"], city["status"], calibrate.cells_from_table(nums["table"], bi),
                     nums["extra"], k=place_sheet.RING_K, code_centre=geom.apply(*pl, centre)[0])
        out[name] = {(i, p) for i, p in enumerate(g["partner"]) if p is not None}
    ge = out["old band 2"]
    ee = set(res["pairs"])
    print(f"{sid:44s} fit {math.dist(geom.apply(*pl, centre)[0], home):5.1f} ft | outward matching "
          f"{len(ge)} pairs -> {final(ge):5.1f} ft (largest band: {len(out['largest band'])} -> "
          f"{final(out['largest band']):5.1f} ft) | eigenvector {len(ee)} pairs -> {final(ee):5.1f} ft | shared "
          f"{len(ge & ee)}, only eigenvector {len(ee - ge)}, only outward {len(ge - ee)} | shared pairs alone -> "
          f"{final(ge & ee):5.1f} ft", flush=True)
