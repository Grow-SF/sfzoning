"""What kind of placement a `data/warp/<series>/<sheet>/` folder holds, as its `transform.json` says (the format only:
no reading of pages or placements beyond that one key).

A series placed by the stitch (`place.stage`, stage `warp-<series>` of a switched series) writes `"placement":
STITCHED` into each sheet's `transform.json` (`place.compose.KIND`, kept equal by a test); its `correction.npz` is a
dense grid of the composite placement, not the warp's own fit of that sheet. Measurements that read today's per-sheet
warp as the truth or as the warp's own behaviour (the reference's allowances and stretch) must not read such a
folder: `refuse_stitched` says so by name.
"""
import json
from pathlib import Path

STITCHED = "stitch and whole warp"


def placement_of(folder: Path) -> str | None:
    """the `placement` key of the folder's transform.json (None when it has none, or there is no transform.json)"""
    f = Path(folder) / "transform.json"
    if not f.is_file():
        return None
    return json.loads(f.read_text()).get("placement")


def refuse_stitched(folder: Path, what: str) -> None:
    """ValueError naming the folder when its transform.json is a stitched placement (STITCHED): `what` names the
    measurement that cannot read it"""
    if placement_of(folder) == STITCHED:
        raise ValueError(f"{folder}: a stitched placement (transform.json placement {STITCHED!r}), not the sheet "
                         f"warp's own fit of this sheet; {what} reads only per-sheet warps")
