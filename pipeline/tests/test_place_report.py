"""The placement report (issue #69 plan, Task 4): its plain-worded table, missing values shown as such, and the
hand-mark check of a placement, which is independent of THE SCORE."""
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from sfzmaps import config
from sfzmaps.place import inputs, report


class Affine:
    def __init__(self, A, t):
        self.A, self.t = np.asarray(A, float), np.asarray(t, float)

    def to_world(self, px):
        return np.asarray(px, float).reshape(-1, 2) @ self.A.T + self.t

    def to_page(self, w):
        return (np.asarray(w, float).reshape(-1, 2) - self.t) @ np.linalg.inv(self.A).T

    def ft_per_px(self, shape):
        return float(np.sqrt(abs(np.linalg.det(self.A))))


NORTH_UP_4FT = Affine([[4.0, 0.0], [0.0, -4.0]], [6_000_000.0, 2_100_000.0])


def _boundaries(median=1.0, measured_share=0.72):
    return {"units": 10, "states": {"measured": 7, "not printed": 2, "not observed": 1,
                                    "not observed (no width)": 0},
            "measured_share": measured_share,
            "offset_ft": {"n": 7, "median": median, "median_interval": [0.9, 1.1], "p90": 2.5,
                          "p90_interval": [None, None], "max": 19.4}}


def _rows():
    marks = {"all": {"n": 3, "median_px": 0.8, "max_px": 2.0, "median_ft": 3.2, "max_ft": 8.0},
             "both_good": {"n": 0, "median_px": None, "max_px": None, "median_ft": None, "max_ft": None},
             "marker_vs_marker": {"n": 3, "median_px": 1.1, "max_px": 6.5, "median_ft": 4.4, "max_ft": 26.0}}
    today = {"when": "after the warp", "boundaries": _boundaries(), "bend_ft": {"lines": 0, "median": None,
                                                                             "p90": None},
             "reads_in_blocks": {"reads": 0, "inside": 0, "share": None}, "marks": marks,
             "offsets_picture": "report/x.png"}
    fine = {"when": "the warp's line fit, run from the start", "boundaries": _boundaries(0.5, None),
            "bend_ft": {"lines": 4, "median": 1.45, "p90": 2.45},
            "reads_in_blocks": {"reads": 10, "inside": 9, "share": 0.9},
            "against_today": {"units": 7, "dropouts": 0, "dropout_share": None,
                              "paired_diff_ft": {"n": 7, "median": -0.3, "median_interval": [-0.4, -0.3]}},
            "distance_to_today_split_ft": {"printed": {"points": 5, "median": 2.0, "p90": 4.0},
                                           "blank": {"points": 0, "median": None, "p90": None}},
            "marks": marks, "offsets_picture": "report/y.png", "thin_half_width_px": 2.0}
    return {report.TODAY: today, report.FINE: fine}


def test_rows_are_plain_worded_and_show_missing_values():
    rows = _rows()
    today = report._row(report.TODAY, rows[report.TODAY])
    fine = report._row(report.FINE, rows[report.FINE])
    assert len(today) == len(fine) == len(report.HEADERS)
    assert today[4] == "(the reference)" and today[6] == "–" and today[5] == "no reads"
    assert today[2] == "1.0 [0.9 to 1.1] / 2.5 / 19.4"
    assert fine[4] == "-0.3 [-0.4 to -0.3], 0 of 7 (–%)"
    assert fine[6] == "2.0 (4.0)" and fine[7] == "–"
    assert fine[3] == "7 of 10"
    assert report._mark_row(report.FINE, rows[report.FINE])[2] == "no marked crossings"


def test_markdown_has_every_column_and_says_how_to_read_it():
    md = report.markdown("s", [{"sheet": "s-p01", "placements": _rows(), "notes": ["a note"],
                                "todays_thin_cut_px": None, "overlay_picture": "report/o.png",
                                "overlay_shows": ["today", "start + fine"]}])
    for h in report.HEADERS + report.MARK_HEADERS:
        assert h in md
    assert "How to read this" in md and "about 1 px" in md
    assert "before the warp" in md and "after the warp" in md
    assert "typical 1.1 px, 4.4 ft" in md and "Note: a note" in md
    assert "start + fine 2.00" in md and "today's warp –" in md
    assert "nan" not in md.lower().replace("nanny", "")


def test_placement_vs_marks_on_a_synthetic_crossing(monkeypatch, tmp_path):
    # two streets meeting at node 7 at page px (100, 200) under NORTH_UP_4FT; two markers mark the print 3 px east
    node_w = NORTH_UP_4FT.to_world(np.array([[100.0, 200.0]]))[0]
    streets = gpd.GeoDataFrame({"cnn": ["1", "2"], "streetname": ["A ST", "B ST"], "st_type": ["ST", "ST"],
                                "f_node_cnn": [7.0, 8.0], "t_node_cnn": [9.0, 7.0], "active": [True, True]},
                               geometry=[shapely.LineString([node_w, node_w + [400, 0]]),
                                         shapely.LineString([node_w + [0, 400], node_w])], crs=config.WORK_CRS)
    monkeypatch.setattr(inputs, "_streets", lambda: streets)
    path = config.INPUTS_DIR / "s" / "crossing_marks.csv"
    path.parent.mkdir(parents=True)
    pd.DataFrame({"sheet": ["s-p01", "s-p01", "s-p02"], "crossing": ["7", "7", "7"],
                  "street_a": ["A ST"] * 3, "street_b": ["B ST"] * 3, "marker": ["A", "B", "A"],
                  "px": [102.0, 104.0, 0.0], "py": [200.0, 200.0, 0.0],
                  "confidence": ["good", "unsure: lettering", "good"]}).to_csv(path, index=False)
    out = report.placement_vs_marks("s", "s-p01", NORTH_UP_4FT)
    assert out["crossings"] == 1
    assert out["all"]["median_px"] == pytest.approx(3.0) and out["all"]["median_ft"] == pytest.approx(12.0)
    assert out["both_good"]["n"] == 0                     # marker B was unsure
    assert out["marker_vs_marker"]["median_px"] == pytest.approx(2.0)
    shifted = Affine(NORTH_UP_4FT.A, NORTH_UP_4FT.t - [12.0, 0.0])     # the print's 3 px east: on the marks
    assert report.placement_vs_marks("s", "s-p01", shifted)["all"]["max_px"] == pytest.approx(0.0, abs=1e-6)
