import json

import numpy as np
import pandas as pd

from sfzmaps import config
from sfzmaps.zonereader import benchmark


def test_load_1921_answers_handles_ok_fix_unzoned_dropped_retired_and_stacks(tmp_path):
    d = tmp_path / "code-check-1921"
    (d / "answers").mkdir(parents=True)
    (d / "cases.json").write_text(json.dumps({"cases": [
        {"id": "c1", "stratum": "random", "code": "1R", "blklot": "0001001", "block": "0001"},
        {"id": "c2", "stratum": "random", "code": "2R", "blklot": "0002001", "blklots": ["0002001", "0002002"],
         "block": "0002"},
        {"id": "c3", "stratum": "disagree", "code": "C", "blklot": "0003001", "block": "0003"},
        {"id": "c4", "stratum": "random", "code": "1R", "blklot": "0004001", "block": "0004"},
    ]}))
    (d / "cases-retired.json").write_text(json.dumps({"cases": [
        {"id": "c_old", "stratum": "random", "code": "LI", "blklot": "0005001", "block": "0005"},
    ]}))
    (d / "answers" / "c1.json").write_text(json.dumps({"case": "c1", "answer": "ok"}))
    (d / "answers" / "c2.json").write_text(json.dumps({"case": "c2", "answer": "fix", "code": "C"}))
    (d / "answers" / "c3.json").write_text(json.dumps({"case": "c3", "answer": "unzoned"}))
    (d / "answers" / "c4.json").write_text(json.dumps({"case": "c4", "answer": "canttell"}))
    (d / "answers" / "c_old.json").write_text(json.dumps({"case": "c_old", "answer": "ok"}))

    df = benchmark.load_1921_answers(tmp_path)
    assert df.attrs["dropped"] == 1
    assert list(df["case"]) == ["c1", "c2", "c3", "c_old"]
    assert list(df["truth"]) == ["1R", "C", "2R", "LI"]
    assert df.loc[df["case"] == "c2", "blklots"].iloc[0] == ("0002001", "0002002")

    preds = {"0001001": "1R", "0002001": "C", "0002002": "C", "0003001": "1R"}  # c_old unmatched
    s = benchmark.score_answers(df, preds, series="1921", n_boot=200)
    assert s["right"] == 2 and s["n"] == 3 and s["unmatched"] == 1
    assert s["accuracy"] == round(2 / 3, 4)
    assert 0.0 <= s["block_boot95"][0] <= s["accuracy"] <= s["block_boot95"][1] <= 1.0


def test_load_1960_answers_and_weighted_scoring(tmp_path):
    d = tmp_path / "code-check-1960-lots"
    (d / "answers").mkdir(parents=True)
    (d / "cases.json").write_text(json.dumps({"cases": [
        {"id": "c1", "stratum": "disagree", "blklot": "0001001", "block": "0001", "pi": 0.5},
        {"id": "c2", "stratum": "disagree", "blklot": "0002001", "block": "0002", "pi": 0.1},
        {"id": "c3", "stratum": "random", "blklot": "0003001", "block": "0003", "pi": 0.01},
    ]}))
    (d / "answers" / "c1.json").write_text(json.dumps({"case": "c1", "answer": "pick", "code": "R-1"}))
    (d / "answers" / "c2.json").write_text(json.dumps({"case": "c2", "answer": "other", "code": "C 2"}))
    (d / "answers" / "c3.json").write_text(json.dumps({"case": "c3", "answer": "canttell", "code": ""}))

    df = benchmark.load_1960_answers(tmp_path)
    assert df.attrs["dropped"] == 1
    assert list(df["truth"]) == ["R-1", "C-2"]
    preds = {"0001001": "R-1", "0002001": "R-3"}  # weight 2 right, weight 10 wrong -> 2/12
    s = benchmark.score_answers(df, preds, weighted=True, series="1960", n_boot=200)
    assert s["right"] == 1 and s["n"] == 2
    assert s["weighted_accuracy"] == round(2.0 / 12.0, 4)


def test_checked_in_1921_and_1960_owner_answers_load_cleanly():
    from pathlib import Path
    inputs = Path(__file__).resolve().parents[1] / "inputs"
    a1921 = benchmark.load_1921_answers(inputs)
    assert len(a1921) == 661 and a1921.attrs["dropped"] == 10
    assert len(a1921[(a1921["page"] == "1921") & (a1921["stratum"] == "random")]) == 240
    a1960 = benchmark.load_1960_answers(inputs)
    assert len(a1960) == 296 and a1960.attrs["dropped"] == 3
    assert len(a1960[a1960["stratum"] == "random"]) == 74
    assert len(a1960[a1960["stratum"] == "disagree"]) == 222


def test_benchmark_table_scored_series_applies_corrections_scored_mask_and_scores_published(tmp_path, monkeypatch):
    import geopandas as gpd
    from shapely.geometry import box

    from sfzmaps.zonereader import paths

    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path / "zonereader")
    monkeypatch.setattr(paths, "TABLE_DIR", tmp_path / "table_inputs")
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "out")
    # Run with a non-2000 active SERIES to ensure force_table=True still reads April 2000 truth
    monkeypatch.setattr(paths, "SERIES", "1996-2000-zoning")

    paths.TABLE_DIR.mkdir(parents=True)
    # 0001002 is corrected from RH-2 -> RH-1 by verdict A; 0001003 is unscored (scored=False); 0001004 is a split code
    (paths.TABLE_DIR / "table-corrections.csv").write_text(
        "blklots,A,verdict\n0001002,RH-1,A\n"
    )
    lots2000 = paths.zonereader_dir(paths.SERIES_2000) / "lots"
    lots2000.mkdir(parents=True)
    df_table = pd.DataFrame({
        "blklot": ["0001001", "0001002", "0001003", "0001004"],
        "zoning": ["RH-1D", "RH-2", "P", "RH-1/RH-2"],
    })
    df_table.to_parquet(lots2000 / "table.parquet")
    np.savez_compressed(lots2000 / "lots.npz", scored=np.array([True, True, False, True]))

    # 1996-2000-zoning zone reader predicts RH-1(D) (matches RH-1D after canon_for_series) and RH-1 (matches corrected)
    s = "1996-2000-zoning"
    (paths.zonereader_dir(s) / "lots").mkdir(parents=True)
    df_table[["blklot"]].to_parquet(paths.zonereader_dir(s) / "lots" / "table.parquet")
    (paths.zonereader_dir(s) / "assemble" / "runs").mkdir(parents=True)
    np.savez_compressed(
        paths.zonereader_dir(s) / "assemble" / "runs" / "final.npz",
        names=np.array(["RH-1(D)", "RH-1", "M-1"]),
        pred=np.array([0, 1, 2, 0]),
    )
    # Published map gets 0001001 right and 0001002 wrong (still RH-2)
    pub_dir = config.OUT_DIR / s / "districts"
    pub_dir.mkdir(parents=True)
    gpd.GeoDataFrame(
        {"blklot": ["0001001", "0001002", "0001003"], "code": ["RH-1(D)", "RH-2", "P"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 0, 3, 1)],
        crs="EPSG:2227",
    ).to_file(pub_dir / "parcels.fgb", driver="FlatGeobuf")

    res = benchmark.benchmark_series(s)
    assert res["zonereader"]["april2000_table"] == {
        "wrong": 0, "unknown": 0, "n": 2, "unmatched": 0, "accuracy": 1.0, "assigned_precision": 1.0,
    }
    assert res["published"]["april2000_table"] == {
        "wrong": 1, "unknown": 0, "n": 2, "unmatched": 0, "accuracy": 0.5, "assigned_precision": 0.5,
    }


def test_benchmark_series_handles_unbuilt_zonereader_while_scoring_published(tmp_path, monkeypatch):
    import geopandas as gpd
    from shapely.geometry import box

    from sfzmaps.zonereader import paths

    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path / "zonereader")
    monkeypatch.setattr(config, "INPUTS_DIR", tmp_path / "inputs")
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "out")

    d = config.INPUTS_DIR / "code-check-1921"
    (d / "answers").mkdir(parents=True)
    (d / "cases.json").write_text(json.dumps({"cases": [
        {"id": "c1", "stratum": "random", "code": "1 R", "blklot": "0001001", "block": "0001"},
    ]}))
    (d / "answers" / "c1.json").write_text(json.dumps({"case": "c1", "answer": "ok"}))
    pub_dir = config.OUT_DIR / "1921" / "districts"
    pub_dir.mkdir(parents=True)
    gpd.GeoDataFrame({"blklot": ["0001001"], "code": ["1R"]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:2227").to_file(
        pub_dir / "parcels.fgb", driver="FlatGeobuf"
    )

    res = benchmark.benchmark_series("1921")
    assert res["zonereader"] is None
    assert res["published"]["random"]["right"] == 1 and res["published"]["random"]["n"] == 1


def test_benchmark_series_scores_height_series_with_non_40x_and_direct_prints(tmp_path, monkeypatch):
    from sfzmaps.zonereader import paths, table

    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path / "zonereader")
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "out")

    s = paths.SERIES_2000_HEIGHT
    lots_dir = paths.zonereader_dir(s) / "lots"
    lots_dir.mkdir(parents=True)
    df_table = pd.DataFrame({
        "blklot": ["0001001", "0001002", "0001003", "0001004"],
        "zoning": ["RH-1", "C-3-O", "M-1", "P"],
        "height_lim": ["40-X", "50-X (MB)", "110-MB", "SEE MAP"],
    })
    df_table.to_parquet(lots_dir / "table.parquet")
    known, codes_arr = table.known_and_codes(df_table, force_table=True, series=s)
    assert known.tolist() == [True, True, True, False]
    assert codes_arr.tolist() == ["40-X", "50-X", "110-MB", ""]
    np.savez_compressed(lots_dir / "lots.npz", scored=known)

    (paths.zonereader_dir(s) / "assemble" / "runs").mkdir(parents=True)
    np.savez_compressed(
        paths.zonereader_dir(s) / "assemble" / "runs" / "final.npz",
        names=np.array(["40-X", "50-X", "110-MB"]),
        pred=np.array([0, 1, 0, 0]),  # 110-MB wrong -> 40-X
    )
    # Direct prints: lot 0 right (conf 0.8), lot 1 right (conf 0.7), lot 2 wrong but below MIN_TOP_PROB (0.2 -> filtered!)
    (paths.zonereader_dir(s) / "prints").mkdir(parents=True)
    pd.DataFrame({"lab_lot": [0, 1, 2], "street": [False, False, False]}).to_parquet(
        paths.zonereader_dir(s) / "prints" / "prints.parquet"
    )
    (paths.zonereader_dir(s) / "codenet").mkdir(parents=True)
    np.savez_compressed(
        paths.zonereader_dir(s) / "codenet" / "scores.npz",
        top_code=np.array(["40-X", "50-X", "40-X"]),
        top_prob=np.array([0.80, 0.70, 0.20], dtype=np.float32),
        p_not=np.array([0.02, 0.05, 0.10], dtype=np.float32),
    )

    res = benchmark.benchmark_series(s, include_published=False)
    tbl = res["zonereader"]["april2000_table"]
    assert tbl["n"] == 3 and tbl["wrong"] == 1
    assert tbl["non_40-X_n"] == 2 and tbl["non_40-X_wrong"] == 1 and tbl["non_40-X_accuracy"] == 0.5
    dp = res["zonereader"]["direct_prints"]
    assert dp["n"] == 2 and dp["exact"] == 2 and dp["accuracy"] == 1.0
