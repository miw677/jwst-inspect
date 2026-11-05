"""A later release carries an earlier label id only onto the same damage, and lists every earlier id it retires."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dtlib import anomaly_release as ar  # noqa: E402

V1 = "jwst_anomaly_scenes@v1"
V2 = "jwst_anomaly_scenes@v2"


def drawn(release: str, scene: str, key: str, family: str = "film_perforation", host: str = "/World/Sunshield/Layer_000/Geom", x: float = 1.0, size: float = 0.002, csv: bool = False) -> dict:
    row = {"label_id": f"{release}:{scene}:{key}", "scene": scene, "drawn": True, "anomaly_key": key, "family_class": family, "host_prim": host, "location": "sunshield layer 1, Sun side",
           "x_m": x, "y_m": 2.0, "z_m": 3.0, "characteristic_size_m": size}
    return {k: str(v) for k, v in row.items()} if csv else row


def not_drawn(release: str, scene: str, gid: int, family: str, reason: str, csv: bool = False) -> dict:
    row = {"label_id": f"{release}:{scene}:G{gid:04d}", "scene": scene, "drawn": False, "anomaly_key": "", "global_anomaly_id": gid, "family_class": family, "reason": reason, "location": ""}
    return {k: str(v) for k, v in row.items()} if csv else row


def earlier(*rows: dict) -> dict:
    return {(r["scene"], ar.row_key(r)): r for r in rows}


def test_the_same_damage_keeps_its_earlier_id() -> None:
    carried = earlier(drawn(V1, "combined_full", "A0501", csv=True))
    out = ar.carry_label_ids([drawn(V2, "combined_full", "A0501")], carried)
    assert out[0]["label_id"] == f"{V1}:combined_full:A0501"
    assert ar.retired_label_ids(carried, out) == []


def test_a_key_that_names_another_damage_gets_a_new_id_and_the_old_one_is_retired() -> None:
    carried = earlier(drawn(V1, "combined_p50", "A0602", family="film_perforation", csv=True))
    out = ar.carry_label_ids([drawn(V2, "combined_p50", "A0602", family="micrometeoroid_crater", host="/World/PrimaryMirror/Segment_06/Geom")], carried)
    assert out[0]["label_id"] == f"{V2}:combined_p50:A0602"
    retired = ar.retired_label_ids(carried, out)
    assert [(r["retired_label_id"], r["reason"], r["now_family_class"]) for r in retired] == [
        (f"{V1}:combined_p50:A0602", "the key names a different damage in this release and no row of the scene names this one", "micrometeoroid_crater")]


def test_a_drawn_damage_under_a_new_key_keeps_its_id() -> None:
    carried = earlier(drawn(V1, "combined_p50", "A0602", csv=True))
    out = ar.carry_label_ids([drawn(V2, "combined_p50", "A0602", family="micrometeoroid_crater", host="/World/PrimaryMirror/Segment_06/Geom"), drawn(V2, "combined_p50", "A0609")], carried)
    assert [o["label_id"] for o in out] == [f"{V2}:combined_p50:A0602", f"{V1}:combined_p50:A0602"]
    assert ar.retired_label_ids(carried, out) == []


def test_a_moved_centroid_is_a_different_damage() -> None:
    carried = earlier(drawn(V1, "tear_a", "A0001", family="membrane_or_panel_tear", csv=True))
    out = ar.carry_label_ids([drawn(V2, "tear_a", "A0001", family="membrane_or_panel_tear", x=1.0 + 10 * ar.CARRY_TOL_M)], carried)
    assert out[0]["label_id"] == f"{V2}:tear_a:A0001"


def test_shifted_not_drawn_rows_carry_by_the_conflict_they_record() -> None:
    tear_a3 = "host conflict: shared host holes on /World/Sunshield/Layer_000/Geom with jwst_sunshield_tear_single:A0003 (membrane_or_panel_tear): 33 shared"
    carried = earlier(not_drawn(V1, "combined_full", 523, "segment_figure", "host conflict: shared host holes on /World/PrimaryMirror/Segment_13/Geom with jwst_crater_single:A0001", csv=True),
                      not_drawn(V1, "combined_full", 524, "membrane_or_panel_tear", tear_a3, csv=True))
    out = ar.carry_label_ids([not_drawn(V2, "combined_full", 523, "membrane_or_panel_tear", tear_a3)], carried)
    assert out[0]["label_id"] == f"{V1}:combined_full:G0524"
    reasons = {r["key"]: r["reason"] for r in ar.retired_label_ids(carried, out)}
    assert reasons == {"G0523": "the key names a different damage in this release and no row of the scene names this one"}


def test_a_reworded_not_applicable_row_keeps_its_id() -> None:
    carried = earlier(not_drawn(V1, "combined_full", 527, "blanket_loss", "not applicable for JWST: the MLI v3 chain is an empirical fit", csv=True))
    out = ar.carry_label_ids([not_drawn(V2, "combined_full", 527, "blanket_loss", "not applicable for JWST: no JWST blanket construction is sourced")], carried)
    assert out[0]["label_id"] == f"{V1}:combined_full:G0527"


def test_an_id_carried_under_a_shifted_key_and_a_newer_id_ending_in_that_key_both_carry(tmp_path: Path) -> None:
    v1_kept = {**drawn(V1, "combined_p50", "A0606", x=1.0, csv=True), "anomaly_key": "A0602"}
    v2_new = drawn(V2, "combined_p50", "A0606", family="micrometeoroid_crater", host="/World/PrimaryMirror/Segment_06/Geom", csv=True)
    table = tmp_path / "damage_labels.csv"
    with table.open("w", encoding="utf-8", newline="") as handle:
        import csv
        writer = csv.DictWriter(handle, fieldnames=sorted(set(v1_kept) | set(v2_new)))
        writer.writeheader()
        writer.writerows([v1_kept, v2_new])
    carried = ar.carried_label_ids(table)
    assert len(carried) == 2
    out = ar.carry_label_ids([drawn("jwst_anomaly_scenes@v3", "combined_p50", "A0602", x=1.0),
                              drawn("jwst_anomaly_scenes@v3", "combined_p50", "A0606", family="micrometeoroid_crater", host="/World/PrimaryMirror/Segment_06/Geom")], carried)
    assert [o["label_id"] for o in out] == [f"{V1}:combined_p50:A0606", f"{V2}:combined_p50:A0606"]
    assert ar.retired_label_ids(carried, out) == []
