from conftest import make_snapshot

from rdgate.checks import Finding
from rdgate.release import diff_manifests, gate, make_manifest


def test_manifest_records_revision_files_and_counts():
    s = make_snapshot()
    s.files = [{"path": "data/a.parquet", "size": 10, "sha256": "aa"}]
    m = make_manifest(s, [Finding("x.y", "high", None, "bad")], version="1.0.0")
    assert m["version"] == "1.0.0" and m["files"][0]["sha256"] == "aa"
    assert m["counts"]["high"] == 1


def test_gate_fails_on_threshold():
    s = make_snapshot()
    hi = make_manifest(s, [Finding("x", "high", None, "")], version="1")
    med = make_manifest(s, [Finding("x", "medium", None, "")], version="1")
    assert not gate(hi, fail_on="high")
    assert gate(med, fail_on="high")
    assert not gate(med, fail_on="medium")


def test_diff_reports_changed_files_and_new_and_resolved_findings():
    s = make_snapshot()
    s.files = [{"path": "a", "size": 1, "sha256": "1"}, {"path": "b", "size": 1, "sha256": "2"}]
    a = make_manifest(s, [Finding("old", "medium", "action", "")], version="1")
    s.files = [{"path": "a", "size": 1, "sha256": "9"}, {"path": "c", "size": 1, "sha256": "3"}]
    b = make_manifest(s, [Finding("new", "high", "action", "")], version="2")
    d = diff_manifests(a, b)
    assert d["files"] == {"added": ["c"], "removed": ["b"], "changed": ["a"]}
    assert d["findings"]["new"] == ["new@action"] and d["findings"]["resolved"] == ["old@action"]
