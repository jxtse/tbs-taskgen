import shutil

from tbsgen import calib
from test_calib_ds4_review import _ds4_env


def test_manual_ds4_copy_requires_equivalence(tmp_path):
    root = tmp_path / "prepared"
    P, [iid], _, _ = _ds4_env(tmp_path, prepared_tasks_dir=str(root))
    it = P.store.item(iid)
    data = it.p("pkg/environment/data/public.csv")
    data.parent.mkdir(parents=True)
    data.write_text("1\n")
    shutil.copytree(it.p("pkg"), root / iid)
    assert calib.prepare(P.cfg, it.dir, "glm", 1)["pkg_sha"] == calib.pkg_sha(it.p("pkg"))
    (root / iid / "environment/data/public.csv").write_text("2\n")
    rec = calib.prepare(P.cfg, it.dir, "glm", 1)
    assert rec.get("blocked") and "pkg_sha" not in rec
    assert calib.stale_prepared(P.cfg, it.dir, "glm", 0)
    (root / iid / "environment/data/public.csv").write_text("1\n")
    (root / iid / "extra-data").symlink_to(data.parent, target_is_directory=True)
    assert calib.stale_prepared(P.cfg, it.dir, "glm", 0)
