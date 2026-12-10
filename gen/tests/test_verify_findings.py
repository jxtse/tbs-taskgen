import os

import pytest

from tbsgen import runner


@pytest.mark.parametrize("kind", ["directory_link", "fifo"])
def test_generated_tree_rejects_nonregular(tmp_path, kind):
    public = tmp_path / "environment/data"
    public.mkdir(parents=True)
    if kind == "fifo":
        os.mkfifo(public / "entry")
    else:
        private = tmp_path / "tests/truth"
        private.mkdir(parents=True)
        (public / "entry").symlink_to(private)
    with pytest.raises(ValueError):
        runner.tree_hash(public)
