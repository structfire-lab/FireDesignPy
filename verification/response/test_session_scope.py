"""A session must come from the supported ambient path before creating files."""

import pytest

from firedesign.recorder import CommonAmbientRecorder


def test_foreign_session_rejected_before_creating_archive(tmp_path):
    target = tmp_path / "results"
    with pytest.raises(ValueError, match="exact installed ambient session"):
        CommonAmbientRecorder(object(), target, run_id="beam")
    assert not target.exists()
