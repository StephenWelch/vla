import json
from types import SimpleNamespace

import pytest
from ocbench_mjwarp import provenance


@pytest.mark.parametrize(
    "direct_url",
    [
        None,
        {
            "url": "https://github.com/StephenWelch/ocbench.git",
            "vcs_info": {"commit_id": "fork-sha"},
        },
    ],
)
def test_installed_simulator_revision_is_separate_from_upstream(
    monkeypatch, direct_url
):
    monkeypatch.setattr(
        provenance,
        "distribution",
        lambda name: SimpleNamespace(
            version="1.0.1",
            read_text=lambda _: json.dumps(direct_url) if direct_url else None,
        ),
    )
    provenance.simulator_source.cache_clear()
    try:
        result = provenance.simulator_source()
        assert result["upstream_revision"] == provenance.COMMIT
        assert result["revision"] == ("fork-sha" if direct_url else None)
        assert result["repository"] == (direct_url["url"] if direct_url else None)
    finally:
        provenance.simulator_source.cache_clear()


def test_editable_install_records_dirty_checkout(monkeypatch):
    source = {"url": "file:///tmp/fork", "dir_info": {"editable": True}}
    monkeypatch.setattr(
        provenance,
        "distribution",
        lambda name: SimpleNamespace(
            version="1.0.1", read_text=lambda _: json.dumps(source)
        ),
    )
    monkeypatch.setattr(
        provenance.subprocess,
        "check_output",
        lambda args, **kwargs: {
            "rev-parse": "local-sha\n",
            "remote": "git@github.com:StephenWelch/ocbench.git\n",
            "status": " M source.py\n",
        }[args[3]],
    )
    provenance.simulator_source.cache_clear()
    try:
        result = provenance.simulator_source()
        assert result["revision"] == "local-sha" and result["dirty"]
        assert result["editable"] and result["path"] == "/tmp/fork"
    finally:
        provenance.simulator_source.cache_clear()
