import sys
from types import ModuleType

import pytest

from stsae.steer import judge


def test_staging_downloads_the_pinned_judge_to_the_shared_cache(monkeypatch):
    calls = []
    fake_hub = ModuleType("huggingface_hub")
    fake_hub.snapshot_download = lambda **kwargs: calls.append(kwargs) or "/scratch/hf/model"
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    result = judge.stage_judge("/scratch/hf")

    assert result == "/scratch/hf/model"
    assert calls == [
        {
            "repo_id": "Qwen/Qwen2.5-3B-Instruct",
            "revision": "3ca5f5bff0f44b2b436a9aba99b900ab157c9a27",
            "cache_dir": "/scratch/hf",
            "local_files_only": False,
        }
    ]


def test_staging_stops_when_the_snapshot_cannot_be_downloaded(monkeypatch):
    fake_hub = ModuleType("huggingface_hub")

    def fail_download(**kwargs):
        raise OSError("network unavailable")

    fake_hub.snapshot_download = fail_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    with pytest.raises(OSError, match="network unavailable"):
        judge.stage_judge("/scratch/hf")


def test_offline_preflight_refuses_to_proceed_without_staged_weights(monkeypatch):
    calls = []
    fake_hub = ModuleType("huggingface_hub")

    def fail_offline_lookup(**kwargs):
        calls.append(kwargs)
        raise OSError("not in cache")

    fake_hub.snapshot_download = fail_offline_lookup
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    with pytest.raises(RuntimeError, match="not staged"):
        judge.check_judge_staged("/scratch/hf")
    assert calls[0]["local_files_only"] is True
