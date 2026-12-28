from pathlib import Path

from sota_guard_eval import manifests


def test_manifest_default_uses_repository_when_external_locations_are_absent(monkeypatch):
    expected = Path(manifests.__file__).resolve().parents[1] / "experiments" / "e10_s05_async_guard" / "manifests"
    with monkeypatch.context() as patch:
        patch.delenv("S05_MANIFESTS_DIR", raising=False)
        patch.setattr(Path, "exists", lambda path: False)
        actual = manifests.get_default_manifests_dir()
    assert actual == expected
    assert (actual / "MANIFEST_INDEX.json").is_file()


def test_explicit_manifest_directory_keeps_priority(monkeypatch, tmp_path):
    explicit = tmp_path / "custom-manifests"
    monkeypatch.setenv("S05_MANIFESTS_DIR", str(explicit))
    assert manifests.get_default_manifests_dir() == explicit


def test_existing_pod_manifests_keep_priority(monkeypatch):
    expected = Path("/workspace/manifests")
    with monkeypatch.context() as patch:
        patch.delenv("S05_MANIFESTS_DIR", raising=False)
        patch.setattr(Path, "exists", lambda path: path == expected)
        actual = manifests.get_default_manifests_dir()
    assert actual == expected
