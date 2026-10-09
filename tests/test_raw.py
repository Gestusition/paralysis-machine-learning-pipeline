import hashlib
import json
import zipfile

import pytest

from paralysis_pipeline.raw import main, prepare_raw


@pytest.fixture
def raw_archive(tmp_path):
    archive = tmp_path / "raw.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for source in ("train", "val", "test"):
            zipped.writestr(f"nested/t15.2023.08.13/data_{source}.hdf5", b"test-fixture")
        zipped.writestr("__MACOSX/._raw", b"ignored")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "size": archive.stat().st_size,
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            }
        )
    )
    return archive, manifest


def test_verify_then_extract_labelled_files_and_cli(raw_archive, tmp_path, capsys):
    archive, manifest = raw_archive
    out = tmp_path / "out"
    result = prepare_raw(archive, out, manifest)
    assert result["n_files"] == 2
    assert not (out / "t15.2023.08.13/data_test.hdf5").exists()
    assert (out / "t15.2023.08.13/data_train.hdf5").read_bytes() == b"test-fixture"
    with pytest.raises(FileExistsError):
        prepare_raw(archive, out, manifest)
    main(["--archive", str(archive), "--manifest", str(manifest), "--out", str(tmp_path / "cli")])
    assert '"n_files": 2' in capsys.readouterr().out


def test_reject_archive_size_and_checksum_before_writing(raw_archive, tmp_path):
    archive, manifest = raw_archive
    values = json.loads(manifest.read_text())
    for altered in (values | {"size": 1}, values | {"sha256": "0" * 64}):
        manifest.write_text(json.dumps(altered))
        with pytest.raises(ValueError):
            prepare_raw(archive, tmp_path / "out", manifest)
        assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "files", [[], ["a/t15.2023.08.13/data_train.hdf5", "b/t15.2023.08.13/data_train.hdf5"]]
)
def test_reject_empty_and_duplicate_archives(tmp_path, files):
    archive, manifest = tmp_path / "raw.zip", tmp_path / "manifest.json"
    with zipfile.ZipFile(archive, "w") as zipped:
        for file in files:
            zipped.writestr(file, b"fixture")
    manifest.write_text(
        json.dumps(
            {
                "size": archive.stat().st_size,
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            }
        )
    )
    with pytest.raises(ValueError):
        prepare_raw(archive, tmp_path / "out", manifest)
    assert not (tmp_path / "out").exists()
