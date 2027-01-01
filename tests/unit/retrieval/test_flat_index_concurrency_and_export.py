"""Flat index: closing under a running query, bounded-memory writes, export lock."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from phentrieve.retrieval import flat_index
from phentrieve.retrieval.flat_index import (
    export_flat_index_from_chroma,
    flat_export_lock,
    flat_index_paths,
    load_flat_index,
    write_flat_index,
)

pytestmark = pytest.mark.unit

COMPONENTS = ("definition", "synonym", "label", "other")


def _rows(n: int, dim: int = 24, *, sort: bool = False):
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(n, dim)).astype(np.float32)
    vectors[n // 2] = 0.0  # zero-norm rows stay zero
    components = [COMPONENTS[i % len(COMPONENTS)] for i in range(n)]
    if sort:
        components = ["label"] * n
    ids = [f"HP:{i:07d}__{c}__0" for i, c in enumerate(components)]
    metadatas = [
        {"hpo_id": f"HP:{i:07d}", "component": c, "label": f"Term {i}"}
        for i, c in enumerate(components)
    ]
    return vectors, ids, metadatas, [f"Doc {i} \u00e9" for i in range(n)]


class _FakeChroma:
    """Serves rows in pages, like ``Collection.get``."""

    def __init__(self, vectors, ids, metadatas, documents, name="col") -> None:
        self.name = name
        self.metadata = {"index_type": "multi_vector"}
        self._data = (vectors, ids, metadatas, documents)

    def count(self) -> int:
        return len(self._data[1])

    def get(self, *, limit, offset, include):
        vectors, ids, metadatas, documents = (
            column[offset : offset + limit] for column in self._data
        )
        return {
            "ids": ids,
            "embeddings": vectors,
            "metadatas": metadatas,
            "documents": documents,
        }


def _legacy_vector_bytes(vectors, metadatas, path: Path) -> bytes:
    """What the former in-memory writer produced: normalize, reorder, np.save."""
    rank = {"label": 0, "synonym": 1, "definition": 2}
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = np.zeros_like(vectors)
    np.divide(vectors, norms, out=unit, where=norms > 0.0)
    order = sorted(
        range(len(vectors)), key=lambda i: rank.get(metadatas[i]["component"], 3)
    )
    np.save(path, np.ascontiguousarray(unit[order]), allow_pickle=False)
    return path.read_bytes()


@pytest.mark.parametrize("already_ordered", [False, True])
@pytest.mark.parametrize("n_rows", [1, 10, 11, 31])
def test_streamed_write_is_byte_identical_to_in_memory_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_rows: int, already_ordered: bool
) -> None:
    # 10 rows per batch: covers partial, exact and single-row last batches.
    monkeypatch.setattr(flat_index, "_WRITE_BATCH_ROWS", 10)
    vectors, ids, metadatas, documents = _rows(n_rows, sort=already_ordered)
    vectors_path, meta_path = write_flat_index(
        tmp_path,
        "col",
        embeddings=vectors,
        ids=ids,
        metadatas=metadatas,
        documents=documents,
    )
    expected = _legacy_vector_bytes(vectors, metadatas, tmp_path / "legacy.npy")
    assert vectors_path.read_bytes() == expected
    recorded = json.loads(meta_path.read_text(encoding="utf-8"))["vectors_sha256"]
    assert recorded == hashlib.sha256(expected).hexdigest()


def test_chroma_export_matches_direct_write_and_leaves_no_temp_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(flat_index, "_EXPORT_BATCH_SIZE", 8)
    monkeypatch.setattr(flat_index, "_WRITE_BATCH_ROWS", 5)
    data = _rows(27)
    direct_dir, export_dir = tmp_path / "direct", tmp_path / "export"
    vectors, ids, metadatas, documents = data
    write_flat_index(
        direct_dir,
        "col",
        embeddings=vectors,
        ids=ids,
        metadatas=metadatas,
        documents=documents,
        collection_metadata={"index_type": "multi_vector"},
    )
    exported = export_flat_index_from_chroma(_FakeChroma(*data), export_dir)
    assert exported is not None
    exported.close()
    for direct, export in zip(
        flat_index_paths(direct_dir, "col"),
        flat_index_paths(export_dir, "col"),
        strict=True,
    ):
        assert export.read_bytes() == direct.read_bytes()
    assert sorted(p.name for p in export_dir.iterdir()) == [
        "col.meta.json",
        "col.vectors.npy",
    ]


def test_failed_export_removes_its_spool_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(flat_index, "_EXPORT_BATCH_SIZE", 8)

    class _ShortCollection(_FakeChroma):
        def count(self) -> int:
            return super().count() + 1

    assert export_flat_index_from_chroma(_ShortCollection(*_rows(20)), tmp_path) is None
    assert list(tmp_path.iterdir()) == []


def test_write_does_not_copy_the_matrix_in_memory(tmp_path: Path) -> None:
    import tracemalloc

    vectors, ids, metadatas, documents = _rows(20_000, dim=256)  # 20 MB
    tracemalloc.start()
    try:
        write_flat_index(
            tmp_path,
            "col",
            embeddings=vectors,
            ids=ids,
            metadatas=metadatas,
            documents=documents,
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # Metadata and one row batch; the old writer peaked above two full copies.
    assert peak < 1.5 * vectors.nbytes


_CLOSE_DURING_QUERY = """
import sys, threading, time
from pathlib import Path
import numpy as np
from phentrieve.retrieval.flat_index import load_flat_index

queries = np.random.default_rng(0).normal(size=(256, 512)).astype("f4")
for round_no in range(8):
    col = load_flat_index(Path(sys.argv[1]), "col")
    full = col.count()
    started, results = threading.Event(), []

    def run():
        started.set()
        for _ in range(4):
            results.append(col.query(queries, 5))

    worker = threading.Thread(target=run)
    worker.start()
    started.wait()
    time.sleep(0.002 * round_no)
    col.close()
    worker.join()
    assert len(results) == 4, results
    # Every query saw the whole index or the closed one, never a mix.
    for res in results:
        sizes = {len(ids) for ids in res["ids"]}
        assert sizes in ({5}, {0}), sizes
        assert {len(m) for m in res["metadatas"]} == sizes
print("ok")
"""


def test_close_during_query_does_not_crash_the_process(tmp_path: Path) -> None:
    """A subprocess, because unmapping live pages is a segfault, not an error."""
    vectors, ids, metadatas, documents = _rows(30_000, dim=512)
    write_flat_index(
        tmp_path,
        "col",
        embeddings=vectors,
        ids=ids,
        metadatas=metadatas,
        documents=documents,
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _CLOSE_DURING_QUERY, str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (proc.returncode, proc.stderr)
    assert proc.stdout.strip() == "ok"


def test_snapshot_survives_close_and_close_releases_the_mapping(tmp_path: Path) -> None:
    import weakref

    vectors, ids, metadatas, documents = _rows(8)
    write_flat_index(
        tmp_path,
        "col",
        embeddings=vectors,
        ids=ids,
        metadatas=metadatas,
        documents=documents,
    )
    col = load_flat_index(tmp_path, "col")
    assert col is not None
    view = col.snapshot()
    mapping = weakref.ref(col.vectors)
    col.close()
    assert col.count() == 0
    assert view.count() == 8
    assert len(view.query(vectors[:1], 3)["ids"][0]) == 3
    view.close()
    assert mapping() is None


_HOLD_LOCK = """
import sys, time
from phentrieve.retrieval.flat_index import flat_export_lock
with flat_export_lock(sys.argv[1], "col"):
    print("locked", flush=True)
    time.sleep(float(sys.argv[2]))
"""


def test_export_lock_blocks_other_processes(tmp_path: Path) -> None:
    pytest.importorskip("fcntl")
    holder = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", _HOLD_LOCK, str(tmp_path), "1.0"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "locked"
        start = time.monotonic()
        with flat_export_lock(tmp_path, "col"):
            waited = time.monotonic() - start
    finally:
        holder.wait(timeout=30)
        holder.stdout.close()
    assert waited > 0.4
    assert list(tmp_path.iterdir()) == []


def test_export_lock_name_is_ignored_by_bundle_checksums(tmp_path: Path) -> None:
    pytest.importorskip("fcntl")
    from phentrieve.data_processing.bundle_packager import _is_derived_flat_sidecar

    with flat_export_lock(tmp_path, "col"):
        names = [p.name for p in tmp_path.iterdir()]
    assert names and all(_is_derived_flat_sidecar(name) for name in names)


def test_export_lock_is_skipped_when_the_directory_is_not_writable(
    tmp_path: Path,
) -> None:
    with flat_export_lock(tmp_path / "missing", "col"):
        entered = True
    assert entered


def test_threads_exporting_the_same_collection_all_get_a_valid_index(
    tmp_path: Path,
) -> None:
    source = _FakeChroma(*_rows(40))
    counts: list[int] = []

    def export() -> None:
        with flat_export_lock(tmp_path, "col"):
            col = load_flat_index(tmp_path, "col", verify_sha256=True)
            col = col or export_flat_index_from_chroma(source, tmp_path)
        assert col is not None
        counts.append(col.count())

    threads = [threading.Thread(target=export) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert counts == [40] * 4


def test_part_files_of_killed_writers_are_removed_under_the_lock(
    tmp_path: Path,
) -> None:
    pytest.importorskip("fcntl")
    stale = [
        "col.vectors.npy.123.456.spool.part",
        "col.vectors.npy.123.456.part",
        "col.meta.json.123.456.part",
    ]
    others = [
        "col.vectors.npy",
        "col_multi.vectors.npy.123.456.spool.part",
        "notes.part",
    ]
    for name in stale + others:
        (tmp_path / name).write_bytes(b"x")
    with flat_export_lock(tmp_path, "col"):
        names = {path.name for path in tmp_path.iterdir()}
    assert names == {*others, "col.vectors.npy.lock.part"}


_EXPORT_THEN_DIE = """
import os, sys
from phentrieve.retrieval.flat_index import (
    export_flat_index_from_chroma, flat_export_lock,
)

class Source:
    name, metadata = "col", {}
    def count(self):
        return 10
    def get(self, **_):
        os.kill(os.getpid(), 9)

with flat_export_lock(sys.argv[1], "col"):
    export_flat_index_from_chroma(Source(), sys.argv[1])
"""


def test_export_after_a_killed_one_leaves_only_the_index(tmp_path: Path) -> None:
    pytest.importorskip("fcntl")
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", _EXPORT_THEN_DIE, str(tmp_path)], check=False
    )
    assert list(tmp_path.glob("*.spool.part"))
    with flat_export_lock(tmp_path, "col"):
        exported = export_flat_index_from_chroma(_FakeChroma(*_rows(20)), tmp_path)
    assert exported is not None
    exported.close()
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "col.meta.json",
        "col.vectors.npy",
    ]


_COUNT_HOLDERS = """
import os, sys, time
from pathlib import Path
from phentrieve.retrieval.flat_index import flat_export_lock

directory, inside = Path(sys.argv[1]), Path(sys.argv[2])
for _ in range(40):
    with flat_export_lock(directory, "col"):
        os.close(os.open(inside, os.O_CREAT | os.O_EXCL))  # fails if not alone
        time.sleep(0.001)
        inside.unlink()
"""


def test_only_one_of_many_waiting_processes_holds_the_lock(tmp_path: Path) -> None:
    """Holders remove the lock file, which must not let two waiters in."""
    pytest.importorskip("fcntl")
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    workers = [
        subprocess.Popen(  # noqa: S603
            [sys.executable, "-c", _COUNT_HOLDERS, str(index_dir), str(tmp_path / "in")]
        )
        for _ in range(4)
    ]
    assert [worker.wait(timeout=120) for worker in workers] == [0] * 4


def test_export_lock_works_in_a_read_only_directory() -> None:
    # Not tmp_path: its parents are closed to the user that root changes to.
    directory = Path(tempfile.mkdtemp())
    (directory / "col.vectors.npy").write_bytes(b"x")
    directory.chmod(0o555)
    is_root = os.name == "posix" and os.geteuid() == 0
    try:
        if is_root:  # root ignores permissions
            os.seteuid(65534)
        try:
            (directory / "probe").touch()
        except PermissionError:
            pass
        else:
            pytest.skip("this user can write to read-only directories")
        with flat_export_lock(directory, "col"):
            names = [path.name for path in directory.iterdir()]
    finally:
        if is_root:
            os.seteuid(0)
        directory.chmod(0o755)
        shutil.rmtree(directory)
    assert names == ["col.vectors.npy"]
