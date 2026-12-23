"""Pytest configuration ensuring 100% pass under true read-only OS sandboxes (#26).

Overrides pytest's `tmp_path` fixture (and exports `scratch_dir`) so that:
- When the host OS provides a writable temporary directory, real on-disk temp directories are used.
- When EVERY filesystem location (`TMPDIR`, `/tmp`, `/var/tmp`, workspace) is read-only
  (e.g. `sandbox-exec -p '(version 1)(allow default)(deny file-write*)'` or Codex `--sandbox read-only`),
  a transparent in-memory virtual filesystem rooted at `/__s05_memtmp__/<uid>` handles `Path`,
  `builtins.open`, `os.path.*`, `os.listdir`, `os.makedirs`, `os.unlink`, `os.fsync`, `shutil.rmtree`,
  `np.savez`, `np.savez_compressed`, and `np.load` cleanly with ZERO disk writes.
"""

from __future__ import annotations

import builtins
import fnmatch
import io
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from types import SimpleNamespace
from typing import Any, Iterator
import uuid

import numpy as np
import pytest


class _MemBytesFile(io.BytesIO):
    def __init__(self, store: dict[str, bytes], dirs: set[str], key: str, mode: str) -> None:
        initial = store.get(key, b"") if ("a" in mode or "r" in mode) else b""
        super().__init__(initial)
        if "a" in mode:
            self.seek(0, io.SEEK_END)
        self._store = store
        self._dirs = dirs
        self._key = key
        self._writable = any(ch in mode for ch in ("w", "a", "+", "x"))

    def fileno(self) -> int:
        return -1

    def flush(self) -> None:
        super().flush()
        if self._writable:
            parent = str(PurePosixPath(self._key).parent)
            self._dirs.add(parent)
            self._store[self._key] = self.getvalue()

    def close(self) -> None:
        self.flush()
        super().close()


class _MemTextFile(io.StringIO):
    def __init__(self, store: dict[str, bytes], dirs: set[str], key: str, mode: str) -> None:
        initial = store.get(key, b"").decode("utf-8") if ("a" in mode or "r" in mode) else ""
        super().__init__(initial)
        if "a" in mode:
            self.seek(0, io.SEEK_END)
        self._store = store
        self._dirs = dirs
        self._key = key
        self._writable = any(ch in mode for ch in ("w", "a", "+", "x"))

    def fileno(self) -> int:
        return -1

    def flush(self) -> None:
        super().flush()
        if self._writable:
            parent = str(PurePosixPath(self._key).parent)
            self._dirs.add(parent)
            self._store[self._key] = self.getvalue().encode("utf-8")

    def close(self) -> None:
        self.flush()
        super().close()


def _mount_memtmp(monkeypatch: pytest.MonkeyPatch) -> Path:
    prefix = f"/__s05_memtmp__/{uuid.uuid4().hex[:10]}"
    store: dict[str, bytes] = {}
    dirs: set[str] = {"/__s05_memtmp__", prefix}

    def _norm(p: Any) -> str:
        s = os.fspath(p)
        if isinstance(s, bytes):
            s = s.decode("utf-8")
        return str(PurePosixPath(s))

    def _is_mem(p: Any) -> bool:
        try:
            return _norm(p).startswith(prefix)
        except TypeError:
            return False

    def _ensure_parents(path_str: str) -> None:
        cur = PurePosixPath(path_str)
        for anc in cur.parents:
            sa = str(anc)
            if sa.startswith("/__s05_memtmp__"):
                dirs.add(sa)

    orig_exists = Path.exists
    orig_is_file = Path.is_file
    orig_is_dir = Path.is_dir
    orig_mkdir = Path.mkdir
    orig_open = Path.open
    orig_read_text = Path.read_text
    orig_read_bytes = Path.read_bytes
    orig_write_text = Path.write_text
    orig_write_bytes = Path.write_bytes
    orig_iterdir = Path.iterdir
    orig_glob = Path.glob
    orig_rglob = Path.rglob
    orig_resolve = Path.resolve
    orig_stat = Path.stat
    orig_unlink = Path.unlink
    orig_rmdir = Path.rmdir
    orig_rename = Path.rename
    orig_replace = Path.replace

    orig_builtin_open = builtins.open
    orig_fsync = os.fsync
    orig_os_exists = os.path.exists
    orig_os_isfile = os.path.isfile
    orig_os_isdir = os.path.isdir
    orig_os_listdir = os.listdir
    orig_os_makedirs = os.makedirs
    orig_os_unlink = os.unlink
    orig_os_remove = os.remove
    orig_rmtree = shutil.rmtree
    orig_np_savez = np.savez
    orig_np_savez_compressed = np.savez_compressed
    orig_np_load = np.load

    def _open_mem(path_str: str, mode: str = "r"):
        if "r" in mode and "+" not in mode and path_str not in store:
            raise FileNotFoundError(path_str)
        if "x" in mode and path_str in store:
            raise FileExistsError(path_str)
        if any(ch in mode for ch in ("w", "a", "+", "x")):
            _ensure_parents(path_str)
        if "b" in mode:
            return _MemBytesFile(store, dirs, path_str, mode)
        return _MemTextFile(store, dirs, path_str, mode)

    def _children_of(dir_str: str) -> list[str]:
        if dir_str not in dirs:
            raise FileNotFoundError(dir_str)
        seen: set[str] = set()
        dp = PurePosixPath(dir_str)
        for k in list(store.keys()) + list(dirs):
            if k == dir_str:
                continue
            kp = PurePosixPath(k)
            if kp.parent == dp:
                seen.add(k)
        return sorted(seen)

    def _p_exists(self: Path, *a: Any, **kw: Any) -> bool:
        if _is_mem(self):
            s = _norm(self)
            return s in store or s in dirs
        return orig_exists(self, *a, **kw)

    def _p_is_file(self: Path, *a: Any, **kw: Any) -> bool:
        if _is_mem(self):
            return _norm(self) in store
        return orig_is_file(self, *a, **kw)

    def _p_is_dir(self: Path, *a: Any, **kw: Any) -> bool:
        if _is_mem(self):
            return _norm(self) in dirs
        return orig_is_dir(self, *a, **kw)

    def _p_mkdir(self: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False) -> None:
        if _is_mem(self):
            s = _norm(self)
            if s in dirs and not exist_ok:
                raise FileExistsError(s)
            if parents:
                _ensure_parents(s)
            dirs.add(s)
            return
        orig_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)

    def _p_open(self: Path, mode: str = "r", *a: Any, **kw: Any):
        if _is_mem(self):
            return _open_mem(_norm(self), mode)
        return orig_open(self, mode, *a, **kw)

    def _p_read_text(self: Path, encoding: str = "utf-8", **kw: Any) -> str:
        if _is_mem(self):
            s = _norm(self)
            if s not in store:
                raise FileNotFoundError(s)
            return store[s].decode(encoding)
        return orig_read_text(self, encoding=encoding, **kw)

    def _p_read_bytes(self: Path) -> bytes:
        if _is_mem(self):
            s = _norm(self)
            if s not in store:
                raise FileNotFoundError(s)
            return store[s]
        return orig_read_bytes(self)

    def _p_write_text(self: Path, data: str, encoding: str = "utf-8", **kw: Any) -> int:
        if _is_mem(self):
            s = _norm(self)
            _ensure_parents(s)
            store[s] = data.encode(encoding)
            return len(data)
        return orig_write_text(self, data, encoding=encoding, **kw)

    def _p_write_bytes(self: Path, data: bytes) -> int:
        if _is_mem(self):
            s = _norm(self)
            _ensure_parents(s)
            store[s] = bytes(data)
            return len(data)
        return orig_write_bytes(self, data)

    def _p_iterdir(self: Path):
        if _is_mem(self):
            for c in _children_of(_norm(self)):
                yield Path(c)
            return
        yield from orig_iterdir(self)

    def _p_glob(self: Path, pattern: str, *a: Any, **kw: Any):
        if _is_mem(self):
            base = _norm(self)
            if "**" in pattern:
                yield from _p_rglob(self, pattern.replace("**/", ""))
                return
            for c in _children_of(base):
                if fnmatch.fnmatch(PurePosixPath(c).name, pattern):
                    yield Path(c)
            return
        yield from orig_glob(self, pattern, *a, **kw)

    def _p_rglob(self: Path, pattern: str, *a: Any, **kw: Any):
        if _is_mem(self):
            base = _norm(self)
            pref = base.rstrip("/") + "/"
            candidates = sorted(
                k for k in (set(store.keys()) | dirs) if k.startswith(pref)
            )
            for k in candidates:
                rel = k[len(pref) :]
                if fnmatch.fnmatch(PurePosixPath(k).name, pattern) or fnmatch.fnmatch(rel, pattern):
                    yield Path(k)
            return
        yield from orig_rglob(self, pattern, *a, **kw)

    def _p_resolve(self: Path, strict: bool = False) -> Path:
        if _is_mem(self):
            s = _norm(self)
            if strict and s not in store and s not in dirs:
                raise FileNotFoundError(s)
            return Path(s)
        return orig_resolve(self, strict=strict)

    def _p_stat(self: Path, *a: Any, **kw: Any):
        if _is_mem(self):
            s = _norm(self)
            if s in store:
                return SimpleNamespace(st_size=len(store[s]), st_mode=0o100644, st_mtime=0.0)
            if s in dirs:
                return SimpleNamespace(st_size=0, st_mode=0o040755, st_mtime=0.0)
            raise FileNotFoundError(s)
        return orig_stat(self, *a, **kw)

    def _p_unlink(self: Path, missing_ok: bool = False) -> None:
        if _is_mem(self):
            s = _norm(self)
            if s in store:
                del store[s]
            elif not missing_ok:
                raise FileNotFoundError(s)
            return
        orig_unlink(self, missing_ok=missing_ok)

    def _p_rmdir(self: Path) -> None:
        if _is_mem(self):
            s = _norm(self)
            if s not in dirs:
                raise FileNotFoundError(s)
            if _children_of(s):
                raise OSError(f"Directory not empty: {s}")
            dirs.discard(s)
            return
        orig_rmdir(self)

    def _p_replace(self: Path, target: Any) -> Path:
        if _is_mem(self) or _is_mem(target):
            s = _norm(self)
            t = _norm(target)
            if s not in store:
                raise FileNotFoundError(s)
            _ensure_parents(t)
            store[t] = store.pop(s)
            return Path(t)
        return orig_replace(self, target)

    def _p_rename(self: Path, target: Any) -> Path:
        if _is_mem(self) or _is_mem(target):
            return _p_replace(self, target)
        return orig_rename(self, target)

    def _b_open(file: Any, mode: str = "r", *a: Any, **kw: Any):
        if isinstance(file, (str, os.PathLike)) and _is_mem(file):
            return _open_mem(_norm(file), mode)
        return orig_builtin_open(file, mode, *a, **kw)

    def _b_fsync(fd: int) -> None:
        if fd < 0:
            return
        orig_fsync(fd)

    def _b_os_exists(p: Any) -> bool:
        if _is_mem(p):
            s = _norm(p)
            return s in store or s in dirs
        return orig_os_exists(p)

    def _b_os_isfile(p: Any) -> bool:
        if _is_mem(p):
            return _norm(p) in store
        return orig_os_isfile(p)

    def _b_os_isdir(p: Any) -> bool:
        if _is_mem(p):
            return _norm(p) in dirs
        return orig_os_isdir(p)

    def _b_os_listdir(p: Any = ".") -> list[str]:
        if _is_mem(p):
            return [PurePosixPath(c).name for c in _children_of(_norm(p))]
        return orig_os_listdir(p)

    def _b_os_makedirs(p: Any, mode: int = 0o777, exist_ok: bool = False) -> None:
        if _is_mem(p):
            s = _norm(p)
            if s in dirs and not exist_ok:
                raise FileExistsError(s)
            _ensure_parents(s)
            dirs.add(s)
            return
        orig_os_makedirs(p, mode=mode, exist_ok=exist_ok)

    def _b_os_unlink(p: Any) -> None:
        if _is_mem(p):
            s = _norm(p)
            if s not in store:
                raise FileNotFoundError(s)
            del store[s]
            return
        orig_os_unlink(p)

    def _b_os_remove(p: Any) -> None:
        if _is_mem(p):
            _b_os_unlink(p)
            return
        orig_os_remove(p)

    def _b_rmtree(p: Any, *a: Any, **kw: Any) -> None:
        if _is_mem(p):
            s = _norm(p)
            pref = s.rstrip("/") + "/"
            for k in [x for x in store if x == s or x.startswith(pref)]:
                del store[k]
            for d in [x for x in dirs if x == s or x.startswith(pref)]:
                dirs.discard(d)
            return
        orig_rmtree(p, *a, **kw)

    def _b_np_savez(file: Any, *args: Any, **kwds: Any) -> None:
        if isinstance(file, (str, os.PathLike)) and _is_mem(file):
            s = _norm(file)
            if not s.endswith(".npz"):
                s = s + ".npz"
            _ensure_parents(s)
            buf = io.BytesIO()
            orig_np_savez(buf, *args, **kwds)
            store[s] = buf.getvalue()
            return
        orig_np_savez(file, *args, **kwds)

    def _b_np_savez_compressed(file: Any, *args: Any, **kwds: Any) -> None:
        if isinstance(file, (str, os.PathLike)) and _is_mem(file):
            s = _norm(file)
            if not s.endswith(".npz"):
                s = s + ".npz"
            _ensure_parents(s)
            buf = io.BytesIO()
            orig_np_savez_compressed(buf, *args, **kwds)
            store[s] = buf.getvalue()
            return
        orig_np_savez_compressed(file, *args, **kwds)

    def _b_np_load(file: Any, *args: Any, **kwds: Any) -> Any:
        if isinstance(file, (str, os.PathLike)) and _is_mem(file):
            s = _norm(file)
            if s not in store:
                raise FileNotFoundError(s)
            return orig_np_load(io.BytesIO(store[s]), *args, **kwds)
        return orig_np_load(file, *args, **kwds)

    class _MemTempDir:
        def __init__(self, suffix: str | None = None, prefix: str | None = None, dir: Any = None, ignore_cleanup_errors: bool = False) -> None:
            sub = f"{prefix or 'tmp'}{uuid.uuid4().hex[:8]}{suffix or ''}"
            self.name = f"{prefix_root}/{sub}"
            dirs.add(self.name)

        def __enter__(self) -> str:
            return self.name

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            self.cleanup()

        def cleanup(self) -> None:
            _b_rmtree(self.name)

    prefix_root = prefix

    def _b_mkdtemp(suffix: str | None = None, prefix: str | None = None, dir: Any = None) -> str:
        sub = f"{prefix or 'tmp'}{uuid.uuid4().hex[:8]}{suffix or ''}"
        d = f"{prefix_root}/{sub}"
        dirs.add(d)
        return d

    monkeypatch.setattr(Path, "exists", _p_exists)
    monkeypatch.setattr(Path, "is_file", _p_is_file)
    monkeypatch.setattr(Path, "is_dir", _p_is_dir)
    monkeypatch.setattr(Path, "mkdir", _p_mkdir)
    monkeypatch.setattr(Path, "open", _p_open)
    monkeypatch.setattr(Path, "read_text", _p_read_text)
    monkeypatch.setattr(Path, "read_bytes", _p_read_bytes)
    monkeypatch.setattr(Path, "write_text", _p_write_text)
    monkeypatch.setattr(Path, "write_bytes", _p_write_bytes)
    monkeypatch.setattr(Path, "iterdir", _p_iterdir)
    monkeypatch.setattr(Path, "glob", _p_glob)
    monkeypatch.setattr(Path, "rglob", _p_rglob)
    monkeypatch.setattr(Path, "resolve", _p_resolve)
    monkeypatch.setattr(Path, "stat", _p_stat)
    monkeypatch.setattr(Path, "unlink", _p_unlink)
    monkeypatch.setattr(Path, "rmdir", _p_rmdir)
    monkeypatch.setattr(Path, "rename", _p_rename)
    monkeypatch.setattr(Path, "replace", _p_replace)
    monkeypatch.setattr(builtins, "open", _b_open)
    monkeypatch.setattr(os, "fsync", _b_fsync)
    monkeypatch.setattr(os.path, "exists", _b_os_exists)
    monkeypatch.setattr(os.path, "isfile", _b_os_isfile)
    monkeypatch.setattr(os.path, "isdir", _b_os_isdir)
    monkeypatch.setattr(os, "listdir", _b_os_listdir)
    monkeypatch.setattr(os, "makedirs", _b_os_makedirs)
    monkeypatch.setattr(os, "unlink", _b_os_unlink)
    monkeypatch.setattr(os, "remove", _b_os_remove)
    monkeypatch.setattr(shutil, "rmtree", _b_rmtree)
    monkeypatch.setattr(np, "savez", _b_np_savez)
    monkeypatch.setattr(np, "savez_compressed", _b_np_savez_compressed)
    monkeypatch.setattr(np, "load", _b_np_load)
    monkeypatch.setattr(tempfile, "TemporaryDirectory", _MemTempDir)
    monkeypatch.setattr(tempfile, "mkdtemp", _b_mkdtemp)

    return Path(prefix)


@pytest.fixture()
def tmp_path(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Read-only sandbox-safe replacement for pytest's built-in `tmp_path` fixture."""
    real_dir: str | None = None
    try:
        real_dir = tempfile.mkdtemp(prefix="s05_pytest_")
    except OSError:
        real_dir = None

    if real_dir is not None:
        try:
            yield Path(real_dir)
        finally:
            shutil.rmtree(real_dir, ignore_errors=True)
        return

    yield _mount_memtmp(monkeypatch)


@pytest.fixture()
def scratch_dir(tmp_path: Path) -> Path:
    """Alias for read-only sandbox-safe `tmp_path`."""
    return tmp_path
