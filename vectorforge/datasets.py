"""Dataset loading, subsetting and synthetic generation.

File formats (TEXMEX corpus, http://corpus-texmex.irisa.fr/):
each record of an ``.fvecs`` / ``.ivecs`` file is ``int32 d`` followed by ``d`` values
(float32 or int32). Files are memory-mapped, so a subset of SIFT1M never loads the full file.

Ground-truth policy: the official ground truth is attached only when the base set is the full,
unmodified official base set. Any base subset gets ``gt_ids=None`` and the harness computes
ground truth with the exhaustive float64 search instead.
"""

from __future__ import annotations

import tarfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .types import Metric

TEXMEX_URLS = {
    "siftsmall": "ftp://ftp.irisa.fr/local/texmex/corpus/siftsmall.tar.gz",
    "sift": "ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz",
}


@dataclass
class Dataset:
    name: str  # unique key incl. subset parameters, used for caching ground truth
    base: np.ndarray  # (n, d) float32
    queries: np.ndarray  # (nq, d) float32, never part of base
    metric: Metric
    gt_ids: np.ndarray | None = None  # (nq, >=k) official ground truth, if valid
    info: dict = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return int(self.base.shape[1])


# ---- raw file IO -------------------------------------------------------------------------


def _read_vecs(path: str | Path, dtype: np.dtype, count: int | None, offset: int) -> np.ndarray:
    raw = np.memmap(path, dtype=np.int32, mode="r")
    if raw.size == 0:
        raise ValueError(f"{path} is empty")
    d = int(raw[0])
    if d <= 0:
        raise ValueError(f"{path}: invalid dimension {d} in header")
    rec = d + 1
    if raw.size % rec != 0:
        raise ValueError(f"{path}: size is not a multiple of record length {rec}")
    total = raw.size // rec
    if offset < 0 or offset > total:
        raise ValueError(f"offset {offset} out of range (file has {total} vectors)")
    stop = total if count is None else min(total, offset + count)
    block = raw[offset * rec : stop * rec].reshape(-1, rec)
    if not np.all(block[:, 0] == d):
        raise ValueError(f"{path}: inconsistent per-record dimensions")
    # one copy: reinterpret the int32 payload as `dtype` in place, then materialise it
    return np.array(block[:, 1:].view(dtype), order="C")


def read_fvecs(path: str | Path, count: int | None = None, offset: int = 0) -> np.ndarray:
    return _read_vecs(path, np.dtype(np.float32), count, offset)


def read_ivecs(path: str | Path, count: int | None = None, offset: int = 0) -> np.ndarray:
    return _read_vecs(path, np.dtype(np.int32), count, offset)


def _write_vecs(path: str | Path, x: np.ndarray, dtype: np.dtype) -> None:
    x = np.ascontiguousarray(x, dtype=dtype)
    n, d = x.shape
    out = np.empty((n, d + 1), dtype=np.int32)
    out[:, 0] = d
    out[:, 1:] = x.view(np.int32)
    out.tofile(path)


def write_fvecs(path: str | Path, x: np.ndarray) -> None:
    _write_vecs(path, x, np.dtype(np.float32))


def write_ivecs(path: str | Path, x: np.ndarray) -> None:
    _write_vecs(path, x, np.dtype(np.int32))


# ---- download ----------------------------------------------------------------------------


def download_texmex(name: str, data_dir: str | Path = "data") -> Path:
    """Download and extract a TEXMEX dataset (``siftsmall`` ~5 MB, ``sift`` ~160 MB)."""
    if name not in TEXMEX_URLS:
        raise ValueError(f"unknown TEXMEX dataset {name!r}; available: {sorted(TEXMEX_URLS)}")
    data_dir = Path(data_dir)
    target = data_dir / name
    if (target / f"{name}_base.fvecs").exists():
        return target
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / f"{name}.tar.gz"
    if not archive.exists():
        tmp = archive.with_suffix(".part")
        urllib.request.urlretrieve(TEXMEX_URLS[name], tmp)
        tmp.replace(archive)
    with tarfile.open(archive) as tar:
        tar.extractall(data_dir, filter="data")
    if not (target / f"{name}_base.fvecs").exists():
        raise FileNotFoundError(f"extraction did not produce {target / (name + '_base.fvecs')}")
    return target


# ---- synthetic data ----------------------------------------------------------------------


def make_clustered(
    n: int, dim: int, n_clusters: int = 64, cluster_std: float = 1.0, seed: int = 0
) -> np.ndarray:
    """Gaussian blobs with centres drawn from N(0, 10^2). Real embeddings look more like this."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0.0, 10.0, size=(n_clusters, dim))
    labels = rng.integers(0, n_clusters, size=n)
    x = centres[labels] + rng.normal(0.0, cluster_std, size=(n, dim))
    return x.astype(np.float32)


def make_uniform(n: int, dim: int, seed: int = 0) -> np.ndarray:
    """Uniform in the unit hypercube: the hard case for ANN (no structure to exploit)."""
    return np.random.default_rng(seed).random((n, dim), dtype=np.float32)


def split_holdout(
    x: np.ndarray, n_queries: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Split rows into (base, queries) with no overlap. Queries are a seeded random sample."""
    if not 0 < n_queries < x.shape[0]:
        raise ValueError(f"n_queries must be in (0, {x.shape[0]}), got {n_queries}")
    perm = np.random.default_rng(seed).permutation(x.shape[0])
    q_rows, b_rows = np.sort(perm[:n_queries]), np.sort(perm[n_queries:])
    return np.ascontiguousarray(x[b_rows]), np.ascontiguousarray(x[q_rows])


# ---- named datasets ----------------------------------------------------------------------


def load_dataset(
    name: str,
    data_dir: str | Path = "data",
    n_base: int | None = None,
    n_queries: int | None = None,
    **params: object,
) -> Dataset:
    """Load a dataset by name.

    Names: ``siftsmall``, ``sift``, ``synthetic-clustered``, ``synthetic-uniform``.
    ``n_base`` takes the first n base vectors (official ground truth is then dropped);
    ``n_queries`` takes the first n queries (official ground truth rows are kept, still valid).
    """
    if name in TEXMEX_URLS:
        return _load_texmex(name, Path(data_dir), n_base, n_queries)
    if name in ("synthetic-clustered", "synthetic-uniform"):
        return _load_synthetic(name, n_base, n_queries, **params)
    raise ValueError(f"unknown dataset {name!r}")


def _load_texmex(
    name: str, data_dir: Path, n_base: int | None, n_queries: int | None
) -> Dataset:
    root = download_texmex(name, data_dir)
    base_path = root / f"{name}_base.fvecs"
    d = int(np.fromfile(base_path, dtype=np.int32, count=1)[0])
    full_n = base_path.stat().st_size // (4 * (d + 1))
    base = read_fvecs(base_path, count=n_base)
    queries = read_fvecs(root / f"{name}_query.fvecs", count=n_queries)
    subset = n_base is not None and n_base < full_n
    gt = None if subset else read_ivecs(root / f"{name}_groundtruth.ivecs", count=n_queries)
    key = name + (f"-n{base.shape[0]}" if subset else "") + f"-q{queries.shape[0]}"
    return Dataset(
        name=key,
        base=base,
        queries=queries,
        metric=Metric.L2,
        gt_ids=gt,
        info={"source": name, "official_gt": gt is not None},
    )


def _load_synthetic(
    name: str, n_base: int | None, n_queries: int | None, **params: object
) -> Dataset:
    n_base = int(n_base or 10_000)
    n_queries = int(n_queries or 1_000)
    dim = int(params.get("dim", 128))  # type: ignore[arg-type]
    seed = int(params.get("seed", 0))  # type: ignore[arg-type]
    metric = Metric.parse(str(params.get("metric", "l2")))
    total = n_base + n_queries
    if name == "synthetic-clustered":
        n_clusters = int(params.get("n_clusters", 64))  # type: ignore[arg-type]
        x = make_clustered(total, dim, n_clusters=n_clusters, seed=seed)
        extra = f"-c{n_clusters}"
    else:
        x = make_uniform(total, dim, seed=seed)
        extra = ""
    base, queries = split_holdout(x, n_queries, seed=seed)
    key = f"{name}-n{n_base}-q{n_queries}-d{dim}{extra}-s{seed}-{metric.value}"
    return Dataset(name=key, base=base, queries=queries, metric=metric, info={"source": name})
