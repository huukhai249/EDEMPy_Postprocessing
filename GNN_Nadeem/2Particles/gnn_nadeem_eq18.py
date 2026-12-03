#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Nadeem et al. (2023), Eq. (18): generalized nearest-neighbor mixing.

Binary AM/CB system, exact all-particle k-nearest-neighbor evaluation in 3D.
The EDEMpy import is deliberately deferred so pure numerical tests work without EDEM.
Requires Python 3.8+, numpy, scipy; matplotlib optional for plots.

Important: neighbors are selected by center-to-center Euclidean distance,
NOT by EDEM contact/bond or particle surface distance.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

LOGGER = logging.getLogger("GNN")
ParticleSelector = Union[str, int]


@dataclass(frozen=True)
class Settings:
    start_time: float = 0.8
    end_time: float = 14.0
    k_neighbors: int = 12
    am_type: ParticleSelector = "AM"
    cb_type: ParticleSelector = "CB_SubParticle"
    batch_size: int = 20000
    workers: int = 8
    make_plots: bool = True


def parse_selector(value: Any) -> ParticleSelector:
    """Accept a human-readable particle type name or an integer EDEM type index."""
    if isinstance(value, (int, np.integer)):
        return int(value)
    raw = str(value).strip().strip('"\'')
    if not raw:
        raise ValueError("Particle type selector cannot be empty")
    if re.fullmatch(r"[0-9]+", raw):
        return int(raw)
    return raw


def _bool(value: str) -> bool:
    val = value.strip().lower()
    if val in ("yes", "true", "y", "1", "on"):
        return True
    if val in ("no", "false", "n", "0", "off"):
        return False
    raise ValueError("Invalid boolean value: {!r}".format(value))


def _setting_key(raw: str) -> Optional[str]:
    """Recognize both the original two-line file and a safer key=value file."""
    s = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    aliases = {
        "analysis_start_time_s": "start_time", "analysis_start_time": "start_time",
        "start_time": "start_time",
        "analysis_end_time_s": "end_time", "analysis_end_time": "end_time",
        "end_time": "end_time",
        "number_of_neigbor_particle": "k_neighbors",  # original spelling
        "number_of_neighbor_particle": "k_neighbors",
        "number_of_neighbor_particles": "k_neighbors",
        "k_neighbors": "k_neighbors", "n_nb": "k_neighbors",
        "generate_plots": "make_plots", "plot": "make_plots",
        "plots": "make_plots", "make_plots": "make_plots",
        "am_type": "am_type", "particle_a": "am_type",
        "cb_type": "cb_type", "particle_b": "cb_type",
        "batch_size": "batch_size", "workers": "workers",
    }
    return aliases.get(s)


def read_settings(path: Union[str, Path]) -> Settings:
    """Parse the user's 2026 two-line settings format OR modern key=value format.

    Unknown keys raise errors rather than being silently interpreted as numbers.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Settings file not found: {}".format(path))
    lines = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        raw = raw.split("#", 1)[0].strip()
        if raw:
            lines.append(raw)
    values: Dict[str, str] = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if "=" in line:
            raw_key, raw_value = line.split("=", 1)
            key = _setting_key(raw_key)
            if key is None:
                raise ValueError("Unknown settings key: {!r}".format(raw_key))
            value = raw_value.strip()
            i += 1
        else:
            key = _setting_key(line)
            if key is None:
                raise ValueError("Unknown settings label: {!r}".format(line))
            if i + 1 >= len(lines):
                raise ValueError("Missing value for setting {!r}".format(line))
            value = lines[i + 1]
            i += 2
        if key in values:
            raise ValueError("Duplicate settings key: {}".format(key))
        values[key] = value
    cfg = Settings(
        start_time=float(values.get("start_time", "0.8")),
        end_time=float(values.get("end_time", "14")),
        k_neighbors=int(values.get("k_neighbors", "12")),
        am_type=parse_selector(values.get("am_type", "AM")),
        cb_type=parse_selector(values.get("cb_type", "CB_SubParticle")),
        batch_size=int(values.get("batch_size", "20000")),
        workers=int(values.get("workers", "8")),
        make_plots=_bool(values.get("make_plots", "yes")),
    )
    validate_settings(cfg)
    return cfg


def validate_settings(cfg: Settings) -> None:
    if not np.isfinite(cfg.start_time) or not np.isfinite(cfg.end_time):
        raise ValueError("Start/end time must be finite")
    if cfg.end_time < cfg.start_time:
        raise ValueError("End time must be >= start time")
    if cfg.k_neighbors < 1:
        raise ValueError("k_neighbors must be >= 1")
    if cfg.batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if cfg.workers == 0 or cfg.workers < -1:
        raise ValueError("workers must be -1 (all CPUs) or a positive integer")
    if cfg.am_type == cfg.cb_type:
        raise ValueError("AM and CB must be different particle types")


def select_timesteps(times: Sequence[float], start: float, end: float) -> np.ndarray:
    """Return indices of SAVED frames in inclusive interval [start, end]."""
    arr = np.asarray(times, dtype=np.float64)
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        raise ValueError("EDEM timestepValues must be a 1D finite array")
    if arr.size > 1 and np.any(np.diff(arr) <= 0):
        raise ValueError("EDEM timestamps must be strictly increasing")
    # Small tolerance only for normal floating-point representation errors.
    tol = max(1e-12, 1e-12 * max(abs(start), abs(end)))
    return np.flatnonzero((arr >= start - tol) & (arr <= end + tol))


def _positions(arr: np.ndarray, label: str) -> np.ndarray:
    pos = np.asarray(arr, dtype=np.float64)
    if pos.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError("{} positions must be an (N,3) array; got {}".format(label, pos.shape))
    if not np.all(np.isfinite(pos)):
        raise ValueError("{} contains NaN or infinity coordinates".format(label))
    return np.ascontiguousarray(pos)


def gnn_eq18_from_cross_counts(
    cross_B_around_A: int,
    cross_A_around_B: int,
    n_A: int,
    n_B: int,
    k_effective: int,
) -> float:
    """Exact Nadeem et al. Eq. (18), condensed algebraically.

    M = (sum_{i in A} n_i^B/k)/N_B + (sum_{j in B} n_j^A/k)/N_A.
    Return nan when either species is absent (the binary index is undefined).
    """
    if n_A <= 0 or n_B <= 0 or k_effective <= 0:
        return float("nan")
    if cross_B_around_A < 0 or cross_A_around_B < 0:
        raise ValueError("Neighbor counts cannot be negative")
    if cross_B_around_A > n_A * k_effective or cross_A_around_B > n_B * k_effective:
        raise ValueError("Neighbor counts exceed the number of available slots")
    return float(
        cross_B_around_A / (k_effective * n_B)
        + cross_A_around_B / (k_effective * n_A)
    )


def calculate_frame(AM_positions: np.ndarray, CB_positions: np.ndarray,
                    k_neighbors: int = 12, batch_size: int = 20000,
                    workers: int = 8) -> Dict[str, Any]:
    """Calculate GNN for ALL particles, with bounded per-query RAM usage.

    Neighbor distance: Euclidean distance between particle centers.
    Excludes the SAME ROW (not all zero-distance points); ensures exactly k
    distinct neighbor row IDs even for coincident particle coordinates.
    Equal-distance ties may have different choices on different SciPy versions.
    """
    from scipy.spatial import cKDTree  # not needed until numerical calculation
    a = _positions(AM_positions, "AM")
    b = _positions(CB_positions, "CB")
    n_A, n_B = len(a), len(b)
    n = n_A + n_B
    if k_neighbors < 1 or batch_size < 1 or workers == 0 or workers < -1:
        raise ValueError("Invalid k_neighbors, batch_size, or workers")
    if n_A == 0 or n_B == 0:
        return {"n_AM": n_A, "n_CB": n_B, "n_total": n,
                "k_requested": k_neighbors, "k_effective": 0,
                "sum_CB_neighbors_of_AM": 0, "sum_AM_neighbors_of_CB": 0,
                "mean_CB_fraction_around_AM": float("nan"),
                "mean_AM_fraction_around_CB": float("nan"),
                "gnn_eq18": float("nan"), "random_reference": float("nan"),
                "status": "missing_species"}
    k = min(k_neighbors, n - 1)
    # One tree for the complete particle population at a timestep.
    positions = np.concatenate((a, b), axis=0)
    species = np.empty(n, dtype=np.uint8)
    species[:n_A] = 0
    species[n_A:] = 1
    tree = cKDTree(positions)
    ab, ba = 0, 0
    for start in range(0, n, batch_size):
        stop = min(n, start + batch_size)
        # Always ask k+1: self is normally the first result, but ties can move
        # self to any position or even exclude it from the returned set.
        neighbor_idx = tree.query(positions[start:stop], k=k + 1,
                                  workers=workers)[1]
        neighbor_idx = np.asarray(neighbor_idx, dtype=np.intp)
        if neighbor_idx.ndim != 2 or neighbor_idx.shape != (stop - start, k + 1):
            raise RuntimeError("Unexpected cKDTree query result dimensions")
        if np.any(neighbor_idx < 0) or np.any(neighbor_idx >= n):
            raise RuntimeError("cKDTree returned an invalid index")
        current_rows = np.arange(start, stop, dtype=np.intp)
        not_self = neighbor_idx != current_rows[:, None]
        # Select the FIRST k NON-self indices from each row. Unlike boolean
        # masking + reshape, this works when the query omits self due to ties.
        take = not_self & (np.cumsum(not_self, axis=1) <= k)
        if not np.all(take.sum(axis=1) == k):
            raise RuntimeError("Could not find k non-self neighbors")
        neighbors = neighbor_idx[take].reshape(stop - start, k)
        nbr_species = species[neighbors]
        query_species = species[start:stop]
        local_A = query_species == 0
        local_B = ~local_A
        ab += int(np.count_nonzero(nbr_species[local_A] == 1))
        ba += int(np.count_nonzero(nbr_species[local_B] == 0))
    gnn = gnn_eq18_from_cross_counts(ab, ba, n_A, n_B, k)
    return {
        "n_AM": n_A, "n_CB": n_B, "n_total": n,
        "k_requested": k_neighbors, "k_effective": k,
        "sum_CB_neighbors_of_AM": ab, "sum_AM_neighbors_of_CB": ba,
        "mean_CB_fraction_around_AM": ab / (n_A * k),
        "mean_AM_fraction_around_CB": ba / (n_B * k),
        "gnn_eq18": gnn,
        # Exact expected value if species labels are randomly permuted among
        # the same N fixed centers (without replacement); near 1 for large N.
        "random_reference": n / (n - 1),
        "status": "ok" if k == k_neighbors else "k_reduced_small_system",
    }


def add_derivative(rows: List[Dict[str, Any]]) -> None:
    """Derivative against actual saved timestamps. Undefined rows stay NaN."""
    if not rows:
        return
    times = np.array([r["time_s"] for r in rows], dtype=float)
    vals = np.array([r["gnn_eq18"] for r in rows], dtype=float)
    if len(rows) == 1:
        derivative = np.array([np.nan])
    else:
        edge_order = 2 if len(rows) >= 3 else 1
        derivative = np.gradient(vals, times, edge_order=edge_order)
    for row, value in zip(rows, derivative):
        row["dGNN_dt_per_s"] = float(value)


def get_particle_positions(deck: Any, timestep_index: int,
                           particle_type: ParticleSelector) -> np.ndarray:
    """Uses the documented EDEMpy 2023.1 timestep[...][type].getPositions()."""
    step = deck.timestep[timestep_index]
    try:
        particle_data = step.particle[particle_type]
        positions = particle_data.getPositions()
    except Exception as exc:
        raise RuntimeError(
            "Cannot read particle type {!r} at timestep {}. Verify the "
            "particle name/index via --list-types. Original error: {}".format(
                particle_type, timestep_index, exc)
        ) from exc
    return _positions(positions, "particle type {!r}".format(particle_type))


def inspect_particle_types(deck: Any) -> List[str]:
    """Best-effort type-name discovery using EDEMpy 2023-era deck metadata.

    Prefer readable particle names over raw HDF5 type indices.
    """
    candidates = (
        (lambda: deck.creatorData[0], "particleNames"),
        (lambda: deck.timestep[0], "particleNames"),
        (lambda: deck.timestep[0], "h5ParticleTypes"),
    )
    for owner, attr in candidates:
        try:
            value = getattr(owner(), attr, None)
            if value is not None:
                names = list(value)
                if names:
                    return [str(name) for name in names]
        except Exception:
            pass
    return []


def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        raise ValueError("No rows to write")
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["frame_index", "time_s", "n_AM", "n_CB", "n_total",
               "k_requested", "k_effective", "sum_CB_neighbors_of_AM",
               "sum_AM_neighbors_of_CB", "mean_CB_fraction_around_AM",
               "mean_AM_fraction_around_CB", "gnn_eq18", "random_reference",
               "dGNN_dt_per_s", "status"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _write_plot(rows: List[Dict[str, Any]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.array([r["time_s"] for r in rows])
    y = np.array([r["gnn_eq18"] for r in rows])
    dydt = np.array([r["dGNN_dt_per_s"] for r in rows])
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(x, y, lw=1.8, label="GNN — Nadeem Eq. (18)")
    axes[0].plot(x, [r["random_reference"] for r in rows],
                 ls="--", lw=1.0, label="Random-label expected value")
    axes[0].set_ylabel("GNN index")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(x, dydt, lw=1.6)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("dGNN/dt (1/s)")
    axes[1].grid(alpha=0.25)
    fig.suptitle("Binary AM–CB Generalized Nearest Neighbor Mixing Index")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def analyze_deck(dem_path: Union[str, Path], settings: Settings,
                 output_dir: Union[str, Path], DeckClass: Any = None) -> List[Dict[str, Any]]:
    """Analyze only saved frames within [start_time, end_time].

    Opens EDEM .dem in READ-ONLY mode; injected DeckClass permits independent tests.
    """
    validate_settings(settings)
    dem_path = Path(dem_path)
    output_dir = Path(output_dir)
    if DeckClass is None:
        try:
            from edempy import Deck as DeckClass
        except ImportError as exc:
            raise RuntimeError("EDEMpy not installed. Use Altair EDEMpy Python environment.") from exc
    rows: List[Dict[str, Any]] = []
    with DeckClass(str(dem_path), mode="r") as deck:
        indices = select_timesteps(deck.timestepValues,
                                   settings.start_time, settings.end_time)
        if len(indices) == 0:
            raise ValueError("No saved EDEM frames in [{}, {}] s".format(
                settings.start_time, settings.end_time))
        values = np.asarray(deck.timestepValues, dtype=np.float64)
        LOGGER.info("Deck: %s | selected %s/%s frames in [%.6g, %.6g] s",
                    dem_path, len(indices), len(values),
                    settings.start_time, settings.end_time)
        for frame_index in indices:
            frame_index = int(frame_index)
            time_s = float(values[frame_index])
            am = get_particle_positions(deck, frame_index, settings.am_type)
            cb = get_particle_positions(deck, frame_index, settings.cb_type)
            result = calculate_frame(am, cb, settings.k_neighbors,
                                     settings.batch_size, settings.workers)
            result["frame_index"] = frame_index
            result["time_s"] = time_s
            rows.append(result)
            LOGGER.info("  Frame %d | t=%.6g | AM=%d CB=%d | GNN=%.8g | %s",
                        frame_index, time_s, result["n_AM"], result["n_CB"],
                        result["gnn_eq18"], result["status"])
    add_derivative(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "gnn_eq18_by_time.csv"
    _write_csv(rows, csv_path)
    LOGGER.info("Saved: %s", csv_path)
    # Explicit analysis provenance so impeller A/B results remain reproducible.
    meta = {
        "formula": "Nadeem et al. (2023) Eq. (18), binary GNN",
        "formula_expanded": "(sum_A(n_B_near_A/k)/N_B) + (sum_B(n_A_near_B/k)/N_A)",
        "neighbor_geometry": "3D Euclidean distance between particle center coordinates",
        "particle_representation": "Each EDEMpy particle position counts as one particle",
        "source_deck": str(dem_path.resolve()),
        "am_type": settings.am_type,
        "cb_type": settings.cb_type,
        "start_time_s": settings.start_time,
        "end_time_s": settings.end_time,
        "k_requested": settings.k_neighbors,
        "batch_size": settings.batch_size,
        "workers": settings.workers,
        "saved_timesteps_analyzed": len(rows),
        "reference": "https://doi.org/10.1016/j.apt.2022.103933",
        "numpy_version": np.__version__,
    }
    try:
        import scipy
        meta["scipy_version"] = scipy.__version__
    except ImportError:
        pass
    metadata_path = output_dir / "analysis_metadata.json"
    metadata_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Saved: %s", metadata_path)
    if settings.make_plots:
        try:
            image_path = output_dir / "gnn_eq18_plot.png"
            _write_plot(rows, image_path)
            LOGGER.info("Saved: %s", image_path)
        except ImportError:
            LOGGER.warning("Matplotlib missing; PNG plot was not generated")
    return rows


def list_deck_types(dem_path: Union[str, Path]) -> None:
    try:
        from edempy import Deck
    except ImportError as exc:
        raise RuntimeError("Cannot import EDEMpy") from exc
    with Deck(str(dem_path), mode="r") as deck:
        names = inspect_particle_types(deck)
        if names:
            LOGGER.info("Particle types (verify against Creator names):")
            for i, name in enumerate(names):
                LOGGER.info("  %d : %s", i, name)
        else:
            LOGGER.warning("This deck does not expose particleNames through common metadata. "
                           "Check type names in EDEM Creator or local EDEMpy help.")


def _replace_settings(base: Settings, args: argparse.Namespace) -> Settings:
    cfg = Settings(
        start_time=base.start_time if args.start is None else args.start,
        end_time=base.end_time if args.end is None else args.end,
        k_neighbors=base.k_neighbors if args.k is None else args.k,
        am_type=base.am_type if args.am is None else parse_selector(args.am),
        cb_type=base.cb_type if args.cb is None else parse_selector(args.cb),
        batch_size=base.batch_size if args.batch_size is None else args.batch_size,
        workers=base.workers if args.workers is None else args.workers,
        make_plots=base.make_plots if args.plots is None else _bool(args.plots),
    )
    validate_settings(cfg)
    return cfg


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Nadeem Eq.18 binary AM/CB GNN (EDEMpy)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--deck", type=Path, help="A single .dem file")
    group.add_argument("--folder", type=Path, help="Process all .dem files in folder")
    parser.add_argument("--recursive", action="store_true", help="Recurse into --folder")
    parser.add_argument("--settings", type=Path, help="Original or modern settings file")
    parser.add_argument("--am", help="AM particle type name or index")
    parser.add_argument("--cb", help="CB constituent particle type name or index")
    parser.add_argument("--k", type=int, help="Number of neighbors (default 12)")
    parser.add_argument("--start", type=float, help="Start time in seconds (inclusive)")
    parser.add_argument("--end", type=float, help="End time in seconds (inclusive)")
    parser.add_argument("--batch-size", type=int, help="KDTree query batch size")
    parser.add_argument("--workers", type=int, help="scipy cKDTree workers, -1 for all")
    parser.add_argument("--plots", choices=["yes", "no"], help="Generate PNG")
    parser.add_argument("--output", type=Path, help="Output folder (single-deck mode)")
    parser.add_argument("--list-types", action="store_true", help="List particle types instead")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.deck:
            decks = [args.deck]
        else:
            decks = sorted(args.folder.rglob("*.dem") if args.recursive
                           else args.folder.glob("*.dem"))
        if not decks:
            raise FileNotFoundError("No .dem files found")
        if args.list_types:
            for deck_path in decks:
                LOGGER.info("Deck: %s", deck_path)
                list_deck_types(deck_path)
            return 0
        if args.output and len(decks) != 1:
            raise ValueError("--output is only supported with --deck")
        # If --settings omitted, look beside each deck for the user's original file.
        for deck_path in decks:
            settings_file = args.settings
            if settings_file is None:
                auto = deck_path.parent / "GNNMixingIdx_settings.txt"
                if auto.is_file():
                    settings_file = auto
            base = read_settings(settings_file) if settings_file else Settings()
            settings = _replace_settings(base, args)
            out = args.output or deck_path.parent / (deck_path.stem + "_GNN_Nadeem")
            LOGGER.info("Settings: AM=%r CB=%r k=%d, batch=%d workers=%d",
                        settings.am_type, settings.cb_type, settings.k_neighbors,
                        settings.batch_size, settings.workers)
            analyze_deck(deck_path, settings, out)
        return 0
    except (ValueError, FileNotFoundError, RuntimeError, ImportError, OSError) as exc:
        LOGGER.error("Analysis failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
