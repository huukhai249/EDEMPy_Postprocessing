#!/usr/bin/env python3
"""AM--CB contact-snapshot analysis for Altair EDEMpy 2023.1.

Only reads a .dem deck. No solver, contact model, or deck data is changed.

Definitions
-----------
* A contact record is one row returned by timestep.contact.surfSurf.getIds().
* C_AM-CB = number of AM--CB contact records / number of AM particles.
* f_contacted = fraction of AM particle IDs with >= 1 AM--CB contact record.
* P(k) = fraction of ALL AM particle IDs with k AM--CB contact records.
* contact-definition='overlap' additionally requires EDEM-reported normal overlap > 0.
  This is NOT independently verified geometric surface coverage.

IMPORTANT: A zero-length contact array can mean either zero contacts or that
Contacts (Particle--Particle) was NOT saved at the selected timestep.
The script cannot always distinguish those cases from the EDEMpy arrays.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np


@dataclass
class ContactResult:
    """Aggregate contact metrics at one saved EDEM timestep."""

    n_am: int
    n_cb: int
    total_pp_contacts: int
    am_cb_contacts: int
    contacted_am: int
    mean_contacts_per_am: float
    fraction_am_contacted: float
    maximum_contacts_per_am: int
    histogram: np.ndarray  # histogram[k] = number of AM with exactly k contacts
    sorted_am_ids: np.ndarray
    counts_per_am: np.ndarray  # aligned to sorted_am_ids

    def summary_row(self, timestep_index: int, time_s: float, definition: str) -> dict:
        return {
            "timestep_index": timestep_index,
            "sim_time_s": time_s,
            "definition": definition,
            "n_am": self.n_am,
            "n_cb_constituent_spheres": self.n_cb,
            "total_pp_contact_records": self.total_pp_contacts,
            "am_cb_contact_records": self.am_cb_contacts,
            "mean_am_cb_contacts_per_am": self.mean_contacts_per_am,
            "am_with_cb_contact": self.contacted_am,
            "fraction_am_contacted": self.fraction_am_contacted,
            "am_without_cb_contact": self.n_am - self.contacted_am,
            "max_contacts_on_one_am": self.maximum_contacts_per_am,
        }


def _ids_1d(values: Any, label: str) -> np.ndarray:
    """Validate particle ID data and retain exact integer identities."""
    arr = np.asarray(values)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(f"{label}: expected 1D IDs, got shape {arr.shape}")
    if arr.size == 0:
        return np.empty(0, dtype=np.int64)
    if arr.dtype.kind not in "iu":
        raise ValueError(f"{label}: IDs must be integers, not {arr.dtype}")
    if arr.dtype.kind == "u" and arr.size and np.max(arr) > np.iinfo(np.int64).max:
        raise ValueError(f"{label}: ID exceeds signed 64-bit range")
    return np.asarray(arr, dtype=np.int64)


def _pairs_2d(values: Any) -> np.ndarray:
    arr = np.asarray(values)
    if arr.size == 0:
        # EDEMpy may return [] instead of an explicit (0, 2) matrix.
        return np.empty((0, 2), dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"contact pairs: expected an (N, 2) array, got {arr.shape}")
    if arr.dtype.kind not in "iu":
        raise ValueError("contact pairs: particle IDs must have integer dtype")
    if arr.dtype.kind == "u" and np.max(arr) > np.iinfo(np.int64).max:
        raise ValueError("contact pairs: ID exceeds signed 64-bit range")
    return np.asarray(arr, dtype=np.int64)


def _sorted_unique(values: Any, label: str) -> np.ndarray:
    ids = np.sort(_ids_1d(values, label))
    if len(ids) > 1 and np.any(ids[1:] == ids[:-1]):
        raise ValueError(f"{label}: duplicate IDs found in particle type")
    return ids


def _membership(sorted_values: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Vectorized membership with bounded temporary memory, sorted IDs only."""
    if not len(sorted_values):
        return np.zeros(query.shape, dtype=bool)
    ind = np.searchsorted(sorted_values, query)
    return (ind < len(sorted_values)) & (sorted_values[np.minimum(ind, len(sorted_values)-1)] == query)


def analyze_snapshot(
    am_ids: Any,
    cb_ids: Any,
    pp_contact_pairs: Any,
    *,
    contact_definition: str = "detected",
    normal_overlaps: Optional[Any] = None,
    chunk_size: int = 500_000,
) -> ContactResult:
    """Calculate AM--CB contact statistics from ONE saved snapshot.

    This routine does not need EDEMpy and is therefore independently testable.
    CB means the constituent particle type (CB_SubParticle), not a count of
    tetrahedral meta-particle clusters.

    Parameters
    ----------
    contact_definition : {'detected', 'overlap'}
        'detected': include all rows EDEM reports as live surfSurf contacts.
        'overlap': require EDEM-reported getNormalOverlap() > 0 for each row.
        Interpretation depends on EDEM contact-radius conventions.
    """
    if contact_definition not in {"detected", "overlap"}:
        raise ValueError("contact_definition must be 'detected' or 'overlap'")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    am = _sorted_unique(am_ids, "AM IDs")
    cb = _sorted_unique(cb_ids, "CB IDs")
    if len(am) == 0:
        raise ValueError("No AM particle IDs at timestep: choose a saved frame after filling")
    # Important for correct bi-directional matching; this is an integrity check.
    if np.intersect1d(am, cb, assume_unique=True).size:
        raise ValueError("AM and CB particle ID sets overlap: particle types/IDs invalid")

    pairs = _pairs_2d(pp_contact_pairs)
    overlaps = None
    if contact_definition == "overlap":
        if normal_overlaps is None:
            raise ValueError("contact_definition='overlap' requires normal_overlaps")
        overlaps = np.asarray(normal_overlaps).reshape(-1)
        if len(overlaps) != len(pairs):
            raise ValueError("Normal overlaps and contact IDs have different lengths")
        if not np.issubdtype(overlaps.dtype, np.number):
            raise ValueError("Normal overlaps must be numerical")
        if not np.all(np.isfinite(overlaps)):
            raise ValueError("Normal overlaps contain NaN or infinity")

    counts = np.zeros(len(am), dtype=np.int64)
    for offset in range(0, len(pairs), chunk_size):
        chunk = pairs[offset:offset+chunk_size]
        first, second = chunk[:, 0], chunk[:, 1]
        a_first, a_second = _membership(am, first), _membership(am, second)
        c_first, c_second = _membership(cb, first), _membership(cb, second)
        direct = a_first & c_second
        reverse = c_first & a_second
        if overlaps is not None:
            positive = overlaps[offset:offset+len(chunk)] > 0.0
            direct &= positive
            reverse &= positive
        am_endpoints = np.concatenate((first[direct], second[reverse]))
        if am_endpoints.size:
            # For valid matches, searchsorted(am, endpoint) gives exact AM index.
            target_indices = np.searchsorted(am, am_endpoints)
            counts += np.bincount(target_indices, minlength=len(am))

    total = int(counts.sum())
    contacted = int(np.count_nonzero(counts))
    hist = np.bincount(counts)
    return ContactResult(
        n_am=len(am),
        n_cb=len(cb),
        total_pp_contacts=len(pairs),
        am_cb_contacts=total,
        contacted_am=contacted,
        mean_contacts_per_am=total / len(am),
        fraction_am_contacted=contacted / len(am),
        maximum_contacts_per_am=int(counts.max()),
        histogram=hist,
        sorted_am_ids=am,
        counts_per_am=counts,
    )


def _particle_ids(timestep: Any, particle_name: str) -> np.ndarray:
    try:
        return timestep.particle[particle_name].getIds()
    except Exception as err:
        raise RuntimeError(
            f"Cannot read particle type {particle_name!r}. Check the names shown "
            f"by --list-types (CB should be constituent spheres, not CB_tetra). "
            f"Original error: {err}"
        ) from err


def analyze_edem_timestep(deck: Any, timestep_index: int, am_name: str,
                          cb_name: str, definition: str, chunk_size: int = 500_000) -> ContactResult:
    """Thin EDEMpy adapter: all core computations stay in analyze_snapshot."""
    t = deck.timestep[timestep_index]
    am_ids = _particle_ids(t, am_name)
    cb_ids = _particle_ids(t, cb_name)
    try:
        surf = t.contact.surfSurf
        contact_ids = surf.getIds()
        overlaps = surf.getNormalOverlap() if definition == "overlap" else None
    except Exception as err:
        raise RuntimeError(
            "EDEMpy could not read Particle--Particle Contacts from this saved "
            f"timestep. Check Simulator > Data Save > Contacts (Particle-Particle). {err}"
        ) from err
    return analyze_snapshot(am_ids, cb_ids, contact_ids,
                            contact_definition=definition,
                            normal_overlaps=overlaps, chunk_size=chunk_size)


def particle_names(deck: Any) -> Sequence[str]:
    """Read metadata only; no assumptions about meta-particle naming."""
    def normalize_name(item: Any) -> str:
        if isinstance(item, bytes):
            return item.decode("utf-8", errors="replace")
        return str(item)
    try:
        names = deck.particleNames
        if names is not None:
            return [normalize_name(x) for x in names]
    except (AttributeError, TypeError):
        pass
    try:
        return [normalize_name(x) for x in deck.creatorData[0].particleNames]
    except (AttributeError, KeyError, IndexError, TypeError):
        return []


def _time_value(deck: Any, index: int) -> float:
    try:
        return float(deck.timestepValues[index])
    except (AttributeError, IndexError, KeyError, TypeError):
        return float("nan")


def select_indices(deck: Any, *, first_index: int = 0, last_index: Optional[int] = None,
                   every: int = 1, first_time: Optional[float] = None,
                   last_time: Optional[float] = None,
                   only_last: bool = False) -> list[int]:
    n = int(deck.numTimesteps)
    if n <= 0:
        raise ValueError("Deck contains no saved timesteps")
    if every <= 0:
        raise ValueError("--every must be positive")
    if first_index < 0:
        raise ValueError("--first-index must be nonnegative")
    if only_last:
        return [n - 1]
    max_index = n - 1 if last_index is None else min(last_index, n - 1)
    if max_index < first_index:
        raise ValueError("No timesteps in selected index range")
    chosen = list(range(first_index, max_index + 1, every))
    if first_time is not None or last_time is not None:
        values = getattr(deck, "timestepValues", None)
        if values is None:
            raise ValueError("Deck provides no timestepValues; use --first-index instead")
        chosen = [idx for idx in chosen
                  if (first_time is None or float(values[idx]) >= first_time)
                  and (last_time is None or float(values[idx]) <= last_time)]
    if not chosen:
        raise ValueError("No timesteps match selected range")
    return chosen


SUMMARY_FIELDS = [
    "timestep_index", "sim_time_s", "definition", "n_am", "n_cb_constituent_spheres",
    "total_pp_contact_records", "am_cb_contact_records", "mean_am_cb_contacts_per_am",
    "am_with_cb_contact", "fraction_am_contacted", "am_without_cb_contact",
    "max_contacts_on_one_am",
]
HISTOGRAM_FIELDS = ["timestep_index", "sim_time_s", "contacts_per_am_k", "n_am", "fraction_p_k"]


def write_results(deck: Any, indices: Sequence[int], output_dir: Path,
                  am_name: str, cb_name: str, definition: str, chunk_size: int,
                  save_last_am_csv: bool = False, error_on_all_zero: bool = False,
                  expected_last_count: Optional[int] = None) -> list[dict]:
    """Stream summary and P(k) results to CSV, with optional final per-ID CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "am_cb_summary.csv"
    histogram_path = output_dir / "am_cb_Pk.csv"
    summaries = []
    last_result = None
    last_idx = None

    with summary_path.open("w", newline="", encoding="utf-8-sig") as sfile, \
         histogram_path.open("w", newline="", encoding="utf-8-sig") as hfile:
        s_writer = csv.DictWriter(sfile, fieldnames=SUMMARY_FIELDS)
        h_writer = csv.DictWriter(hfile, fieldnames=HISTOGRAM_FIELDS)
        s_writer.writeheader()
        h_writer.writeheader()
        for idx in indices:
            result = analyze_edem_timestep(deck, idx, am_name, cb_name, definition, chunk_size)
            t = _time_value(deck, idx)
            row = result.summary_row(idx, t, definition)
            s_writer.writerow(row)
            summaries.append(row)
            for k, count in enumerate(result.histogram):
                if count:  # omit zero-population k values to avoid bloating the file
                    h_writer.writerow({"timestep_index": idx, "sim_time_s": t,
                                       "contacts_per_am_k": k, "n_am": int(count),
                                       "fraction_p_k": float(count) / result.n_am})
            last_result, last_idx = result, idx
            print(f"frame={idx}  t={t:.6g}s  N_AM={result.n_am:,} "
                  f"AM-CB contacts={result.am_cb_contacts:,} "
                  f"contacted AM={result.fraction_am_contacted:.3%}")

    if expected_last_count is not None and last_result.am_cb_contacts != expected_last_count:
        raise AssertionError(
            f"Last frame AM-CB count = {last_result.am_cb_contacts}, "
            f"but expected {expected_last_count} from Analyst. Check definitions "
            "and whether the same saved timestep was compared."
        )
    if any(x["total_pp_contact_records"] == 0 for x in summaries) and any(
        x["total_pp_contact_records"] > 0 for x in summaries
    ):
        msg = ("Some saved frames contain zero total P-P contact records while "
               "others contain contacts. This may indicate Partial Saves without "
               "Contacts (Particle-Particle). Do not interpret these zero frames "
               "as physical mixing results without verifying the Data Save settings.")
        warnings.warn(msg, RuntimeWarning)
        print("WARNING:", msg, file=sys.stderr)
    if all(x["am_cb_contact_records"] == 0 for x in summaries):
        message = (
            "All selected frames report ZERO AM--CB contacts. It may be real, "
            "or the deck may NOT contain saved P-P Contacts at those frames. "
            "Check EDEM Selective Save / Full Save before interpreting zeros."
        )
        if error_on_all_zero:
            raise RuntimeError(message)
        warnings.warn(message, RuntimeWarning)
        print("WARNING:", message, file=sys.stderr)

    if save_last_am_csv and last_result is not None:
        per_am_path = output_dir / "am_cb_per_AM_last.csv"
        with per_am_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["timestep_index", "AM_particle_ID", "n_CB_contact_records"])
            for pid, n in zip(last_result.sorted_am_ids, last_result.counts_per_am):
                writer.writerow([last_idx, int(pid), int(n)])
    metadata = {
        "particle_type_am": am_name,
        "particle_type_cb_constituent": cb_name,
        "definition": definition,
        "selected_timestep_indices": list(indices),
        "description": "P(k) counts ALL AM including zero-contact AM",
        "caveat": "Saved contact snapshots, NOT cumulative collision events or a measured surface coverage fraction",
    }
    with (output_dir / "analysis_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return summaries


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--deck", type=Path, required=True, help="Path to EDEM .dem deck")
    parser.add_argument("--am", default="AM", help="AM particle type name (default: AM)")
    parser.add_argument("--cb", default="CB_SubParticle",
                        help="CB constituent sphere particle type (default: CB_SubParticle)")
    parser.add_argument("--output", type=Path, default=Path("am_cb_contact_results"),
                        help="Output directory for CSV files")
    parser.add_argument("--list-types", action="store_true", help="Print particle names and quit")
    parser.add_argument("--last-only", action="store_true", help="Analyze last saved timestep only")
    parser.add_argument("--first-index", type=int, default=0)
    parser.add_argument("--last-index", type=int)
    parser.add_argument("--first-time", type=float, help="First simulation time in seconds")
    parser.add_argument("--last-time", type=float, help="Last simulation time in seconds")
    parser.add_argument("--every", type=int, default=1,
                        help="Analyze every Nth saved timestep (default 1)")
    parser.add_argument("--contact-definition", choices=("detected", "overlap"),
                        default="detected", help="overlap requires normal overlap > 0")
    parser.add_argument("--chunk-size", type=int, default=500_000)
    parser.add_argument("--per-am-last", action="store_true",
                        help="Also export contacts for EVERY AM ID at last selected frame (large CSV)")
    parser.add_argument("--error-on-all-zero", action="store_true",
                        help="Fail if all analyzed frames have zero AM--CB contacts")
    parser.add_argument("--expected-last-count", type=int,
                        help="Assert final AM-CB contact count equals a known Analyst value")
    args = parser.parse_args(argv)
    if not args.deck.is_file():
        parser.error(f"Deck file does not exist: {args.deck}")
    try:
        from edempy import Deck  # imported only for actual EDEM integration
    except ImportError as err:
        parser.error("EDEMpy is unavailable. Run using your EDEM 2023.1 Python environment. "
                     f"Original import error: {err}")

    with Deck(str(args.deck), mode="r") as deck:
        if args.list_types:
            names = particle_names(deck)
            print("Particle types in deck:")
            for name in names:
                print("  -", name)
            if not names:
                print("No particleNames metadata exposed. Consult EDEM Creator.")
            return 0
        names = particle_names(deck)
        if names:
            missing = [name for name in [args.am, args.cb] if name not in names]
            if missing:
                raise ValueError(f"Unknown particle types {missing}; available: {names}")
        indices = select_indices(deck, first_index=args.first_index,
                                 last_index=args.last_index, every=args.every,
                                 first_time=args.first_time, last_time=args.last_time,
                                 only_last=args.last_only)
        write_results(deck, indices, args.output, args.am, args.cb,
                      args.contact_definition, args.chunk_size,
                      save_last_am_csv=args.per_am_last,
                      error_on_all_zero=args.error_on_all_zero,
                      expected_last_count=args.expected_last_count)
    print("Finished. Files in:", args.output.resolve())
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, AssertionError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
