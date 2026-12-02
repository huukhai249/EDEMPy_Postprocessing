#!/usr/bin/env python3
"""Optimized 3-type particle GNN mixing index calculation.

This script is based on GNN_Three_kindof_particles.py but uses
vectorized neighbor search and faster nearest-neighbor queries.

Features:
- Uses scipy.spatial.cKDTree if available for O(N log N) queries.
- Falls back to numpy brute-force neighbor search only if needed.
- Handles 3 particle types A/B/C and the original mixing index formula.
- Supports settings parsing from GNNMixingIdx_settings.txt.
- Saves CSV output and optional plot.
"""

from __future__ import annotations

import os
import re
import logging
import argparse
from typing import Optional, Tuple

import numpy as np
from edempy import Deck

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy.spatial import cKDTree as KDTree
    _KD_BACKEND = "scipy"
except Exception:
    KDTree = None
    _KD_BACKEND = None

logging.basicConfig(level=logging.INFO, format="%(message)s")


def parse_settings_file(path: str) -> Tuple[Optional[float], Optional[float], Optional[int], Optional[str]]:
    start_time = None
    end_time = None
    N_nb = None
    plots_raw = None

    if not os.path.exists(path):
        logging.warning("Settings file not found: %s", path)
        return start_time, end_time, N_nb, plots_raw

    try:
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()

        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
        if len(nums) >= 3:
            start_time = float(nums[0])
            end_time = float(nums[1])
            N_nb = int(float(nums[2]))

        plots_match = re.search(r"\b(yes|no|y|n)\b", text, flags=re.IGNORECASE)
        if plots_match:
            plots_raw = plots_match.group(1)
        else:
            explicit = re.search(r"(?:plots|plot)\s*[:=]\s*['\"]?(yes|no|y|n)['\"]?", text, flags=re.IGNORECASE)
            if explicit:
                plots_raw = explicit.group(1)
    except Exception as exc:
        logging.warning("Failed to parse settings file %s: %s", path, exc)

    return start_time, end_time, N_nb, plots_raw


def compute_neighbor_fractions(positions: np.ndarray, types_int: np.ndarray, N_nb: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = positions.shape[0]
    if N == 0:
        return np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=float)

    k = min(max(0, N - 1), max(0, N_nb))
    if k == 0:
        return np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=float)

    if _KD_BACKEND == "scipy" and KDTree is not None:
        tree = KDTree(positions)
        try:
            dist, indices = tree.query(positions, k=k + 1, n_jobs=-1)
        except TypeError:
            dist, indices = tree.query(positions, k=k + 1)
        indices = np.atleast_2d(indices)
        self_idx = np.arange(N)[:, None]
        mask = indices != self_idx
        neighbor_idx = indices[mask].reshape(N, k)
    else:
        logging.warning("No scipy KDTree backend available. Using brute-force search (O(N^2)).")
        diff = positions[:, None, :] - positions[None, :, :]
        dist_sq = np.sum(diff * diff, axis=2)
        np.fill_diagonal(dist_sq, np.inf)
        neighbor_idx = np.argpartition(dist_sq, k, axis=1)[:, :k]

    neighbor_types = types_int[neighbor_idx]
    counts_A = np.sum(neighbor_types == 0, axis=1)
    counts_B = np.sum(neighbor_types == 1, axis=1)
    counts_C = np.sum(neighbor_types == 2, axis=1)

    if k == 0:
        return np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=float)

    fractions_BC_of_A = np.zeros(0, dtype=float)
    fractions_AC_of_B = np.zeros(0, dtype=float)
    fractions_AB_of_C = np.zeros(0, dtype=float)

    type_mask_A = types_int == 0
    type_mask_B = types_int == 1
    type_mask_C = types_int == 2

    if np.any(type_mask_A):
        fractions_BC_of_A = (counts_B[type_mask_A] + counts_C[type_mask_A]) / float(k)
    if np.any(type_mask_B):
        fractions_AC_of_B = (counts_A[type_mask_B] + counts_C[type_mask_B]) / float(k)
    if np.any(type_mask_C):
        fractions_AB_of_C = (counts_A[type_mask_C] + counts_B[type_mask_C]) / float(k)

    return fractions_BC_of_A, fractions_AC_of_B, fractions_AB_of_C


def calculate_gnn_mixing_index(fractions_BC_of_A: np.ndarray, fractions_AC_of_B: np.ndarray, fractions_AB_of_C: np.ndarray, NA: int, NB: int, NC: int) -> float:
    if NA <= 0 or NB <= 0 or NC <= 0:
        logging.warning("One or more particle types are missing (A=%s, B=%s, C=%s). Returning 0.", NA, NB, NC)
        return 0.0

    sum_A = float(np.sum(fractions_BC_of_A)) if fractions_BC_of_A.size else 0.0
    sum_B = float(np.sum(fractions_AC_of_B)) if fractions_AC_of_B.size else 0.0
    sum_C = float(np.sum(fractions_AB_of_C)) if fractions_AB_of_C.size else 0.0

    NBC = NB + NC
    NAC = NA + NC
    NAB = NA + NB

    if NBC == 0 or NAC == 0 or NAB == 0:
        logging.warning("Invalid denominator in mixing index formula.")
        return 0.0

    gnn = sum_A / float(NBC) + sum_B / float(NAC) + sum_C / float(NAB)
    return gnn


def process_dem_file(dem_path: str, settings_path: str) -> None:
    logging.info("-------------------------------------------------------")
    logging.info("Loading: %s", dem_path)
    logging.info("-------------------------------------------------------")

    deck = Deck(dem_path)
    start_time, end_time, N_nb, plots_raw = parse_settings_file(settings_path)
    if start_time is None or end_time is None or N_nb is None:
        logging.warning("Missing or invalid settings; required: start_time, end_time, N_nb.")
        return

    logging.info("start_time: %s", start_time)
    logging.info("end_time: %s", end_time)
    logging.info("N_nb: %s", N_nb)
    logging.info("plots: %s", plots_raw)

    times = np.asarray(deck.timestepValues, dtype=float)
    if times.size == 0:
        logging.warning("No timestep values available.")
        return

    start_idx = int(np.abs(times - start_time).argmin())
    end_idx = int(np.abs(times - end_time).argmin())
    if end_idx <= start_idx:
        logging.warning("end_time does not come after start_time. Nothing to process.")
        return

    times_out = times[start_idx:end_idx]
    num_steps = len(times_out)
    gnn_values = np.zeros(num_steps, dtype=float)

    for out_idx, timestep_idx in enumerate(range(start_idx, end_idx)):
        time_val = times[timestep_idx]
        logging.info("Processing timestep: %d Time: %.6f s...", timestep_idx, time_val)

        positions_blocks = []
        types_blocks = []
        for ptype in deck.timestep[timestep_idx].h5ParticleTypes:
            num_particles = deck.timestep[timestep_idx].particle[ptype].numParticles
            if num_particles <= 0:
                continue

            positions = np.asarray(deck.timestep[timestep_idx].particle[ptype].getPositions(), dtype=float)
            positions_blocks.append(positions)
            if ptype == '0':
                types_blocks.append(np.zeros(num_particles, dtype=np.int8))
            elif ptype == '1':
                types_blocks.append(np.ones(num_particles, dtype=np.int8))
            else:
                types_blocks.append(np.full(num_particles, 2, dtype=np.int8))

        if not positions_blocks:
            logging.info("No particles at timestep %d.", timestep_idx)
            gnn_values[out_idx] = 0.0
            continue

        positions_all = np.vstack(positions_blocks)
        types_all = np.concatenate(types_blocks)
        NA = int(np.sum(types_all == 0))
        NB = int(np.sum(types_all == 1))
        NC = int(np.sum(types_all == 2))
        logging.info("Total particles: %d (A=%d, B=%d, C=%d)", positions_all.shape[0], NA, NB, NC)

        if positions_all.shape[0] <= 1:
            logging.info("Not enough particles to compute neighbors.")
            gnn_values[out_idx] = 0.0
            continue

        fractions_BC_of_A, fractions_AC_of_B, fractions_AB_of_C = compute_neighbor_fractions(positions_all, types_all, N_nb)
        gnn_values[out_idx] = calculate_gnn_mixing_index(fractions_BC_of_A, fractions_AC_of_B, fractions_AB_of_C, NA, NB, NC)

    base_name = os.path.splitext(os.path.basename(dem_path))[0]
    out_dir = os.path.dirname(dem_path)
    csv_path = os.path.join(out_dir, f"{base_name}_GNN_Mixing_Index_by_time.csv")
    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            fh.write("time,gnn_mixing_index\n")
            for t, val in zip(times_out, gnn_values):
                fh.write(f"{t:.9f},{val:.12g}\n")
        logging.info("Saved results to %s", csv_path)
    except Exception as exc:
        logging.warning("Failed to write CSV %s: %s", csv_path, exc)

    do_plots = isinstance(plots_raw, str) and plots_raw.strip().lower().startswith("y")
    if do_plots:
        try:
            plt.figure(figsize=(8, 4.5))
            plt.plot(times_out, gnn_values, marker='o', linestyle='-')
            plt.xlabel("Time (s)")
            plt.ylabel("GNN Mixing Index")
            plt.title(f"GNN Mixing Index vs Time ({base_name})")
            plt.grid(True)
            plt.tight_layout()
            png_path = os.path.join(out_dir, f"{base_name}_GNN_vs_time.png")
            plt.savefig(png_path, dpi=200)
            plt.close()
            logging.info("Saved plot to %s", png_path)
        except Exception as exc:
            logging.warning("Failed to save plot: %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize three-particle GNN mixing index calculation.")
    parser.add_argument("--root", default=".", help="Root directory to search for .dem files (default: current directory).")
    parser.add_argument("--settings", default="GNNMixingIdx_settings_three_particle.txt", help="Settings file name or path.")
    args = parser.parse_args()

    for root, _, files in os.walk(args.root):
        for file in files:
            if file.endswith(".dem"):
                dem_path = os.path.join(root, file)
                settings_path = args.settings if os.path.isabs(args.settings) else os.path.join(root, args.settings)
                process_dem_file(dem_path, settings_path)


if __name__ == "__main__":
    main()
