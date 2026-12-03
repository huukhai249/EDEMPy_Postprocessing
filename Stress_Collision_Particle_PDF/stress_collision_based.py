from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np



@dataclass(frozen=True)
class StressSettings:
    start_time: float
    end_time: float
    calc_stress_tensor: bool
    calc_stress_intensity: bool
    calc_average_collision_number: bool
    calc_collision_force: bool
    generate_plots: bool
    host_particle_material: str
    extract_data_time: float
    high_impact_threshold: float


@dataclass
class CollisionForceState:
    pair_keys: np.ndarray
    contact_positions: np.ndarray
    normal_force_magnitude: np.ndarray
    shear_force_magnitude: np.ndarray
    total_force_magnitude: np.ndarray


@dataclass(frozen=True)
class ParticleMetadata:
    particle_ids: np.ndarray
    particle_mass: np.ndarray
    source_ids: np.ndarray


@dataclass(frozen=True)
class HostTypeMetadata:
    particle_types: tuple[Any, ...]


def parse_bool(text: str) -> bool:
    value = text.strip().lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid yes/no setting: {text!r}")


def normalize_text(value: Any) -> str:
    return str(value).strip().lower()


def is_host_particle_type(particle_type: Any, particle_names: list[Any], host_material: str) -> bool:
    host_text = normalize_text(host_material)
    if not host_text:
        return False

    candidate_texts = {normalize_text(particle_type)}
    try:
        particle_index = int(particle_type)
    except (TypeError, ValueError):
        particle_index = None

    if particle_index is not None and 0 <= particle_index < len(particle_names):
        candidate_texts.add(normalize_text(particle_names[particle_index]))

    return host_text in candidate_texts


def find_nearest(array: np.ndarray, value: float) -> int:
    values = np.asarray(array, dtype=float)
    return int(np.abs(values - value).argmin())


def safe_mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else 0.0


def compute_overlap_duration(
    start_times: np.ndarray,
    end_times: np.ndarray,
    interval_start: float,
    interval_end: float,
) -> np.ndarray:
    start_times = np.asarray(start_times, dtype=float)
    end_times = np.asarray(end_times, dtype=float)
    return np.maximum(0.0, np.minimum(end_times, interval_end) - np.maximum(start_times, interval_start))


def count_started_collisions(start_times: np.ndarray, interval_start: float, interval_end: float) -> int:
    if interval_end <= interval_start:
        return 0

    start_times = np.asarray(start_times, dtype=float)
    if start_times.size == 0:
        return 0

    started_after_lower = start_times >= interval_start if interval_start <= 0.0 else start_times > interval_start
    started_before_upper = start_times <= interval_end
    return int(np.count_nonzero(started_after_lower & started_before_upper))


def aggregate_specific_energy(energy_values: np.ndarray, mass_values: np.ndarray) -> float:
    energy_values = np.asarray(energy_values, dtype=float)
    mass_values = np.asarray(mass_values, dtype=float)
    valid = mass_values > 0
    if not np.any(valid):
        return 0.0
    return float(np.sum(energy_values[valid]) / np.sum(mass_values[valid]))


EVENT_KEY_DTYPE = np.dtype([("first", "i8"), ("second", "i8"), ("start", "f8")])


def collision_event_keys(first, second, start):
    keys = np.empty(len(first), dtype=EVENT_KEY_DTYPE)
    keys["first"] = np.minimum(first, second)
    keys["second"] = np.maximum(first, second)
    keys["start"] = start
    return keys


def match_previous(current, current_positions, previous, previous_positions):
    """Match by unordered pair and recorded start time, then by position."""
    matches = np.full(len(current), -1, dtype=np.intp)
    if not len(current) or not len(previous):
        return matches

    order = np.argsort(previous, kind="stable")
    sorted_previous = previous[order]
    left = np.searchsorted(sorted_previous, current, side="left")
    right = np.searchsorted(sorted_previous, current, side="right")
    candidates = np.flatnonzero(left < right)
    if not candidates.size:
        return matches

    # Equal intervals identify records competing for the same previous rows.
    _, groups, counts = np.unique(left[candidates], return_inverse=True, return_counts=True)
    single = (counts[groups] == 1) & (right[candidates] - left[candidates] == 1)
    matches[candidates[single]] = order[left[candidates[single]]]

    ambiguous = candidates[~single]
    group_order = np.argsort(left[ambiguous], kind="stable")
    ambiguous = ambiguous[group_order]
    boundaries = np.flatnonzero(np.diff(left[ambiguous])) + 1
    for rows in np.split(ambiguous, boundaries):
        if not rows.size:
            continue
        prev = order[left[rows[0]]:right[rows[0]]]
        delta = previous_positions[prev, None, :] - current_positions[rows][None, :, :]
        distances = np.sum(delta * delta, axis=2)
        used_prev = set()
        for index in np.argsort(distances, axis=None, kind="stable"):
            p, c = np.unravel_index(index, distances.shape)
            if p not in used_prev and matches[rows[c]] < 0:
                matches[rows[c]] = prev[p]
                used_prev.add(p)
                if len(used_prev) == min(len(prev), len(rows)):
                    break
    return matches


def settings_to_pairs(lines: list[str]) -> dict[str, str]:
    cleaned = [line.strip() for line in lines if line.strip()]
    if len(cleaned) % 2 != 0:
        raise ValueError("Stress_settings.txt must contain key/value pairs.")
    pairs = dict(zip(cleaned[::2], cleaned[1::2]))
    if len(pairs) * 2 != len(cleaned):
        raise ValueError("Duplicate settings key")
    return pairs


def load_settings(settings_path: Path) -> StressSettings:
    with settings_path.open("r", encoding="utf-8-sig") as handle:
        pairs = settings_to_pairs(handle.readlines())

    settings = StressSettings(
        start_time=float(pairs["Analysis_start_time (s)"]),
        end_time=float(pairs["Analysis_end_time(s)"]),
        calc_stress_tensor=parse_bool(pairs["Stress tensor calculation"]),
        calc_stress_intensity=parse_bool(pairs["Stress intensity calculation"]),
        calc_average_collision_number=parse_bool(pairs["Average collision number following time"]),
        calc_collision_force=parse_bool(pairs["Collision force"]),
        generate_plots=parse_bool(pairs["Generate_plots?"]),
        host_particle_material=pairs["Host particle material name (m)"],
        extract_data_time=float(pairs["Extract time (s)"]),
        high_impact_threshold=float(pairs.get("High-impact event threshold (N)", "0.0")),
    )

    numeric = (settings.start_time, settings.end_time, settings.extract_data_time,
               settings.high_impact_threshold)
    if not np.all(np.isfinite(numeric)) or min(numeric) < 0:
        raise ValueError("Times and impact threshold must be finite and nonnegative")
    if not settings.start_time <= settings.extract_data_time <= settings.end_time:
        raise ValueError("Extract time must lie inside the analysis window")
    return settings


def write_collision_csv(path, columns):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for index in range(len(columns["collision_id"])):
            writer.writerow(
                value[index] if isinstance(value, np.ndarray) else value if index == 0 else ""
                for value in columns.values()
            )


STRESS_COMPONENTS = ("normal", "shear", "total")
COLLISION_STRESS_COLUMNS = (
    "normal_stress_value_per_collision",
    "shear_stress_value_per_collision",
    "stress_value_per_collision",
)


def particle_stress_at_extract(particle_ids, collision_columns):
    """Accumulate each event's scalar stress proxy on each present endpoint."""
    count = len(particle_ids)
    if collision_columns is None:
        return np.zeros(count, dtype=np.int64), np.zeros((3, count)), 0

    ends = np.concatenate((collision_columns["first_particle_id"],
                           collision_columns["second_particle_id"]))
    indices, valid = map_ids(particle_ids, ends)
    indices = indices[valid]
    n_collisions = np.bincount(indices, minlength=count)
    stress = np.empty((3, count))
    for result, column in zip(stress, COLLISION_STRESS_COLUMNS):
        values = np.asarray(collision_columns[column], dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError(f"Invalid stress proxy values in {column}")
        result[:] = np.bincount(indices, weights=np.tile(values, 2)[valid], minlength=count)
    return n_collisions, stress, int(np.count_nonzero(~valid))


def stress_pdf_rows(values, bins=50):
    """Yield the exact atom at zero and unconditional density for positive stress."""
    size = len(values)
    if not size:
        return
    zero_count = int(np.count_nonzero(values == 0.0))
    yield ("zero_mass", 0.0, 0.0, 0.0, zero_count, zero_count / size, "")
    if zero_count == size:
        return

    positive = values[values > 0.0]
    histogram, edges = np.histogram(positive, bins=bins, range=(0.0, float(positive.max())))
    for left, right, count in zip(edges[:-1], edges[1:], histogram):
        probability = count / size
        yield ("positive_bin", left, right, (left + right) / 2.0, count,
               probability, probability / (right - left))


def write_particle_stress_outputs(deck_path, output_stem, frame_time, particle_ids, detail):
    counts, stress, missing = particle_stress_at_extract(particle_ids, detail)
    actual_time = format_time_for_filename(frame_time)
    prefix = f"{output_stem}_particle_stress"
    table_path = deck_path.with_name(f"{prefix}_extracted_at_{actual_time}.csv")
    pdf_path = deck_path.with_name(f"{prefix}_pdf_at_{actual_time}.csv")
    with table_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time_s", "particle_id", "collision_count",
                         "normal_stress_sum_pa", "shear_stress_sum_pa", "total_stress_sum_pa"))
        writer.writerows((frame_time, pid, count, normal, shear, total)
                         for pid, count, normal, shear, total in zip(particle_ids, counts, *stress))
    with pdf_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time_s", "component", "record_type", "bin_left_pa",
                         "bin_right_pa", "bin_center_pa", "particle_count",
                         "probability", "density_per_pa"))
        for component, values in zip(STRESS_COMPONENTS, stress):
            writer.writerows((frame_time, component, *row) for row in stress_pdf_rows(values))
    if missing:
        print(f"Particle stress at {frame_time:g} s: {missing} collision endpoints "
              "are absent from the saved frame and are excluded from the histogram.")


def build_particle_metadata(timestep, previous, particle_ids_by_type, need_mass):
    ids = np.concatenate(list(particle_ids_by_type.values())) if particle_ids_by_type else np.empty(0, dtype=int)
    if previous is not None and np.array_equal(ids, previous.source_ids):
        return previous
    order = np.argsort(ids)
    masses = [np.asarray(timestep.particle[key].getMass(), dtype=float).reshape(-1)
              for key in particle_ids_by_type] if need_mass and ids.size else []
    mass = np.concatenate(masses)[order] if masses else np.empty(0, dtype=float)
    return ParticleMetadata(ids[order], mass, ids)


def compute_collision_area_from_radius(first_radius: np.ndarray, second_radius: np.ndarray, mode: str = "min") -> np.ndarray:
    first_radius = np.asarray(first_radius, dtype=float)
    second_radius = np.asarray(second_radius, dtype=float)

    if mode == "min":
        radius = np.minimum(first_radius, second_radius)
    elif mode == "mean":
        radius = 0.5 * (first_radius + second_radius)
    else:
        raise ValueError("mode must be 'min' or 'mean'")

    return np.pi * radius**2


def format_time_for_filename(value: float) -> str:
    text = f"{float(value):g}"
    return text.replace("-", "neg_").replace(".", "p")


def get_particle_angular_velocity_array(particle: Any) -> np.ndarray:
    method_names = (
        "getAngularVelocity",
        "getAngularVelocities",
        "getAngularVel",
        "getAngVel",
    )
    for method_name in method_names:
        method = getattr(particle, method_name, None)
        if callable(method):
            return np.asarray(method(), dtype=float)
    raise AttributeError(
        f"Could not find angular velocity getter on particle object. Tried: {', '.join(method_names)}"
    )


def angular_speed_magnitude(angular_velocity: np.ndarray) -> np.ndarray:
    angular_velocity = np.asarray(angular_velocity, dtype=float)
    if angular_velocity.size == 0:
        return np.array([], dtype=float)
    if angular_velocity.ndim == 1:
        return np.abs(angular_velocity)
    return np.linalg.norm(angular_velocity, axis=1)


def resolve_host_type_metadata(deck: Any, timestep_index: int, host_particle: str) -> HostTypeMetadata:
    timestep = deck.timestep[timestep_index]
    particle_names = list(getattr(timestep, "particleNames", []))
    matched_types = tuple(
        particle_type
        for particle_type in timestep.h5ParticleTypes
        if is_host_particle_type(particle_type, particle_names, host_particle)
    )
    if matched_types:
        return HostTypeMetadata(particle_types=matched_types)

    available_types: list[str] = []
    for particle_type in timestep.h5ParticleTypes:
        description = str(particle_type)
        try:
            particle_index = int(particle_type)
        except (TypeError, ValueError):
            particle_index = None

        if particle_index is not None and 0 <= particle_index < len(particle_names):
            description = f"{description} ({particle_names[particle_index]})"
        available_types.append(description)
    raise ValueError(
        f"Host particle host '{host_particle}' was not found in particle types: {available_types}"
    )


def host_rotation(timestep, metadata, particle_ids_by_type):
    if not metadata.particle_types:
        return np.empty(0, dtype=int), np.empty(0)
    ids, distances = [], []
    for key in metadata.particle_types:
        current_ids = particle_ids_by_type.get(key)
        if current_ids is None or not current_ids.size:
            continue
        particle = timestep.particle[key]
        radius = np.asarray(particle.getSphereRadii(), dtype=float).reshape(len(current_ids), -1)
        if radius.shape[1] != 1:
            raise ValueError("Host rotation requires a single radius per particle; define a host radius for multispheres.")
        ids.append(current_ids)
        distances.append(radius[:, 0] * angular_speed_magnitude(get_particle_angular_velocity_array(particle)))
    if not ids:
        return np.empty(0, dtype=int), np.empty(0)
    return np.concatenate(ids), np.concatenate(distances)


def map_ids(sorted_ids, ids):
    positions = np.searchsorted(sorted_ids, ids)
    valid = positions < sorted_ids.size
    valid[valid] &= sorted_ids[positions[valid]] == ids[valid]
    return positions, valid


def position_array(collision):
    getter = getattr(collision, "getPositions", None)
    if getter is None:
        getter = collision.getPosition
    return np.asarray(getter(), dtype=float).reshape(-1, 3)


def read_previous_state(timestep):
    collision = timestep.collision.surfSurf
    count = int(collision.getNumCollisions())
    if not count:
        return None
    keys = collision_event_keys(
        np.asarray(collision.getFirstIds()).reshape(count),
        np.asarray(collision.getSecondIds()).reshape(count),
        np.asarray(collision.getStartTime()).reshape(count),
    )
    normal = np.asarray(collision.getTotalNormalForce(), dtype=float).reshape(count, 3)
    shear = np.asarray(collision.getTotalTangentialForce(), dtype=float).reshape(count, 3)
    return CollisionForceState(keys, position_array(collision),
                               np.linalg.norm(normal, axis=1),
                               np.linalg.norm(shear, axis=1),
                               np.linalg.norm(normal + shear, axis=1))


def analyze_timestep(
    timestep, time_value, start_time_dt, settings, particle_metadata,
    host_type_metadata, particle_ids_by_type, host_totals, previous,
    extract=False,
):
    particle_ids = particle_metadata.particle_ids
    particle_mass = particle_metadata.particle_mass
    particle_count = particle_ids.size
    summary: dict[str, float] = {
        "time": time_value,
        "number_of_collisions": 0.0,
        "Ave_contact_duration_per_collision": 0.0,
        "total_collision_time": 0.0,
        "average_collision_time": 0.0,
        "collision_frequency": 0.0,
        "Ave_number_of_collisions_per_particle": 0.0,
        "Ave_TotalColForce_inSys_byCollision": 0.0,
        "Ave_Fcol_Max_per_collision": 0.0,
        "Max_Fcol_Max_per_collision": 0.0,
        "high_impact_event_fraction": 0.0,
        "Ave_SI_normal_per_collision": 0.0,
        "Ave_SI_shear_per_collision": 0.0,
        "Ave_SI_total_per_collision": 0.0,
        "Total_normal_specific_energy_by_collision": 0.0,
        "Total_shear_specific_energy_by_collision": 0.0,
        "Total_specific_energy_by_collision": 0.0,
        "Ave_SI_normal_per_particle": 0.0,
        "Ave_SI_shear_per_particle": 0.0,
        "Ave_SI_total_per_particle": 0.0,
        "Ave_normal_stress_value_per_collision": 0.0,
        "Ave_shear_stress_value_per_collision": 0.0,
        "Ave_stress_value_per_collision": 0.0,
        "Ave_normal_power_per_collision": 0.0,
        "Ave_shear_power_per_collision": 0.0,
        "Ave_power_per_collision": 0.0,
        "Total_normal_power_by_collision": 0.0,
        "Total_shear_power_by_collision": 0.0,
        "Total_power_by_collision": 0.0,
        "Ave_rotational_distance_per_host_particle": 0.0,
        "Ave_rotational_distance_total_per_host_particle": 0.0,
        "Ave_cumulative_contact_time_per_host_particle": 0.0,
    }

    collision = timestep.collision.surfSurf
    collision_count = int(collision.getNumCollisions())
    summary["number_of_collisions"] = collision_count
    delta_time = time_value - start_time_dt
    end_time_dt = time_value
    if collision_count:
        pid_st = np.asarray(collision.getFirstIds(), dtype=np.int64).reshape(-1)
        pid_nd = np.asarray(collision.getSecondIds(), dtype=np.int64).reshape(-1)
        start_time_col = np.asarray(collision.getStartTime(), dtype=float).reshape(-1)
        end_time_col = np.asarray(collision.getEndTimes(), dtype=float).reshape(-1)
        if any(len(arr) != collision_count for arr in (pid_st, pid_nd, start_time_col, end_time_col)):
            raise ValueError(f"Collision ID/time array length mismatch at t={time_value}")
        overlap_duration_per_collision = compute_overlap_duration(start_time_col, end_time_col, start_time_dt, end_time_dt)
        contact_duration_per_collision = np.maximum(0.0, end_time_col - start_time_col)
        summary["Ave_contact_duration_per_collision"] = safe_mean(contact_duration_per_collision)
        summary["total_collision_time"] = float(np.sum(overlap_duration_per_collision))
        summary["average_collision_time"] = safe_mean(overlap_duration_per_collision)
        new_collision_count = count_started_collisions(start_time_col, start_time_dt, end_time_dt)

        if delta_time > 0:
            summary["collision_frequency"] = new_collision_count / delta_time
        endpoints = np.concatenate((pid_st, pid_nd))
        if settings.calc_average_collision_number and particle_count:
            summary["Ave_number_of_collisions_per_particle"] = (
                np.count_nonzero(map_ids(particle_ids, endpoints)[1]) / particle_count
            )

        if settings.calc_collision_force or settings.calc_stress_tensor:
            normal = np.asarray(collision.getTotalNormalForce(), dtype=float).reshape(collision_count, 3)
            shear = np.asarray(collision.getTotalTangentialForce(), dtype=float).reshape(collision_count, 3)
            total_force = np.linalg.norm(normal + shear, axis=1)
        if settings.calc_collision_force:
            summary["Ave_TotalColForce_inSys_byCollision"] = safe_mean(total_force)
            peak = np.linalg.norm(
                np.asarray(collision.getMaxNormalForce(), dtype=float).reshape(collision_count, 3)
                + np.asarray(collision.getMaxTangentialForce(), dtype=float).reshape(collision_count, 3), axis=1
            )
            summary["Ave_Fcol_Max_per_collision"] = safe_mean(peak)
            summary["Max_Fcol_Max_per_collision"] = float(peak.max())
            summary["high_impact_event_fraction"] = float(np.mean(peak > settings.high_impact_threshold))

        if settings.calc_stress_intensity or settings.calc_stress_tensor:
            normal_energy = np.asarray(collision.getNormalEnergy(), dtype=float).reshape(collision_count)
            shear_energy = np.asarray(collision.getShearEnergy(), dtype=float).reshape(collision_count)
            total_energy = normal_energy + shear_energy

        if settings.calc_stress_intensity:
            indices, valid = map_ids(particle_ids, endpoints)
            if not np.all(valid):
                missing = np.unique(endpoints[~valid])[:10]
                raise ValueError(f"Collision IDs absent from particle data at t={time_value}: {missing}. "
                                 "Check whether those particles have already left the deck.")
            first, second = indices.reshape(2, collision_count)
            mass_first, mass_second = particle_mass[first], particle_mass[second]
            positive = (mass_first > 0) & (mass_second > 0)
            reduced = np.divide(mass_first * mass_second, mass_first + mass_second,
                                out=np.zeros_like(mass_first), where=positive)
            collision_si = {}
            for label, energy in zip(("normal", "shear", "total"),
                                     (normal_energy, shear_energy, total_energy)):
                si = np.divide(energy, reduced, out=np.zeros_like(energy), where=positive)
                summary[f"Ave_SI_{label}_per_collision"] = safe_mean(si[positive])
                key = f"Total_{label}_specific_energy_by_collision" if label != "total" else "Total_specific_energy_by_collision"
                summary[key] = aggregate_specific_energy(energy, reduced)
                # Linearity: sum E_p/m_p directly, without per-particle arrays.
                for masses in (mass_first, mass_second):
                    valid_mass = masses > 0
                    summary[f"Ave_SI_{label}_per_particle"] += (
                        0.5 * float(np.sum(energy[valid_mass] / masses[valid_mass])) / particle_count
                    )
                if extract:
                    collision_si[f"specific_energy_{label}_per_collision"] = si

    collision_extracted = None
    state = None
    if settings.calc_stress_tensor and collision_count:
        position = position_array(collision)
        if len(position) != collision_count:
            raise ValueError(f"Collision position array length mismatch at t={time_value}")
        keys = collision_event_keys(pid_st, pid_nd, start_time_col)
        force = (
            np.linalg.norm(normal, axis=1), np.linalg.norm(shear, axis=1), total_force
        )
        matches = (match_previous(keys, position, previous.pair_keys, previous.contact_positions)
                   if previous is not None else np.full(collision_count, -1, dtype=np.intp))
        matched = matches >= 0
        area = compute_collision_area_from_radius(
            np.asarray(collision.getFirstRadius()).reshape(collision_count),
            np.asarray(collision.getSecondRadius()).reshape(collision_count), mode="mean"
        )
        valid_area = (area > 0) & (overlap_duration_per_collision > 0)
        if extract:
            collision_extracted = {
                "time": time_value,
                "collision_id": np.arange(collision_count),
                "first_particle_id": pid_st,
                "second_particle_id": pid_nd,
                **(collision_si if settings.calc_stress_intensity else {
                    f"specific_energy_{label}_per_collision": np.zeros(collision_count)
                    for label in ("normal", "shear", "total")
                }),
                "collision_area": area,
            }
        prev_force = ((previous.normal_force_magnitude, previous.shear_force_magnitude,
                       previous.total_force_magnitude) if previous is not None else (None,) * 3)
        detail = {}
        for prefix, values, old, energy in zip(
            ("normal_", "shear_", ""), force, prev_force, (normal_energy, shear_energy, total_energy)
        ):
            summed = values.copy()
            if old is not None:
                summed[matched] += old[matches[matched]]
            # For positive overlap, duration cancels algebraically in C10/C11.
            stress = np.divide(0.5 * summed, area, out=np.zeros_like(summed), where=valid_area)
            summary[f"Ave_{prefix}stress_value_per_collision"] = safe_mean(stress)
            summary[f"Ave_{prefix}power_per_collision"] = safe_mean(energy) / delta_time if delta_time else 0.0
            summary[f"Total_{prefix}power_by_collision"] = float(np.sum(energy)) / delta_time if delta_time else 0.0
            if extract:
                detail[f"{prefix or 'total_'}force_magnitude_per_collision"] = values
                detail[f"{prefix}stress_value_per_collision"] = stress
                detail[f"{prefix}power_per_collision"] = energy / delta_time if delta_time else np.zeros_like(energy)
        if extract:
            for suffix, prefixes in (
                ("force_magnitude_per_collision", ("normal_", "shear_", "total_")),
                ("stress_value_per_collision", ("normal_", "shear_", "")),
                ("power_per_collision", ("normal_", "shear_", "")),
            ):
                for prefix in prefixes:
                    collision_extracted[prefix + suffix] = detail[prefix + suffix]
        state = CollisionForceState(keys, position, *force)

    host_ids, rotational_speed = host_rotation(timestep, host_type_metadata, particle_ids_by_type)
    if host_ids.size:
        distance = rotational_speed * delta_time
        summary["Ave_rotational_distance_per_host_particle"] = safe_mean(distance)
        if collision_count:
            # Test membership against the smaller host array, omitting inactive hosts from updates.
            in_contact = np.isin(host_ids, endpoints)
            if np.any(in_contact):
                total_distance = total_time = 0.0
                for host_id, step_distance in zip(host_ids[in_contact], distance[in_contact]):
                    key = int(host_id)
                    prior_distance, prior_time = host_totals.get(key, (0.0, 0.0))
                    updated = (prior_distance + float(step_distance), prior_time + delta_time)
                    host_totals[key] = updated
                    total_distance += updated[0]
                    total_time += updated[1]
                count = np.count_nonzero(in_contact)
                summary["Ave_rotational_distance_total_per_host_particle"] = total_distance / count
                summary["Ave_cumulative_contact_time_per_host_particle"] = total_time / count
    return summary, collision_extracted, state


SUMMARY_COLUMNS = (
    "time",
    "number_of_collisions",
    "Ave_number_of_collisions_per_particle",
    "Ave_contact_duration_per_collision",
    "total_collision_time",
    "average_collision_time",
    "collision_frequency",
    "Ave_TotalColForce_inSys_byCollision",
    "Ave_Fcol_Max_per_collision",
    "Max_Fcol_Max_per_collision",
    "high_impact_event_fraction",
    "Ave_SI_normal_per_collision",
    "Ave_SI_shear_per_collision",
    "Ave_SI_total_per_collision",
    "Total_normal_specific_energy_by_collision",
    "Total_shear_specific_energy_by_collision",
    "Total_specific_energy_by_collision",
    "Ave_SI_normal_per_particle",
    "Ave_SI_shear_per_particle",
    "Ave_SI_total_per_particle",
    "Ave_normal_stress_value_per_collision",
    "Ave_shear_stress_value_per_collision",
    "Ave_stress_value_per_collision",
    "Ave_normal_power_per_collision",
    "Ave_shear_power_per_collision",
    "Ave_power_per_collision",
    "Total_normal_power_by_collision",
    "Total_shear_power_by_collision",
    "Total_power_by_collision",
    "Ave_rotational_distance_per_host_particle",
    "Ave_rotational_distance_total_per_host_particle",
    "Ave_cumulative_contact_time_per_host_particle",
)


def write_plots(path, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = (
        ("collision_frequency", "Collision frequency (1/s)"),
        ("Ave_stress_value_per_collision", "Mean stress proxy (Pa)"),
        ("Total_power_by_collision", "Collision power proxy (W)"),
    )
    times = [row["time"] for row in rows]
    figure, axes = plt.subplots(len(series), 1, sharex=True, figsize=(9, 8))
    for axis, (key, label) in zip(axes, series):
        axis.plot(times, [row[key] for row in rows])
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("Time (s)")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


STAGE_LABELS = {"binary": "AM_CB", "binder": "AM_CB_Binder"}


def process_dem_file(
    dem_path: Path, settings: StressSettings, deck_class=None, *,
    stage=None, binder_start=None,
) -> None:
    if binder_start is not None and (not np.isfinite(binder_start) or binder_start < 0):
        raise ValueError("Binder start time must be finite and nonnegative")
    output_stem = (f"{dem_path.stem}_{STAGE_LABELS[stage]}"
                   if stage is not None else dem_path.stem)
    if deck_class is None:
        from edempy import Deck
        deck_class = Deck
    if settings.generate_plots:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("Matplotlib unavailable; CSV output will still be written.")
            plot_enabled = False
        else:
            plot_enabled = True
    else:
        plot_enabled = False

    summary_path = dem_path.with_name(f"{output_stem}_collision_over_timeAllparticle.csv")
    plot_rows = []
    with deck_class(str(dem_path), mode="r") as deck:
        times = np.asarray(deck.timestepValues, dtype=float)
        if not times.size or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
            raise ValueError("Deck must contain strictly increasing, finite saved times")
        tolerance = 1e-9
        in_window = ((times >= settings.start_time - tolerance)
                     & (times <= settings.end_time + tolerance))
        if stage is not None and binder_start is not None:
            # A frame on the boundary belongs to the Binder stage.
            before_binder = times < binder_start - tolerance
            in_window &= before_binder if stage == "binary" else ~before_binder
        selected = np.flatnonzero(in_window)
        if not selected.size:
            label = STAGE_LABELS.get(stage, "all")
            raise ValueError(f"{dem_path.name}: no saved frames for {label} in the requested window")
        record = selected[find_nearest(times[selected], settings.extract_data_time)]
        print(f"{dem_path.name}: {len(selected)} frames, extract requested at "
              f"{settings.extract_data_time:g} s, saved frame {times[record]:.9g} s")
        host = resolve_host_type_metadata(deck, int(selected[0]), settings.host_particle_material)
        first = int(selected[0])
        previous = (read_previous_state(deck.timestep[first - 1])
                    if first > 0 and settings.calc_stress_tensor else None)
        particles = None
        host_totals = {}
        with summary_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=SUMMARY_COLUMNS)
            writer.writeheader()
            for index in selected:
                timestep = deck.timestep[int(index)]
                ids = {
                    key: np.asarray(timestep.particle[key].getIds(), dtype=np.int64).reshape(-1)
                    for key in timestep.h5ParticleTypes
                }
                particles = build_particle_metadata(timestep, particles, ids, settings.calc_stress_intensity)
                summary, detail, previous = analyze_timestep(
                    timestep, float(times[index]), float(times[index - 1]) if index else 0.0,
                    settings, particles, host, ids, host_totals, previous, extract=index == record,
                )
                writer.writerow({key: summary[key] for key in SUMMARY_COLUMNS})
                if plot_enabled:
                    plot_rows.append({key: summary[key] for key in (
                        "time", "collision_frequency", "Ave_stress_value_per_collision", "Total_power_by_collision"
                    )})
                if index == record and settings.calc_stress_tensor:
                    actual_time = format_time_for_filename(float(times[index]))
                    extract_path = dem_path.with_name(f"{output_stem}_collision_extracted_at_{actual_time}.csv")
                    if detail is None:
                        print(f"No particle-particle collisions at extract frame {times[index]:.9g} s.")
                    else:
                        write_collision_csv(extract_path, detail)
                    write_particle_stress_outputs(
                        dem_path, output_stem, float(times[index]), particles.particle_ids, detail
                    )
    if plot_enabled:
        write_plots(dem_path.with_name(f"{output_stem}_collision_over_time.png"), plot_rows)
    print(f"Collision-based data saved to {summary_path}")


def run_stage(stage: str) -> None:
    parser = argparse.ArgumentParser(description=f"EDEM collision analysis: {STAGE_LABELS[stage]}")
    parser.add_argument("--binder-start", type=float,
                        help="Optional additional cutoff at the start of Binder feeding (seconds)")
    parser.add_argument("--settings", type=Path, default=Path("Stress_settings.txt"))
    parser.add_argument("--deck", type=Path, help="A single deck; default scans the current directory")
    args = parser.parse_args()
    try:
        settings = load_settings(args.settings)
        dem_files = [args.deck] if args.deck is not None else sorted(Path.cwd().rglob("*.dem"))
        if not dem_files or any(not path.is_file() for path in dem_files):
            raise FileNotFoundError("No matching .dem file found")
        for dem_path in dem_files:
            process_dem_file(dem_path, settings, stage=stage, binder_start=args.binder_start)
    except (ValueError, OSError, ImportError, KeyError) as exc:
        parser.exit(1, f"Analysis failed: {exc}\n")
