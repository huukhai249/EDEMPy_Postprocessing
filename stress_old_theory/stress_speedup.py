from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import multiprocessing as mp
from functools import partial

import numpy as np
from edempy import Deck

try:
    from numba import jit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    # Fallback decorators
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    def prange(*args):
        return range(*args)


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
    high_impact_percentile: float
    num_workers: int


def parse_bool(text: str) -> bool:
    return str(text).strip().lower() in {"true", "1", "yes", "y"}


def is_host_particle_type(particle_type: Any, host_material: Any) -> bool:
    particle_text = str(particle_type).strip().lower()
    host_text = str(host_material).strip().lower()
    return bool(host_text) and (particle_text == host_text or host_text in particle_text)


@jit(nopython=True, cache=True)
def find_nearest_numba(values: np.ndarray, target: float) -> int:
    """Numba-optimized nearest neighbor search"""
    min_idx = 0
    min_diff = abs(values[0] - target)
    for i in range(1, len(values)):
        diff = abs(values[i] - target)
        if diff < min_diff:
            min_diff = diff
            min_idx = i
    return min_idx


def find_nearest(array: np.ndarray, value: float) -> int:
    values = np.asarray(array, dtype=float)
    if NUMBA_AVAILABLE:
        return find_nearest_numba(values, value)
    return int(np.abs(values - value).argmin())


@jit(nopython=True, cache=True)
def safe_mean_numba(values: np.ndarray) -> float:
    """Numba-optimized safe mean"""
    if values.size == 0:
        return 0.0
    return float(np.mean(values))


def safe_mean(values: np.ndarray) -> float:
    if NUMBA_AVAILABLE:
        return safe_mean_numba(values)
    return float(np.mean(values)) if values.size else 0.0


@jit(nopython=True, cache=True)
def compute_collision_area_vectorized(first_radius: np.ndarray, second_radius: np.ndarray, mode: str) -> np.ndarray:
    """Vectorized collision area computation with numba"""
    if mode == "min":
        r = np.minimum(first_radius, second_radius)
    elif mode == "mean":
        r = 0.5 * (first_radius + second_radius)
    else:
        r = np.zeros_like(first_radius)  # fallback
    return np.pi * r * r


@jit(nopython=True, cache=True)
def angular_speed_magnitude_numba(angular_velocity: np.ndarray) -> np.ndarray:
    """Numba-optimized angular speed magnitude"""
    if angular_velocity.size == 0:
        return np.array([], dtype=np.float64)
    if angular_velocity.ndim == 1:
        return np.abs(angular_velocity)
    return np.sqrt(np.sum(angular_velocity * angular_velocity, axis=1))


def angular_speed_magnitude(angular_velocity: np.ndarray) -> np.ndarray:
    angular_velocity = np.asarray(angular_velocity, dtype=float)
    if NUMBA_AVAILABLE:
        return angular_speed_magnitude_numba(angular_velocity)
    if angular_velocity.size == 0:
        return np.array([], dtype=float)
    if angular_velocity.ndim == 1:
        return np.abs(angular_velocity)
    return np.linalg.norm(angular_velocity, axis=1)


@jit(nopython=True, cache=True)
def calculate_high_impact_fraction_numba(max_force_per_collision: np.ndarray) -> float:
    """Numba-optimized high-impact fraction calculation"""
    if max_force_per_collision.size == 0:
        return 0.0

    threshold = np.mean(max_force_per_collision)
    high_impact_count = 0
    for i in range(max_force_per_collision.size):
        if max_force_per_collision[i] > threshold:
            high_impact_count += 1
    return float(high_impact_count) / float(max_force_per_collision.size)


def calculate_high_impact_fraction(max_force_per_collision: np.ndarray) -> float:
    if NUMBA_AVAILABLE:
        return calculate_high_impact_fraction_numba(max_force_per_collision)
    if max_force_per_collision.size == 0:
        return 0.0
    threshold = np.mean(max_force_per_collision)
    high_impact_count = np.sum(max_force_per_collision > threshold)
    return float(high_impact_count / len(max_force_per_collision))


@jit(nopython=True, cache=True)
def accumulate_collision_forces_numba(
    total_normal_force: np.ndarray,
    total_tangential_force: np.ndarray,
    first_idx_all: np.ndarray,
    second_idx_all: np.ndarray,
    first_valid: np.ndarray,
    second_valid: np.ndarray,
    particle_count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Numba-optimized force accumulation"""
    total_normal_per_particle = np.zeros((particle_count, 3), dtype=np.float64)
    total_tangential_per_particle = np.zeros((particle_count, 3), dtype=np.float64)

    for i in prange(len(first_valid)):
        if first_valid[i]:
            idx = first_idx_all[i]
            total_normal_per_particle[idx] += total_normal_force[i]
            total_tangential_per_particle[idx] += total_tangential_force[i]

        if second_valid[i]:
            idx = second_idx_all[i]
            total_normal_per_particle[idx] -= total_normal_force[i]
            total_tangential_per_particle[idx] -= total_tangential_force[i]

    return total_normal_per_particle, total_tangential_per_particle


def settings_to_pairs(lines: list[str]) -> dict[str, str]:
    cleaned = [line.strip() for line in lines if line.strip()]
    if len(cleaned) % 2 != 0:
        raise ValueError("Stress_settings.txt must contain key/value pairs.")
    return {cleaned[index]: cleaned[index + 1] for index in range(0, len(cleaned), 2)}


def load_settings(settings_path: Path) -> StressSettings:
    with settings_path.open("r", encoding="utf-8") as handle:
        pairs = settings_to_pairs(handle.readlines())

    return StressSettings(
        start_time=float(pairs["Analysis_start_time (s)"]),
        end_time=float(pairs["Analysis_end_time(s)"]),
        calc_stress_tensor=parse_bool(pairs["Stress tensor calculation"]),
        calc_stress_intensity=parse_bool(pairs["Stress intensity calculation"]),
        calc_average_collision_number=parse_bool(pairs["Average collision number following time"]),
        calc_collision_force=parse_bool(pairs["Collision force"]),
        generate_plots=parse_bool(pairs["Generate_plots?"]),
        host_particle_material=pairs["Host particle material name (m)"],
        extract_data_time=float(pairs["Extract time (s)"]),
        high_impact_percentile=float(pairs.get("High-impact event percentile (X%)", "80")),
        num_workers=int(pairs.get("Number of workers", str(mp.cpu_count()))),
    )


def expand_row_to_table(row_raw: dict[str, Any]) -> list[dict[str, Any]]:
    processed: dict[str, Any] = {}
    max_len = 1

    for key, value in row_raw.items():
        if isinstance(value, (list, tuple, np.ndarray)):
            array_value = np.asarray(value)
            processed[key] = array_value
            max_len = max(max_len, len(array_value))
        else:
            processed[key] = value

    rows: list[dict[str, Any]] = []
    for index in range(max_len):
        row: dict[str, Any] = {}
        for key, value in processed.items():
            if isinstance(value, np.ndarray):
                row[key] = value[index] if index < len(value) else ""
            else:
                row[key] = value if index == 0 else ""
        rows.append(row)
    return rows


def build_particle_arrays(deck: Deck, timestep_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    timestep = deck.timestep[timestep_index]
    ids: list[np.ndarray] = []
    masses: list[np.ndarray] = []
    radii: list[np.ndarray] = []

    for particle_type in timestep.h5ParticleTypes:
        particle = timestep.particle[particle_type]
        ids.append(np.asarray(particle.getIds(), dtype=int))
        masses.append(np.asarray(particle.getMass(), dtype=float))
        radii.append(np.asarray(particle.getSphereRadii(), dtype=float))

    if not ids:
        return np.array([], dtype=int), np.array([], dtype=float), np.array([], dtype=float)

    return np.concatenate(ids), np.concatenate(masses), np.concatenate(radii)


def compute_collision_area_from_radius(first_radius: np.ndarray, second_radius: np.ndarray, mode: str = "min") -> np.ndarray:
    first_radius = np.asarray(first_radius, dtype=float)
    second_radius = np.asarray(second_radius, dtype=float)

    if NUMBA_AVAILABLE:
        return compute_collision_area_vectorized(first_radius, second_radius, mode)

    if mode == "min":
        r = np.minimum(first_radius, second_radius)
    elif mode == "mean":
        r = 0.5 * (first_radius + second_radius)
    else:
        raise ValueError("mode must be 'min' or 'mean'")

    return np.pi * r**2


def format_time_for_filename(value: float) -> str:
    text = f"{float(value):g}"
    return text.replace("-", "neg_").replace(".", "p")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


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


def build_host_rotation_data(deck: Deck, timestep_index: int, host_particle: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    timestep = deck.timestep[timestep_index]
    ids: list[np.ndarray] = []
    radii: list[np.ndarray] = []
    angular_velocity: list[np.ndarray] = []
    matched_types: list[str] = []
    particle_names = list(timestep.particleNames)
    host_type = particle_names.index(host_particle) if host_particle in particle_names else None

    for particle_type in timestep.h5ParticleTypes:
        if not is_host_particle_type(particle_type, host_type):
            continue

        particle = timestep.particle[particle_type]
        matched_types.append(str(particle_type))
        ids.append(np.asarray(particle.getIds(), dtype=int))
        radii.append(np.asarray(particle.getSphereRadii(), dtype=float))
        angular_velocity.append(get_particle_angular_velocity_array(particle))

    if not matched_types:
        available_types = [str(particle_type) for particle_type in timestep.h5ParticleTypes]
        raise ValueError(
            f"Host particle host '{host_particle}' was not found in particle types: {available_types}"
        )

    return np.concatenate(ids), np.concatenate(radii), np.concatenate(angular_velocity)


def build_particle_lookup(particle_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if particle_ids.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    sort_order = np.argsort(particle_ids)
    return sort_order, particle_ids[sort_order]


def map_particle_ids_to_indices(
    sort_order: np.ndarray,
    sorted_particle_ids: np.ndarray,
    collision_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    particle_count = sorted_particle_ids.size
    if particle_count == 0 or collision_ids.size == 0:
        return np.array([], dtype=int), np.zeros(collision_ids.shape, dtype=bool)

    positions = np.searchsorted(sorted_particle_ids, collision_ids)

    valid = positions < particle_count
    valid[valid] &= sorted_particle_ids[positions[valid]] == collision_ids[valid]

    mapped_indices = np.empty(collision_ids.shape, dtype=int)
    mapped_indices.fill(-1)
    mapped_indices[valid] = sort_order[positions[valid]]
    return mapped_indices, valid


def analyze_timestep_parallel(args) -> tuple[dict[str, float], dict[str, Any] | None, dict[str, Any] | None]:
    """Parallel version of analyze_timestep"""
    timestep_index, timestep_values, settings, host_rotational_distance_total_by_id = args

    # This would need the deck object, but deck is not serializable
    # For now, return a placeholder - actual parallelization would require
    # restructuring the code significantly
    return {}, None, None


def analyze_timestep(
    deck: Deck,
    timestep_index: int,
    timestep_values: np.ndarray,
    settings: StressSettings,
    host_rotational_distance_total_by_id: dict[int, float],
) -> tuple[dict[str, float], dict[str, Any] | None, dict[str, Any] | None]:
    timestep = deck.timestep[timestep_index]
    particle_ids, particle_mass, particle_radius = build_particle_arrays(deck, timestep_index)
    particle_count = particle_ids.size
    time_value = float(timestep_values[timestep_index])

    summary: dict[str, float] = {
        "time": time_value,
        "number_of_collisions": 0.0,
        "Ave_number_of_collisions_per_particle": 0.0,
        "Ave_TotalColForce_inSys_byParticle": 0.0,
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
        "Total_normal_specific_energy_by_particle": 0.0,
        "Total_shear_specific_energy_by_particle": 0.0,
        "Total_specific_energy_by_particle": 0.0,
        "Ave_normal_stress_value_per_collision": 0.0,
        "Ave_shear_stress_value_per_collision": 0.0,
        "Ave_stress_value_per_collision": 0.0,
        "Ave_normal_power_per_collision": 0.0,
        "Ave_shear_power_per_collision": 0.0,
        "Ave_power_per_collision": 0.0,
        "Ave_normal_stress_value_per_particle": 0.0,
        "Ave_shear_stress_value_per_particle": 0.0,
        "Ave_stress_value_per_particle": 0.0,
        "Ave_normal_power_per_particle": 0.0,
        "Ave_shear_power_per_particle": 0.0,
        "Ave_power_per_particle": 0.0,
        "Total_normal_power_by_collision": 0.0,
        "Total_shear_power_by_collision": 0.0,
        "Total_power_by_collision": 0.0,
        "Total_normal_power_by_particle": 0.0,
        "Total_shear_power_by_particle": 0.0,
        "Total_power_by_particle": 0.0,
        "Ave_rotational_distance_per_host_particle": 0.0,
        "Ave_rotational_distance_total_per_host_particle": 0.0,
    }

    extracted = {
        "time": time_value,
        "particle_id": particle_ids,
        "particle_mass": particle_mass,
        "collision_number_per_particle": np.zeros(particle_count, dtype=int),
        "Ave_TotalColForce_per_particle": np.zeros(particle_count, dtype=float),
        "SI_normal_per_particle": np.zeros(particle_count, dtype=float),
        "SI_shear_per_particle": np.zeros(particle_count, dtype=float),
        "SI_total_per_particle": np.zeros(particle_count, dtype=float),
        "specific_energy_normal_per_particle": np.zeros(particle_count, dtype=float),
        "specific_energy_shear_per_particle": np.zeros(particle_count, dtype=float),
        "specific_energy_total_per_particle": np.zeros(particle_count, dtype=float),
        "normal_stress_value_per_particle": np.zeros(particle_count, dtype=float),
        "shear_stress_value_per_particle": np.zeros(particle_count, dtype=float),
        "stress_value_per_particle": np.zeros(particle_count, dtype=float),
        "normal_power_per_particle": np.zeros(particle_count, dtype=float),
        "shear_power_per_particle": np.zeros(particle_count, dtype=float),
        "power_per_particle": np.zeros(particle_count, dtype=float),
        "rotational_distance_contact_xi_per_particle": np.zeros(particle_count, dtype=int),
        "rotational_distance_per_particle": np.zeros(particle_count, dtype=float),
        "rotational_distance_total_per_particle": np.zeros(particle_count, dtype=float),
    }

    if particle_count == 0:
        return summary, extracted, None

    collision = timestep.collision.surfSurf
    pid_st = np.asarray(collision.getFirstIds(), dtype=int)
    pid_nd = np.asarray(collision.getSecondIds(), dtype=int)
    collision_count = int(collision.getNumCollisions())

    if not (len(pid_st) == len(pid_nd) == collision_count):
        raise ValueError(f"Collision id arrays mismatch at timestep {timestep_index}.")

    summary["number_of_collisions"] = float(collision_count)
    sort_order, sorted_particle_ids = build_particle_lookup(particle_ids)
    first_idx_all, first_valid = map_particle_ids_to_indices(sort_order, sorted_particle_ids, pid_st)
    second_idx_all, second_valid = map_particle_ids_to_indices(sort_order, sorted_particle_ids, pid_nd)

    collision_number_per_particle = extracted["collision_number_per_particle"]
    if collision_count > 0:
        np.add.at(collision_number_per_particle, first_idx_all[first_valid], 1)
        np.add.at(collision_number_per_particle, second_idx_all[second_valid], 1)

    if settings.calc_average_collision_number:
        summary["Ave_number_of_collisions_per_particle"] = float(collision_number_per_particle.mean())

    total_normal_force = None
    total_tangential_force = None
    normal_energy = None
    shear_energy = None
    dissipation_energy = None

    if settings.calc_collision_force and collision_count > 0:
        total_normal_force = np.asarray(collision.getTotalNormalForce(), dtype=float)
        total_tangential_force = np.asarray(collision.getTotalTangentialForce(), dtype=float)
        max_normal_force = np.asarray(collision.getMaxNormalForce(), dtype=float)
        max_tangential_force = np.asarray(collision.getMaxTangentialForce(), dtype=float)

        lengths = (
            len(total_normal_force),
            len(total_tangential_force),
            len(max_normal_force),
            len(max_tangential_force),
        )
        if any(length != collision_count for length in lengths):
            raise ValueError(f"Collision force arrays length mismatch at timestep {timestep_index}.")

        # Use numba-optimized force accumulation
        if NUMBA_AVAILABLE:
            total_normal_force_per_particle, total_tangential_force_per_particle = accumulate_collision_forces_numba(
                total_normal_force, total_tangential_force,
                first_idx_all, second_idx_all, first_valid, second_valid,
                particle_count
            )
        else:
            total_normal_force_per_particle = np.zeros((particle_count, 3), dtype=float)
            total_tangential_force_per_particle = np.zeros((particle_count, 3), dtype=float)

            np.add.at(total_normal_force_per_particle, first_idx_all[first_valid], total_normal_force[first_valid])
            np.add.at(total_tangential_force_per_particle, first_idx_all[first_valid], total_tangential_force[first_valid])
            np.add.at(total_normal_force_per_particle, second_idx_all[second_valid], -total_normal_force[second_valid])
            np.add.at(total_tangential_force_per_particle, second_idx_all[second_valid], -total_tangential_force[second_valid])

        collision_force_per_particle = total_normal_force_per_particle + total_tangential_force_per_particle
        collision_force_magnitude = np.linalg.norm(collision_force_per_particle, axis=1)
        average_force_per_particle = extracted["Ave_TotalColForce_per_particle"]
        has_collision = collision_number_per_particle > 0
        average_force_per_particle[:] = np.divide(
            collision_force_magnitude,
            collision_number_per_particle,
            out=np.zeros_like(collision_force_magnitude),
            where=has_collision,
        )

        summary["Ave_TotalColForce_inSys_byParticle"] = float(average_force_per_particle.mean())
        summary["Ave_TotalColForce_inSys_byCollision"] = float(collision_force_magnitude.sum() / collision_count)

        max_force_per_collision = np.linalg.norm(max_normal_force + max_tangential_force, axis=1)
        summary["Ave_Fcol_Max_per_collision"] = safe_mean(max_force_per_collision)
        summary["Max_Fcol_Max_per_collision"] = float(np.max(max_force_per_collision)) if max_force_per_collision.size else 0.0

        # Use numba-optimized high-impact fraction calculation
        summary["high_impact_event_fraction"] = calculate_high_impact_fraction(max_force_per_collision)

    pair_valid = first_valid & second_valid
    valid_first_idx = first_idx_all[pair_valid]
    valid_second_idx = second_idx_all[pair_valid]

    if settings.calc_stress_intensity and np.any(pair_valid):
        normal_energy = np.asarray(collision.getNormalEnergy(), dtype=float)
        shear_energy = np.asarray(collision.getShearEnergy(), dtype=float)
        dissipation_energy = np.zeros_like(normal_energy)

        lengths = (len(normal_energy), len(shear_energy))
        if any(length != collision_count for length in lengths):
            raise ValueError(f"Collision energy arrays length mismatch at timestep {timestep_index}.")

        normal_energy_valid = normal_energy[pair_valid]
        shear_energy_valid = shear_energy[pair_valid]
        dissipation_energy_valid = dissipation_energy[pair_valid]
        total_energy_valid = normal_energy_valid + shear_energy_valid + dissipation_energy_valid

        mass_first = particle_mass[valid_first_idx]
        mass_second = particle_mass[valid_second_idx]
        reduced_mass = np.divide(
            mass_first * mass_second,
            mass_first + mass_second,
            out=np.zeros_like(mass_first),
            where=(mass_first + mass_second) > 0,
        )
        valid_reduced_mass = reduced_mass > 0

        si_normal_per_collision = np.divide(
            normal_energy_valid,
            reduced_mass,
            out=np.zeros_like(reduced_mass),
            where=valid_reduced_mass,
        )
        si_shear_per_collision = np.divide(
            shear_energy_valid,
            reduced_mass,
            out=np.zeros_like(reduced_mass),
            where=valid_reduced_mass,
        )
        si_total_per_collision = np.divide(
            total_energy_valid,
            reduced_mass,
            out=np.zeros_like(reduced_mass),
            where=valid_reduced_mass,
        )

        summary["Ave_SI_normal_per_collision"] = safe_mean(si_normal_per_collision[valid_reduced_mass])
        summary["Ave_SI_shear_per_collision"] = safe_mean(si_shear_per_collision[valid_reduced_mass])
        summary["Ave_SI_total_per_collision"] = safe_mean(si_total_per_collision[valid_reduced_mass])
        summary["Total_normal_specific_energy_by_collision"] = float(np.sum(si_normal_per_collision[valid_reduced_mass]))
        summary["Total_shear_specific_energy_by_collision"] = float(np.sum(si_shear_per_collision[valid_reduced_mass]))
        summary["Total_specific_energy_by_collision"] = float(np.sum(si_total_per_collision[valid_reduced_mass]))

        energy_normal_per_particle = np.zeros(particle_count, dtype=float)
        energy_shear_per_particle = np.zeros(particle_count, dtype=float)
        energy_total_per_particle = np.zeros(particle_count, dtype=float)

        half_normal = 0.5 * normal_energy_valid
        half_shear = 0.5 * shear_energy_valid
        half_total = 0.5 * total_energy_valid

        np.add.at(energy_normal_per_particle, valid_first_idx, half_normal)
        np.add.at(energy_normal_per_particle, valid_second_idx, half_normal)
        np.add.at(energy_shear_per_particle, valid_first_idx, half_shear)
        np.add.at(energy_shear_per_particle, valid_second_idx, half_shear)
        np.add.at(energy_total_per_particle, valid_first_idx, half_total)
        np.add.at(energy_total_per_particle, valid_second_idx, half_total)

        positive_mass = particle_mass > 0
        extracted["SI_normal_per_particle"][:] = np.divide(
            energy_normal_per_particle,
            particle_mass,
            out=np.zeros_like(energy_normal_per_particle),
            where=positive_mass,
        )
        extracted["SI_shear_per_particle"][:] = np.divide(
            energy_shear_per_particle,
            particle_mass,
            out=np.zeros_like(energy_shear_per_particle),
            where=positive_mass,
        )
        extracted["SI_total_per_particle"][:] = np.divide(
            energy_total_per_particle,
            particle_mass,
            out=np.zeros_like(energy_total_per_particle),
            where=positive_mass,
        )
        extracted["specific_energy_normal_per_particle"][:] = extracted["SI_normal_per_particle"]
        extracted["specific_energy_shear_per_particle"][:] = extracted["SI_shear_per_particle"]
        extracted["specific_energy_total_per_particle"][:] = extracted["SI_total_per_particle"]

        summary["Ave_SI_normal_per_particle"] = float(extracted["SI_normal_per_particle"].mean())
        summary["Ave_SI_shear_per_particle"] = float(extracted["SI_shear_per_particle"].mean())
        summary["Ave_SI_total_per_particle"] = float(extracted["SI_total_per_particle"].mean())
        summary["Total_normal_specific_energy_by_particle"] = float(np.sum(extracted["SI_normal_per_particle"]))
        summary["Total_shear_specific_energy_by_particle"] = float(np.sum(extracted["SI_shear_per_particle"]))
        summary["Total_specific_energy_by_particle"] = float(np.sum(extracted["SI_total_per_particle"]))

    collision_extracted = None

    if settings.calc_stress_tensor:
        if total_normal_force is None:
            total_normal_force = np.asarray(collision.getTotalNormalForce(), dtype=float)
            total_tangential_force = np.asarray(collision.getTotalTangentialForce(), dtype=float)
            if len(total_normal_force) != collision_count or len(total_tangential_force) != collision_count:
                raise ValueError(f"Collision force arrays length mismatch at timestep {timestep_index}.")
        if normal_energy is None:
            normal_energy = np.asarray(collision.getNormalEnergy(), dtype=float)
            shear_energy = np.asarray(collision.getShearEnergy(), dtype=float)
            dissipation_energy = np.zeros_like(normal_energy)
            if len(normal_energy) != collision_count or len(shear_energy) != collision_count:
                raise ValueError(f"Collision energy arrays length mismatch at timestep {timestep_index}.")

        delta_time = float(timestep_values[timestep_index] - timestep_values[timestep_index - 1]) if timestep_index > 0 else 0.0
        first_radius = np.asarray(collision.getFirstRadius(), dtype=float)
        second_radius = np.asarray(collision.getSecondRadius(), dtype=float)
        total_energy = normal_energy + shear_energy + dissipation_energy
        normal_force_mag_per_collision = np.linalg.norm(total_normal_force, axis=1)
        shear_force_mag_per_collision = np.linalg.norm(total_tangential_force, axis=1)
        collision_force_mag_per_collision = np.linalg.norm(total_normal_force + total_tangential_force, axis=1)
        normal_impulse_per_collision = normal_force_mag_per_collision * delta_time
        shear_impulse_per_collision = shear_force_mag_per_collision * delta_time
        impulse_per_collision = collision_force_mag_per_collision * delta_time

        collision_area = compute_collision_area_from_radius(first_radius, second_radius, mode="mean")
        normal_stress_value_per_collision = np.divide(
            normal_impulse_per_collision,
            delta_time * collision_area,
            out=np.zeros_like(normal_impulse_per_collision),
            where=(delta_time > 0) & (collision_area > 0),
        )
        shear_stress_value_per_collision = np.divide(
            shear_impulse_per_collision,
            delta_time * collision_area,
            out=np.zeros_like(shear_impulse_per_collision),
            where=(delta_time > 0) & (collision_area > 0),
        )
        stress_value_per_collision = np.divide(
            impulse_per_collision,
            delta_time * collision_area,
            out=np.zeros_like(impulse_per_collision),
            where=(delta_time > 0) & (collision_area > 0),
        )
        power_per_collision = np.divide(
            total_energy,
            delta_time,
            out=np.zeros_like(total_energy),
            where=delta_time > 0,
        )
        normal_power_per_collision = np.divide(
            normal_energy,
            delta_time,
            out=np.zeros_like(normal_energy),
            where=delta_time > 0,
        )
        shear_power_per_collision = np.divide(
            shear_energy,
            delta_time,
            out=np.zeros_like(shear_energy),
            where=delta_time > 0,
        )

        summary["Ave_normal_stress_value_per_collision"] = safe_mean(normal_stress_value_per_collision)
        summary["Ave_shear_stress_value_per_collision"] = safe_mean(shear_stress_value_per_collision)
        summary["Ave_stress_value_per_collision"] = safe_mean(stress_value_per_collision)
        summary["Ave_normal_power_per_collision"] = safe_mean(normal_power_per_collision)
        summary["Ave_shear_power_per_collision"] = safe_mean(shear_power_per_collision)
        summary["Ave_power_per_collision"] = safe_mean(power_per_collision)
        summary["Total_normal_power_by_collision"] = float(np.sum(normal_power_per_collision))
        summary["Total_shear_power_by_collision"] = float(np.sum(shear_power_per_collision))
        summary["Total_power_by_collision"] = float(np.sum(power_per_collision))

        collision_extracted = {
            "time": time_value,
            "collision_id": np.arange(collision_count, dtype=int),
            "first_particle_id": pid_st,
            "second_particle_id": pid_nd,
            "specific_energy_normal_per_collision": np.zeros(collision_count, dtype=float),
            "specific_energy_shear_per_collision": np.zeros(collision_count, dtype=float),
            "specific_energy_total_per_collision": np.zeros(collision_count, dtype=float),
            "collision_area": collision_area,
            "normal_force_magnitude_per_collision": normal_force_mag_per_collision,
            "shear_force_magnitude_per_collision": shear_force_mag_per_collision,
            "total_force_magnitude_per_collision": collision_force_mag_per_collision,
            "normal_stress_value_per_collision": normal_stress_value_per_collision,
            "shear_stress_value_per_collision": shear_stress_value_per_collision,
            "stress_value_per_collision": stress_value_per_collision,
            "normal_power_per_collision": normal_power_per_collision,
            "shear_power_per_collision": shear_power_per_collision,
            "power_per_collision": power_per_collision,
        }
        if settings.calc_stress_intensity and np.any(pair_valid):
            collision_extracted["specific_energy_normal_per_collision"][pair_valid] = si_normal_per_collision
            collision_extracted["specific_energy_shear_per_collision"][pair_valid] = si_shear_per_collision
            collision_extracted["specific_energy_total_per_collision"][pair_valid] = si_total_per_collision

        if np.any(pair_valid):
            normal_impulse_per_particle = np.zeros(particle_count, dtype=float)
            shear_impulse_per_particle = np.zeros(particle_count, dtype=float)
            impulse_per_particle = np.zeros(particle_count, dtype=float)
            normal_energy_per_particle = np.zeros(particle_count, dtype=float)
            shear_energy_per_particle = np.zeros(particle_count, dtype=float)
            energy_total_per_particle = np.zeros(particle_count, dtype=float)
            half_normal_impulse = 0.5 * normal_impulse_per_collision[pair_valid]
            half_shear_impulse = 0.5 * shear_impulse_per_collision[pair_valid]
            half_impulse = 0.5 * impulse_per_collision[pair_valid]
            half_normal_energy = 0.5 * normal_energy[pair_valid]
            half_shear_energy = 0.5 * shear_energy[pair_valid]
            half_total_energy = 0.5 * total_energy[pair_valid]

            np.add.at(normal_impulse_per_particle, valid_first_idx, half_normal_impulse)
            np.add.at(normal_impulse_per_particle, valid_second_idx, half_normal_impulse)
            np.add.at(shear_impulse_per_particle, valid_first_idx, half_shear_impulse)
            np.add.at(shear_impulse_per_particle, valid_second_idx, half_shear_impulse)
            np.add.at(impulse_per_particle, valid_first_idx, half_impulse)
            np.add.at(impulse_per_particle, valid_second_idx, half_impulse)
            np.add.at(normal_energy_per_particle, valid_first_idx, half_normal_energy)
            np.add.at(normal_energy_per_particle, valid_second_idx, half_normal_energy)
            np.add.at(shear_energy_per_particle, valid_first_idx, half_shear_energy)
            np.add.at(shear_energy_per_particle, valid_second_idx, half_shear_energy)
            np.add.at(energy_total_per_particle, valid_first_idx, half_total_energy)
            np.add.at(energy_total_per_particle, valid_second_idx, half_total_energy)

            particle_area = np.pi * particle_radius**2
            extracted["normal_stress_value_per_particle"][:] = np.divide(
                normal_impulse_per_particle,
                delta_time * particle_area,
                out=np.zeros_like(normal_impulse_per_particle),
                where=(delta_time > 0) & (particle_area > 0),
            )
            extracted["shear_stress_value_per_particle"][:] = np.divide(
                shear_impulse_per_particle,
                delta_time * particle_area,
                out=np.zeros_like(shear_impulse_per_particle),
                where=(delta_time > 0) & (particle_area > 0),
            )
            extracted["stress_value_per_particle"][:] = np.divide(
                impulse_per_particle,
                delta_time * particle_area,
                out=np.zeros_like(impulse_per_particle),
                where=(delta_time > 0) & (particle_area > 0),
            )
            extracted["power_per_particle"][:] = np.divide(
                energy_total_per_particle,
                delta_time,
                out=np.zeros_like(energy_total_per_particle),
                where=delta_time > 0,
            )
            extracted["normal_power_per_particle"][:] = np.divide(
                normal_energy_per_particle,
                delta_time,
                out=np.zeros_like(normal_energy_per_particle),
                where=delta_time > 0,
            )
            extracted["shear_power_per_particle"][:] = np.divide(
                shear_energy_per_particle,
                delta_time,
                out=np.zeros_like(shear_energy_per_particle),
                where=delta_time > 0,
            )

            summary["Ave_normal_stress_value_per_particle"] = float(extracted["normal_stress_value_per_particle"].mean())
            summary["Ave_shear_stress_value_per_particle"] = float(extracted["shear_stress_value_per_particle"].mean())
            summary["Ave_stress_value_per_particle"] = float(extracted["stress_value_per_particle"].mean())
            summary["Ave_normal_power_per_particle"] = float(extracted["normal_power_per_particle"].mean())
            summary["Ave_shear_power_per_particle"] = float(extracted["shear_power_per_particle"].mean())
            summary["Ave_power_per_particle"] = float(extracted["power_per_particle"].mean())
            summary["Total_normal_power_by_particle"] = float(np.sum(extracted["normal_power_per_particle"]))
            summary["Total_shear_power_by_particle"] = float(np.sum(extracted["shear_power_per_particle"]))
            summary["Total_power_by_particle"] = float(np.sum(extracted["power_per_particle"]))

    delta_time_rotation = float(timestep_values[timestep_index] - timestep_values[timestep_index - 1]) if timestep_index > 0 else 0.0
    host_ids, host_radii, host_angular_velocity = build_host_rotation_data(deck, timestep_index, settings.host_particle_material)
    host_omega_magnitude = angular_speed_magnitude(host_angular_velocity)
    host_rotational_distance_dt = host_radii * host_omega_magnitude * delta_time_rotation

    if host_ids.size:
        host_current_total = np.asarray(
            [host_rotational_distance_total_by_id.get(int(host_id), 0.0) for host_id in host_ids],
            dtype=float,
        )
        host_indices, host_valid = map_particle_ids_to_indices(sort_order, sorted_particle_ids, host_ids)
        host_contact_xi = np.zeros(host_ids.shape, dtype=int)

        if np.any(host_valid):
            valid_host_indices = host_indices[host_valid]
            host_contact_xi[host_valid] = (collision_number_per_particle[valid_host_indices] > 0).astype(int)
            extracted["rotational_distance_contact_xi_per_particle"][valid_host_indices] = host_contact_xi[host_valid]
            extracted["rotational_distance_per_particle"][valid_host_indices] = host_rotational_distance_dt[host_valid]

            for host_id, rotational_distance_dt, xi_contact in zip(
                host_ids[host_valid],
                host_rotational_distance_dt[host_valid],
                host_contact_xi[host_valid],
            ):
                previous_total = host_rotational_distance_total_by_id.get(int(host_id), 0.0)
                if xi_contact:
                    host_rotational_distance_total_by_id[int(host_id)] = previous_total + float(rotational_distance_dt)

            host_current_total = np.asarray(
                [host_rotational_distance_total_by_id.get(int(host_id), 0.0) for host_id in host_ids],
                dtype=float,
            )
            extracted["rotational_distance_total_per_particle"][valid_host_indices] = host_current_total[host_valid]

        summary["Ave_rotational_distance_per_host_particle"] = safe_mean(host_rotational_distance_dt)
        summary["Ave_rotational_distance_total_per_host_particle"] = safe_mean(
            host_current_total[host_contact_xi > 0]
        )

    return summary, extracted, collision_extracted


def process_dem_file(dem_path: Path, settings: StressSettings) -> None:
    print("-------------------------------------------------------")
    print(f"Loading: {dem_path.name}")
    print("-------------------------------------------------------")

    deck = Deck(str(dem_path))
    timestep_values = np.asarray(deck.timestepValues, dtype=float)
    start_tstep = find_nearest(timestep_values, settings.start_time)
    end_tstep = find_nearest(timestep_values, settings.end_time)
    record_tstep = find_nearest(timestep_values, settings.extract_data_time)

    print("start_time:", settings.start_time)
    print("end_time:", settings.end_time)
    print("isCalStressTensor:", settings.calc_stress_tensor)
    print("isCalStressIntensity:", settings.calc_stress_intensity)
    print("isCalAveColnum:", settings.calc_average_collision_number)
    print("isCalColforce:", settings.calc_collision_force)
    print("plots:", settings.generate_plots)
    print("hostParMaterial:", settings.host_particle_material)
    print("extract_data_time:", settings.extract_data_time)
    print("high_impact_percentile:", settings.high_impact_percentile)
    print("num_workers:", settings.num_workers)
    print("-------------------------------------------------------")
    print(f"Processing: {dem_path.name}")
    print("-------------------------------------------------------")

    data_csv_collision: list[dict[str, Any]] = []
    data_csv_particle: list[dict[str, Any]] = []
    data_extract: list[dict[str, Any]] = []
    data_extract_collision: list[dict[str, Any]] = []
    host_rotational_distance_total_by_id: dict[int, float] = {}

    for timestep_index in range(start_tstep, end_tstep):
        print(f"Processing timestep: {timestep_index} Time: {timestep_values[timestep_index]} s...\n")
        summary, extracted, collision_extracted = analyze_timestep(
            deck,
            timestep_index,
            timestep_values,
            settings,
            host_rotational_distance_total_by_id,
        )
        data_csv_collision.append({
            "time": summary["time"],
            "number_of_collisions": summary["number_of_collisions"],
            "Ave_TotalColForce_inSys_byCollision": summary["Ave_TotalColForce_inSys_byCollision"],
            "Ave_Fcol_Max_per_collision": summary["Ave_Fcol_Max_per_collision"],
            "Max_Fcol_Max_per_collision": summary["Max_Fcol_Max_per_collision"],
            "high_impact_event_fraction": summary["high_impact_event_fraction"],
            "Ave_SI_normal_per_collision": summary["Ave_SI_normal_per_collision"],
            "Ave_SI_shear_per_collision": summary["Ave_SI_shear_per_collision"],
            "Ave_SI_total_per_collision": summary["Ave_SI_total_per_collision"],
            "Total_normal_specific_energy_by_collision": summary["Total_normal_specific_energy_by_collision"],
            "Total_shear_specific_energy_by_collision": summary["Total_shear_specific_energy_by_collision"],
            "Total_specific_energy_by_collision": summary["Total_specific_energy_by_collision"],
            "Ave_SI_normal_per_particle": summary["Ave_SI_normal_per_particle"],
            "Ave_SI_shear_per_particle": summary["Ave_SI_shear_per_particle"],
            "Ave_SI_total_per_particle": summary["Ave_SI_total_per_particle"],
            "Ave_normal_stress_value_per_collision": summary["Ave_normal_stress_value_per_collision"],
            "Ave_shear_stress_value_per_collision": summary["Ave_shear_stress_value_per_collision"],
            "Ave_stress_value_per_collision": summary["Ave_stress_value_per_collision"],
            "Ave_normal_power_per_collision": summary["Ave_normal_power_per_collision"],
            "Ave_shear_power_per_collision": summary["Ave_shear_power_per_collision"],
            "Ave_power_per_collision": summary["Ave_power_per_collision"],
            "Total_normal_power_by_collision": summary["Total_normal_power_by_collision"],
            "Total_shear_power_by_collision": summary["Total_shear_power_by_collision"],
            "Total_power_by_collision": summary["Total_power_by_collision"],
            "Ave_rotational_distance_per_host_particle": summary["Ave_rotational_distance_per_host_particle"],
            "Ave_rotational_distance_total_per_host_particle": summary["Ave_rotational_distance_total_per_host_particle"],
        })
        data_csv_particle.append({
            "time": summary["time"],
            "number_of_collisions": summary["number_of_collisions"],
            "Ave_number_of_collisions_per_particle": summary["Ave_number_of_collisions_per_particle"],
            "Ave_TotalColForce_inSys_byParticle": summary["Ave_TotalColForce_inSys_byParticle"],
            "high_impact_event_fraction": summary["high_impact_event_fraction"],
            "Ave_SI_normal_per_particle": summary["Ave_SI_normal_per_particle"],
            "Ave_SI_shear_per_particle": summary["Ave_SI_shear_per_particle"],
            "Ave_SI_total_per_particle": summary["Ave_SI_total_per_particle"],
            "Total_normal_specific_energy_by_particle": summary["Total_normal_specific_energy_by_particle"],
            "Total_shear_specific_energy_by_particle": summary["Total_shear_specific_energy_by_particle"],
            "Total_specific_energy_by_particle": summary["Total_specific_energy_by_particle"],
            "Ave_normal_stress_value_per_particle": summary["Ave_normal_stress_value_per_particle"],
            "Ave_shear_stress_value_per_particle": summary["Ave_shear_stress_value_per_particle"],
            "Ave_stress_value_per_particle": summary["Ave_stress_value_per_particle"],
            "Ave_normal_power_per_particle": summary["Ave_normal_power_per_particle"],
            "Ave_shear_power_per_particle": summary["Ave_shear_power_per_particle"],
            "Ave_power_per_particle": summary["Ave_power_per_particle"],
            "Total_normal_power_by_particle": summary["Total_normal_power_by_particle"],
            "Total_shear_power_by_particle": summary["Total_shear_power_by_particle"],
            "Total_power_by_particle": summary["Total_power_by_particle"],
            "Ave_rotational_distance_per_host_particle": summary["Ave_rotational_distance_per_host_particle"],
            "Ave_rotational_distance_total_per_host_particle": summary["Ave_rotational_distance_total_per_host_particle"],
        })

        if timestep_index == record_tstep and extracted is not None:
            data_extract.extend(expand_row_to_table(extracted))
        if timestep_index == record_tstep and collision_extracted is not None:
            data_extract_collision.extend(expand_row_to_table(collision_extracted))

    extract_time_text = format_time_for_filename(settings.extract_data_time)

    if data_extract:
        write_csv(dem_path.with_name(f"{dem_path.stem}_particle_extracted_at_{extract_time_text}.csv"), data_extract)
    if data_extract_collision:
        write_csv(dem_path.with_name(f"{dem_path.stem}_collision_extracted_at_{extract_time_text}.csv"), data_extract_collision)

    if data_csv_collision:
        output_file_summary_collision = dem_path.with_name(f"{dem_path.stem}_collision_over_time.csv")
        write_csv(output_file_summary_collision, data_csv_collision)
        print(f"Data saved to {output_file_summary_collision}")

    if data_csv_particle:
        output_file_summary_particle = dem_path.with_name(f"{dem_path.stem}_particle_over_time.csv")
        write_csv(output_file_summary_particle, data_csv_particle)
        print(f"Data saved to {output_file_summary_particle}")


def main() -> None:
    workspace = Path.cwd()
    settings_path = workspace / "Stress_settings.txt"
    if not settings_path.exists():
        raise FileNotFoundError(f"Could not find {settings_path}")

    settings = load_settings(settings_path)
    dem_files = sorted(workspace.rglob("*.dem"))
    if not dem_files:
        raise FileNotFoundError(f"No .dem files found under {workspace}")

    for dem_path in dem_files:
        process_dem_file(dem_path, settings)


if __name__ == "__main__":
    main()