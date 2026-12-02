from edempy import Deck
import numpy as np
import matplotlib.pyplot as plt
import math
import os
import csv


def find_nearest(array: np.ndarray, value: float) -> int:
    array = np.asarray(array, dtype=float)
    return int(np.abs(array - value).argmin())


def parse_bool(text: str) -> bool:
    return str(text).strip().lower() in ("true", "1", "yes", "y")


def is_host_particle_type(ptype: str, host_material: str) -> bool:
    ptype_text = str(ptype).strip().lower()
    host_text = str(host_material).strip().lower()
    return bool(host_text) and (ptype_text == host_text or host_text in ptype_text)


def get_particle_angular_velocity_array(particle) -> np.ndarray:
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


def expand_row_to_table(row_raw):
    processed = {}
    max_len = 1

    for key, value in row_raw.items():
        if isinstance(value, (list, tuple, np.ndarray)):
            arr = np.asarray(value)
            processed[key] = arr
            max_len = max(max_len, len(arr))
        else:
            processed[key] = value

    table_rows = []
    for i in range(max_len):
        row = {}
        for key, value in processed.items():
            if isinstance(value, np.ndarray):
                row[key] = value[i] if i < len(value) else ""
            else:
                row[key] = value if i == 0 else ""
        table_rows.append(row)

    return table_rows

def build_particle_data_stress(deck, t_tstep):
    particle_ids = []
    particle_mass_list = []
    particle_radius_list = []

    for ptype in deck.timestep[t_tstep].h5ParticleTypes:
        ids = deck.timestep[t_tstep].particle[ptype].getIds()
        masses = deck.timestep[t_tstep].particle[ptype].getMass()
        radii = deck.timestep[t_tstep].particle[ptype].getSphereRadii()

        particle_ids.extend(ids)
        particle_mass_list.extend(masses)
        particle_radius_list.extend(radii)

    particle_ids = np.asarray(particle_ids, dtype=int)
    particle_mass = np.asarray(particle_mass_list, dtype=float)
    particle_radius = np.asarray(particle_radius_list, dtype=float)
    id2idx = {pid: idx for idx, pid in enumerate(particle_ids)}

    return particle_ids, particle_mass, particle_radius, id2idx

def compute_collision_area_from_radius(first_radius, second_radius, mode="min"):
    first_radius = np.asarray(first_radius, dtype=float)
    second_radius = np.asarray(second_radius, dtype=float)

    if mode == "min":
        r = np.minimum(first_radius, second_radius)
    elif mode == "mean":
        r = 0.5 * (first_radius + second_radius)
    else:
        raise ValueError("mode must be 'min' or 'mean'")

    return np.pi * r**2


def format_time_for_filename(value):
    text = f"{float(value):g}"
    return text.replace("-", "neg_").replace(".", "p")

def build_particle_data(deck, t_tstep):
    particle_ids = []
    particle_mass_list = []

    for ptype in deck.timestep[t_tstep].h5ParticleTypes:
        ids = deck.timestep[t_tstep].particle[ptype].getIds()
        masses = deck.timestep[t_tstep].particle[ptype].getMass()

        particle_ids.extend(ids)
        particle_mass_list.extend(masses)

    particle_ids = np.asarray(particle_ids, dtype=int)
    particle_mass = np.asarray(particle_mass_list, dtype=float)
    id2idx = {pid: idx for idx, pid in enumerate(particle_ids)}

    return particle_ids, particle_mass, id2idx


def build_host_rotation_data(deck, t_tstep, host_particle):
    host_ids = []
    host_radii = []
    host_angular_velocity = []
    matched_types = []

    pnames =list(deck.timestep[t_tstep].particleNames)
    host_type = pnames.index(host_particle) if host_particle in pnames else None

    for ptype in deck.timestep[t_tstep].h5ParticleTypes:
        if not is_host_particle_type(ptype, host_type):
            continue

        particle = deck.timestep[t_tstep].particle[ptype]
        matched_types.append(str(ptype))
        host_ids.extend(particle.getIds())
        host_radii.extend(particle.getSphereRadii())
        host_angular_velocity.extend(get_particle_angular_velocity_array(particle))

    if len(matched_types) == 0:
        available_types = [str(ptype) for ptype in deck.timestep[t_tstep].h5ParticleTypes]
        raise ValueError(
            f"Host particle host '{host_particle}' was not found in particle types: {available_types}"
        )

    host_ids = np.asarray(host_ids, dtype=int)
    host_radii = np.asarray(host_radii, dtype=float)
    host_angular_velocity = np.asarray(host_angular_velocity, dtype=float)

    return host_ids, host_radii, host_angular_velocity


for root, dirs, files in os.walk(os.curdir):
    for dem_file in files:
        if not dem_file.endswith(".dem"):
            continue

        name = dem_file.replace(".dem", "")

        print("-------------------------------------------------------")
        print(f"Loading: {name}.dem")
        print("-------------------------------------------------------")

        deck = Deck(os.path.join(root, dem_file))

        settings_path = os.path.join(root, "Stress_settings.txt")
        if not os.path.exists(settings_path):
            continue

        with open(settings_path, "r") as f:
            preferences = [line.strip() for line in f.readlines()]

        start_time = float(preferences[1])
        end_time = float(preferences[3])
        isCalStressTensor = parse_bool(preferences[5])
        isCalStressIntensity = parse_bool(preferences[7])
        isCalAveColnum = parse_bool(preferences[9])
        isCalColforce = parse_bool(preferences[11])
        plots = preferences[13]
        hostParMaterial = preferences[15]
        extract_data_time = float(preferences[17])
        high_impact_percentile = float(preferences[19]) if len(preferences) > 19 else 80.0

        print("start_time:", start_time)
        print("end_time:", end_time)
        print("isCalStressTensor:", isCalStressTensor)
        print("isCalStressIntensity:", isCalStressIntensity)
        print("isCalAveColnum:", isCalAveColnum)
        print("isCalColforce:", isCalColforce)
        print("plots:", plots)
        print("hostParMaterial:", hostParMaterial)
        print("extract_data_time:", extract_data_time)

        print("-------------------------------------------------------")
        print(f"Processing: {name}.dem")
        print("-------------------------------------------------------")

        timestep_values = np.asarray(deck.timestepValues, dtype=float)
        start_tstep = find_nearest(timestep_values, start_time)
        end_tstep = find_nearest(timestep_values, end_time)
        record_tstep = find_nearest(timestep_values, extract_data_time)

        data_csv_collision = []
        data_csv_particle = []
        data_extract = []
        data_extract_collision = []
        host_rotational_distance_total_by_id = {}
        host_contact_time_total_by_id = {}

        for t_tstep in range(start_tstep, end_tstep):
            print("Processing timestep:", t_tstep, "Time:", deck.timestepValues[t_tstep], "s...\n")

            particle_ids, particle_mass, particle_radius, id2idx = build_particle_data_stress(deck, t_tstep)            
            
            Ntotal = len(particle_ids)
            pid_st = np.asarray(deck.timestep[t_tstep].collision.surfSurf.getFirstIds(), dtype=int)
            pid_nd = np.asarray(deck.timestep[t_tstep].collision.surfSurf.getSecondIds(), dtype=int)
            Ncol_tot_dt = int(deck.timestep[t_tstep].collision.surfSurf.getNumCollisions())

            # ------------------ 1. Collision number ------------------
            Ncol_dt_list = np.zeros(Ntotal, dtype=int)
            for p1, p2 in zip(pid_st, pid_nd):
                if p1 in id2idx:
                    Ncol_dt_list[id2idx[p1]] += 1
                if p2 in id2idx:
                    Ncol_dt_list[id2idx[p2]] += 1

            Ave_Ncol_dt = np.sum(Ncol_dt_list) / Ntotal if Ntotal > 0 else 0.0

            # print("Ncol_dt_list =", Ncol_dt_list, "sum Ncol_dt_list =", np.sum(Ncol_dt_list))
            # print("Ave_Ncol_dt (all particles) =", Ave_Ncol_dt, "all particles =", Ntotal)

            # --------- 1.1. Contact duration and collision frequency ---------
            contact_start_times = np.asarray(
                deck.timestep[t_tstep].collision.surfSurf.getStartTime(),
                dtype=float
            ) if Ncol_tot_dt > 0 else np.array([], dtype=float)
            contact_end_times = np.asarray(
                deck.timestep[t_tstep].collision.surfSurf.getEndTimes(),
                dtype=float
            ) if Ncol_tot_dt > 0 else np.array([], dtype=float)
            
            if len(contact_start_times) > 0 and len(contact_end_times) > 0:
                contact_duration_per_collision = contact_end_times - contact_start_times
                Ave_contact_duration_per_collision = np.mean(contact_duration_per_collision) if len(contact_duration_per_collision) > 0 else 0.0
                total_collision_time = np.sum(contact_duration_per_collision) if len(contact_duration_per_collision) > 0 else 0.0
                average_collision_time = total_collision_time / Ncol_tot_dt if Ncol_tot_dt > 0 else 0.0
            else:
                contact_duration_per_collision = np.array([], dtype=float)
                Ave_contact_duration_per_collision = 0.0
                total_collision_time = 0.0
                average_collision_time = 0.0
            
            # Collision frequency = number of collision events per unit time
            if t_tstep > 0:
                delta_time_for_frequency = float(deck.timestepValues[t_tstep] - deck.timestepValues[t_tstep - 1])
            else:
                delta_time_for_frequency = 0.0
            
            collision_frequency = Ncol_tot_dt / delta_time_for_frequency if delta_time_for_frequency > 0 else 0.0

            # ------------------ 2. Collision force ------------------
            # print("Calculating collision forces for timestep:", t_tstep, "Time:", deck.timestepValues[t_tstep], "s...\n")

            total_Normal_Force = np.asarray(
                deck.timestep[t_tstep].collision.surfSurf.getTotalNormalForce(),
                dtype=float
            )
            total_Tangential_Force = np.asarray(
                deck.timestep[t_tstep].collision.surfSurf.getTotalTangentialForce(),
                dtype=float
            )

            if not (
                len(pid_st) == len(pid_nd) == len(total_Normal_Force) == len(total_Tangential_Force) == Ncol_tot_dt
            ):
                print("Error: Length mismatch.")
                print(f"len(pid_st) = {len(pid_st)}")
                print(f"len(pid_nd) = {len(pid_nd)}")
                print(f"len(total_Normal_Force) = {len(total_Normal_Force)}")
                print(f"len(total_Tangential_Force) = {len(total_Tangential_Force)}")
                continue

            total_Normalforce_per_particle = np.zeros((Ntotal, 3), dtype=float)
            total_Tangentialforce_per_particle = np.zeros((Ntotal, 3), dtype=float)

            for i in range(Ncol_tot_dt):
                p1 = pid_st[i]
                p2 = pid_nd[i]
                fn = total_Normal_Force[i]
                ft = total_Tangential_Force[i]

                if p1 in id2idx:
                    total_Normalforce_per_particle[id2idx[p1]] += fn
                    total_Tangentialforce_per_particle[id2idx[p1]] += ft

                if p2 in id2idx:
                    total_Normalforce_per_particle[id2idx[p2]] -= fn
                    total_Tangentialforce_per_particle[id2idx[p2]] -= ft

            # tổng lực đúng là tổng vector
            Collision_Force = total_Normalforce_per_particle + total_Tangentialforce_per_particle
            Collision_force_magnitude = np.linalg.norm(Collision_Force, axis=1)

            Ave_TotalColForce_per_particle = np.zeros(Ntotal, dtype=float)
            valid_particle = Ncol_dt_list > 0
            Ave_TotalColForce_per_particle[valid_particle] = (
                Collision_force_magnitude[valid_particle] / Ncol_dt_list[valid_particle]
            )

            Sumof_ColForce = np.sum(Collision_force_magnitude)
            Ave_TotalColForce_inSys_byParticle = np.mean(Ave_TotalColForce_per_particle) if Ntotal > 0 else 0.0
            Ave_TotalColForce_inSys_byCollision = Sumof_ColForce / Ncol_tot_dt if Ncol_tot_dt > 0 else 0.0

            # print("Collision_Force shape =", Collision_Force.shape)
            # print("Ave_TotalColForce_per_particle shape =", Ave_TotalColForce_per_particle.shape)
            # print("Sumof_ColForce =", Sumof_ColForce)
            # print("Ave_TotalColForce_inSys_byParticle =", Ave_TotalColForce_inSys_byParticle)
            # print("Ave_TotalColForce_inSys_byCollision =", Ave_TotalColForce_inSys_byCollision)

            # max force per collision
            max_Normal_Force = np.asarray(
                deck.timestep[t_tstep].collision.surfSurf.getMaxNormalForce(),
                dtype=float
            )
            max_Tangential_Force = np.asarray(
                deck.timestep[t_tstep].collision.surfSurf.getMaxTangentialForce(),
                dtype=float
            )

            F_col_Max_per_collision = np.linalg.norm(max_Normal_Force + max_Tangential_Force, axis=1)
            Ave_Fcol_Max_per_collision = np.mean(F_col_Max_per_collision) if len(F_col_Max_per_collision) > 0 else 0.0
            Max_Fcol_Max_per_collision = np.max(F_col_Max_per_collision) if len(F_col_Max_per_collision) > 0 else 0.0

            # Calculate high-impact event fraction based on absolute threshold (mean of max forces)
            if len(F_col_Max_per_collision) > 0:
                threshold = np.mean(F_col_Max_per_collision)
                high_impact_count = np.sum(F_col_Max_per_collision > threshold)
                high_impact_event_fraction = high_impact_count / len(F_col_Max_per_collision)
            else:
                high_impact_event_fraction = 0.0

            # print("Ave_Fcol_Max_per_collision =", Ave_Fcol_Max_per_collision)
            # print("Max_Fcol_Max_per_collision =", Max_Fcol_Max_per_collision)

            # ------------------ 3. Stress intensity ------------------
            print("========================================================================\n")

            normalEnergy = np.asarray(
                deck.timestep[t_tstep].collision.surfSurf.getNormalEnergy(),
                dtype=float
            )
            shearEnergy = np.asarray(
                deck.timestep[t_tstep].collision.surfSurf.getShearEnergy(),
                dtype=float
            )
            dissipationEnergy = np.zeros_like(normalEnergy)

            Ncol = len(normalEnergy)

            if not (len(pid_st) == len(pid_nd) == len(shearEnergy) == len(dissipationEnergy) == Ncol):
                print("Error: Energy length mismatch.")
                continue

            # ----- 3.1 Collision-based SI -----
            SI_normal_per_collision = np.zeros(Ncol, dtype=float)
            SI_shear_per_collision = np.zeros(Ncol, dtype=float)
            SI_diss_per_collision = np.zeros(Ncol, dtype=float)
            SI_total_per_collision = np.zeros(Ncol, dtype=float)
            m_eff_arr = np.zeros(Ncol, dtype=float)

            for i in range(Ncol):
                p1 = pid_st[i]
                p2 = pid_nd[i]

                if p1 not in id2idx or p2 not in id2idx:
                    continue

                m1 = particle_mass[id2idx[p1]]
                m2 = particle_mass[id2idx[p2]]
                m_eff = (m1 * m2) / (m1 + m2) if (m1 + m2) > 0 else 0.0
                m_eff_arr[i] = m_eff

                if m_eff > 0:
                    SI_normal_per_collision[i] = normalEnergy[i] / m_eff
                    SI_shear_per_collision[i] = shearEnergy[i] / m_eff
                    SI_diss_per_collision[i] = dissipationEnergy[i] / m_eff
                    SI_total_per_collision[i] = (
                        normalEnergy[i] + shearEnergy[i] + dissipationEnergy[i]
                    ) / m_eff

            valid_collision = m_eff_arr > 0
            Ave_SI_normal_per_collision = np.mean(SI_normal_per_collision[valid_collision]) if np.any(valid_collision) else 0.0
            Ave_SI_shear_per_collision = np.mean(SI_shear_per_collision[valid_collision]) if np.any(valid_collision) else 0.0
            Ave_SI_diss_per_collision = np.mean(SI_diss_per_collision[valid_collision]) if np.any(valid_collision) else 0.0
            Ave_SI_total_per_collision = np.mean(SI_total_per_collision[valid_collision]) if np.any(valid_collision) else 0.0
            Total_normal_specific_energy_by_collision = np.sum(SI_normal_per_collision[valid_collision]) if np.any(valid_collision) else 0.0
            Total_shear_specific_energy_by_collision = np.sum(SI_shear_per_collision[valid_collision]) if np.any(valid_collision) else 0.0
            Total_specific_energy_by_collision = np.sum(SI_total_per_collision[valid_collision]) if np.any(valid_collision) else 0.0

            # print("Ave_SI_normal_per_collision =", Ave_SI_normal_per_collision)
            # print("Ave_SI_shear_per_collision =", Ave_SI_shear_per_collision)
            # print("Ave_SI_diss_per_collision =", Ave_SI_diss_per_collision)
            # print("Ave_SI_total_per_collision =", Ave_SI_total_per_collision)

            # ----- 3.2 Particle-based accumulated SI -----
            energy_normal_per_particle = np.zeros(Ntotal, dtype=float)
            energy_shear_per_particle = np.zeros(Ntotal, dtype=float)
            energy_diss_per_particle = np.zeros(Ntotal, dtype=float)

            for i in range(Ncol):
                p1 = pid_st[i]
                p2 = pid_nd[i]

                if p1 not in id2idx or p2 not in id2idx:
                    continue

                idx1 = id2idx[p1]
                idx2 = id2idx[p2]

                energy_normal_per_particle[idx1] += 0.5 * normalEnergy[i]
                energy_normal_per_particle[idx2] += 0.5 * normalEnergy[i]

                energy_shear_per_particle[idx1] += 0.5 * shearEnergy[i]
                energy_shear_per_particle[idx2] += 0.5 * shearEnergy[i]

                energy_diss_per_particle[idx1] += 0.5 * dissipationEnergy[i]
                energy_diss_per_particle[idx2] += 0.5 * dissipationEnergy[i]

            SI_normal_per_particle = np.divide(
                energy_normal_per_particle,
                particle_mass,
                out=np.zeros_like(energy_normal_per_particle),
                where=particle_mass > 0
            )
            SI_shear_per_particle = np.divide(
                energy_shear_per_particle,
                particle_mass,
                out=np.zeros_like(energy_shear_per_particle),
                where=particle_mass > 0
            )
            SI_diss_per_particle = np.divide(
                energy_diss_per_particle,
                particle_mass,
                out=np.zeros_like(energy_diss_per_particle),
                where=particle_mass > 0
            )
            SI_total_per_particle = SI_normal_per_particle + SI_shear_per_particle + SI_diss_per_particle

            Ave_SI_normal_per_particle = np.mean(SI_normal_per_particle) if Ntotal > 0 else 0.0
            Ave_SI_shear_per_particle = np.mean(SI_shear_per_particle) if Ntotal > 0 else 0.0
            Ave_SI_diss_per_particle = np.mean(SI_diss_per_particle) if Ntotal > 0 else 0.0
            Ave_SI_total_per_particle = np.mean(SI_total_per_particle) if Ntotal > 0 else 0.0
            Total_normal_specific_energy_by_particle = np.sum(SI_normal_per_particle) if Ntotal > 0 else 0.0
            Total_shear_specific_energy_by_particle = np.sum(SI_shear_per_particle) if Ntotal > 0 else 0.0
            Total_specific_energy_by_particle = np.sum(SI_total_per_particle) if Ntotal > 0 else 0.0

            # print("Ave_SI_normal_per_particle =", Ave_SI_normal_per_particle)
            # print("Ave_SI_shear_per_particle =", Ave_SI_shear_per_particle)
            # print("Ave_SI_diss_per_particle =", Ave_SI_diss_per_particle)
            # print("Ave_SI_total_per_particle =", Ave_SI_total_per_particle)

            # ---------- 4. Stress value and power ----------
            # mean collision duration over all collisions
            if t_tstep > 0:
                mean_collision_duration_all = float(deck.timestepValues[t_tstep] - deck.timestepValues[t_tstep - 1])
            else:
                mean_collision_duration_all = 0.0
            # radii from collision API
            first_radius = np.asarray(deck.timestep[t_tstep].collision.surfSurf.getFirstRadius(), dtype=float)
            second_radius = np.asarray(deck.timestep[t_tstep].collision.surfSurf.getSecondRadius(), dtype=float)
            # area per collision
            A_per_collision = compute_collision_area_from_radius(first_radius, second_radius, mode="mean")
            # total energy per collision
            totalEnergy = normalEnergy + shearEnergy + dissipationEnergy
            # force magnitude per collision
            normal_force_mag_per_collision = np.linalg.norm(total_Normal_Force, axis=1)
            shear_force_mag_per_collision = np.linalg.norm(total_Tangential_Force, axis=1)
            collision_force_mag_per_collision = np.linalg.norm(total_Normal_Force + total_Tangential_Force,axis=1)
            # impulse per collision: J = F * tau
            normal_impulse_per_collision = normal_force_mag_per_collision * mean_collision_duration_all
            shear_impulse_per_collision = shear_force_mag_per_collision * mean_collision_duration_all
            impulse_per_collision = collision_force_mag_per_collision * mean_collision_duration_all
            # print("impulse shape =", impulse_per_collision.shape)
            # collision-based stress value
            normal_stress_value_per_collision = np.divide(normal_impulse_per_collision, mean_collision_duration_all * A_per_collision,
                out=np.zeros_like(normal_impulse_per_collision),
                where=(mean_collision_duration_all > 0) & (A_per_collision > 0)
            )
            shear_stress_value_per_collision = np.divide(shear_impulse_per_collision, mean_collision_duration_all * A_per_collision,
                out=np.zeros_like(shear_impulse_per_collision),
                where=(mean_collision_duration_all > 0) & (A_per_collision > 0)
            )
            stress_value_per_collision = np.divide(impulse_per_collision, mean_collision_duration_all * A_per_collision,
                out=np.zeros_like(impulse_per_collision),
                where=(mean_collision_duration_all > 0) & (A_per_collision > 0)
            )
            # vì tau là cùng một mean cho mọi collision, công thức trên tương đương sumF/A ở từng collision
            # stress_value_per_collision == collision_force_mag_per_collision / A_per_collision
            # collision-based power
            normal_power_per_collision = np.divide(
                normalEnergy,
                mean_collision_duration_all,
                out=np.zeros_like(normalEnergy),
                where=mean_collision_duration_all > 0
            )
            shear_power_per_collision = np.divide(
                shearEnergy,
                mean_collision_duration_all,
                out=np.zeros_like(shearEnergy),
                where=mean_collision_duration_all > 0
            )
            power_per_collision = np.divide(
                totalEnergy,
                mean_collision_duration_all,
                out=np.zeros_like(totalEnergy),
                where=mean_collision_duration_all > 0
            )

            Ave_normal_stress_value_per_collision = np.mean(normal_stress_value_per_collision) if len(normal_stress_value_per_collision) > 0 else 0.0
            Ave_shear_stress_value_per_collision = np.mean(shear_stress_value_per_collision) if len(shear_stress_value_per_collision) > 0 else 0.0
            Ave_stress_value_per_collision = np.mean(stress_value_per_collision) if len(stress_value_per_collision) > 0 else 0.0
            Ave_normal_power_per_collision = np.mean(normal_power_per_collision) if len(normal_power_per_collision) > 0 else 0.0
            Ave_shear_power_per_collision = np.mean(shear_power_per_collision) if len(shear_power_per_collision) > 0 else 0.0
            Ave_power_per_collision = np.mean(power_per_collision) if len(power_per_collision) > 0 else 0.0
            Total_normal_power_by_collision = np.sum(normal_power_per_collision)
            Total_shear_power_by_collision = np.sum(shear_power_per_collision)
            Total_power_by_collision = np.sum(power_per_collision)
            # print("Ave_stress_value_per_collision =", Ave_stress_value_per_collision)
            # print("Ave_power_per_collision =", Ave_power_per_collision)

            # particle area
            A_per_particle = np.pi * particle_radius**2

            normal_impulse_per_particle = np.zeros(Ntotal, dtype=float)
            shear_impulse_per_particle = np.zeros(Ntotal, dtype=float)
            impulse_per_particle = np.zeros(Ntotal, dtype=float)
            energy_normal_per_particle_for_power = np.zeros(Ntotal, dtype=float)
            energy_shear_per_particle_for_power = np.zeros(Ntotal, dtype=float)
            energy_total_per_particle = np.zeros(Ntotal, dtype=float)

            for i in range(Ncol):
                p1 = pid_st[i]
                p2 = pid_nd[i]

                if p1 not in id2idx or p2 not in id2idx:
                    continue

                idx1 = id2idx[p1]
                idx2 = id2idx[p2]

                # chia đều 50/50
                normal_impulse_share = 0.5 * normal_impulse_per_collision[i]
                shear_impulse_share = 0.5 * shear_impulse_per_collision[i]
                impulse_share = 0.5 * impulse_per_collision[i]
                normal_energy_share = 0.5 * normalEnergy[i]
                shear_energy_share = 0.5 * shearEnergy[i]
                energy_share = 0.5 * totalEnergy[i]

                normal_impulse_per_particle[idx1] += normal_impulse_share
                normal_impulse_per_particle[idx2] += normal_impulse_share

                shear_impulse_per_particle[idx1] += shear_impulse_share
                shear_impulse_per_particle[idx2] += shear_impulse_share

                impulse_per_particle[idx1] += impulse_share
                impulse_per_particle[idx2] += impulse_share

                energy_normal_per_particle_for_power[idx1] += normal_energy_share
                energy_normal_per_particle_for_power[idx2] += normal_energy_share

                energy_shear_per_particle_for_power[idx1] += shear_energy_share
                energy_shear_per_particle_for_power[idx2] += shear_energy_share

                energy_total_per_particle[idx1] += energy_share
                energy_total_per_particle[idx2] += energy_share

            normal_stress_value_per_particle = np.divide(
                normal_impulse_per_particle,
                mean_collision_duration_all * A_per_particle,
                out=np.zeros_like(normal_impulse_per_particle),
                where=(mean_collision_duration_all > 0) & (A_per_particle > 0)
            )

            shear_stress_value_per_particle = np.divide(
                shear_impulse_per_particle,
                mean_collision_duration_all * A_per_particle,
                out=np.zeros_like(shear_impulse_per_particle),
                where=(mean_collision_duration_all > 0) & (A_per_particle > 0)
            )

            stress_value_per_particle = np.divide(
                impulse_per_particle,
                mean_collision_duration_all * A_per_particle,
                out=np.zeros_like(impulse_per_particle),
                where=(mean_collision_duration_all > 0) & (A_per_particle > 0)
            )

            normal_power_per_particle = np.divide(
                energy_normal_per_particle_for_power,
                mean_collision_duration_all,
                out=np.zeros_like(energy_normal_per_particle_for_power),
                where=mean_collision_duration_all > 0
            )

            shear_power_per_particle = np.divide(
                energy_shear_per_particle_for_power,
                mean_collision_duration_all,
                out=np.zeros_like(energy_shear_per_particle_for_power),
                where=mean_collision_duration_all > 0
            )

            power_per_particle = np.divide(
                energy_total_per_particle,
                mean_collision_duration_all,
                out=np.zeros_like(energy_total_per_particle),
                where=mean_collision_duration_all > 0
            )

            Ave_normal_stress_value_per_particle = np.mean(normal_stress_value_per_particle) if Ntotal > 0 else 0.0
            Ave_shear_stress_value_per_particle = np.mean(shear_stress_value_per_particle) if Ntotal > 0 else 0.0
            Ave_stress_value_per_particle = np.mean(stress_value_per_particle) if Ntotal > 0 else 0.0
            Ave_normal_power_per_particle = np.mean(normal_power_per_particle) if Ntotal > 0 else 0.0
            Ave_shear_power_per_particle = np.mean(shear_power_per_particle) if Ntotal > 0 else 0.0
            Ave_power_per_particle = np.mean(power_per_particle) if Ntotal > 0 else 0.0
            Total_normal_power_by_particle = np.sum(normal_power_per_particle)
            Total_shear_power_by_particle = np.sum(shear_power_per_particle)
            Total_power_by_particle = np.sum(power_per_particle)
            # print("Ave_stress_value_per_particle =", Ave_stress_value_per_particle)
            # print("Ave_power_per_particle =", Ave_power_per_particle)

            # ---------- 5. Rotational distance (host particle only) ----------
            rotational_distance_per_particle = np.zeros(Ntotal, dtype=float)
            rotational_distance_total_per_particle = np.zeros(Ntotal, dtype=float)
            rotational_distance_contact_xi_per_particle = np.zeros(Ntotal, dtype=int)
            cumulative_contact_time_per_particle = np.zeros(Ntotal, dtype=float)

            if t_tstep > 0:
                delta_time_rotation = float(deck.timestepValues[t_tstep] - deck.timestepValues[t_tstep - 1])
            else:
                delta_time_rotation = 0.0

            host_ids, host_radii, host_angular_velocity = build_host_rotation_data(deck, t_tstep, hostParMaterial)
            host_omega_magnitude = angular_speed_magnitude(host_angular_velocity)
            host_rotational_distance_dt = host_radii * host_omega_magnitude * delta_time_rotation
            host_rotational_distance_total_current_in_contact = []
            host_contact_time_total_current_in_contact = []

            for i, host_id in enumerate(host_ids):
                if host_id in id2idx:
                    particle_idx = id2idx[host_id]
                    xi_contact = int(Ncol_dt_list[particle_idx] > 0)
                    rotational_distance_contact_xi_per_particle[particle_idx] = xi_contact
                    rotational_distance_per_particle[particle_idx] = host_rotational_distance_dt[i]
                    previous_total = host_rotational_distance_total_by_id.get(int(host_id), 0.0)
                    previous_contact_time = host_contact_time_total_by_id.get(int(host_id), 0.0)

                    if xi_contact:
                        updated_total = previous_total + float(host_rotational_distance_dt[i])
                        host_rotational_distance_total_by_id[int(host_id)] = updated_total
                        updated_contact_time = previous_contact_time + delta_time_rotation
                        host_contact_time_total_by_id[int(host_id)] = updated_contact_time
                        host_rotational_distance_total_current_in_contact.append(updated_total)
                        host_contact_time_total_current_in_contact.append(updated_contact_time)
                    else:
                        updated_total = previous_total
                        updated_contact_time = previous_contact_time

                    rotational_distance_total_per_particle[particle_idx] = updated_total
                    cumulative_contact_time_per_particle[particle_idx] = updated_contact_time

            Ave_rotational_distance_per_host_particle = np.mean(host_rotational_distance_dt) if len(host_rotational_distance_dt) > 0 else 0.0
            Ave_rotational_distance_total_per_host_particle = (
                np.mean(host_rotational_distance_total_current_in_contact)
                if len(host_rotational_distance_total_current_in_contact) > 0 else 0.0
            )
            Ave_cumulative_contact_time_per_host_particle = (
                np.mean(host_contact_time_total_current_in_contact)
                if len(host_contact_time_total_current_in_contact) > 0 else 0.0
            )

            # ------------------ save summary ------------------
            data_csv_collision.append({
                'time': deck.timestepValues[t_tstep],
                'number_of_collisions': Ncol_tot_dt,
                'Ave_contact_duration_per_collision': Ave_contact_duration_per_collision,
                'total_collision_time': total_collision_time,
                'average_collision_time': average_collision_time,
                'collision_frequency': collision_frequency,
                'Ave_TotalColForce_inSys_byCollision': Ave_TotalColForce_inSys_byCollision,
                'Ave_Fcol_Max_per_collision': Ave_Fcol_Max_per_collision,
                'Max_Fcol_Max_per_collision': Max_Fcol_Max_per_collision,
                'high_impact_event_fraction': high_impact_event_fraction,
                'Ave_SI_normal_per_collision': Ave_SI_normal_per_collision,
                'Ave_SI_shear_per_collision': Ave_SI_shear_per_collision,
                'Ave_SI_total_per_collision': Ave_SI_total_per_collision,
                'Total_normal_specific_energy_by_collision': Total_normal_specific_energy_by_collision,
                'Total_shear_specific_energy_by_collision': Total_shear_specific_energy_by_collision,
                'Total_specific_energy_by_collision': Total_specific_energy_by_collision,
                'Ave_SI_normal_per_particle': Ave_SI_normal_per_particle,
                'Ave_SI_shear_per_particle': Ave_SI_shear_per_particle,
                'Ave_SI_total_per_particle': Ave_SI_total_per_particle,
                'Ave_normal_stress_value_per_collision': Ave_normal_stress_value_per_collision,
                'Ave_shear_stress_value_per_collision': Ave_shear_stress_value_per_collision,
                'Ave_stress_value_per_collision': Ave_stress_value_per_collision,
                'Ave_normal_power_per_collision': Ave_normal_power_per_collision,
                'Ave_shear_power_per_collision': Ave_shear_power_per_collision,
                'Ave_power_per_collision': Ave_power_per_collision,
                'Total_normal_power_by_collision':Total_normal_power_by_collision,
                'Total_shear_power_by_collision':Total_shear_power_by_collision,
                'Total_power_by_collision':Total_power_by_collision,
                'Ave_rotational_distance_per_host_particle': Ave_rotational_distance_per_host_particle,
                'Ave_rotational_distance_total_per_host_particle': Ave_rotational_distance_total_per_host_particle,
                'Ave_cumulative_contact_time_per_host_particle': Ave_cumulative_contact_time_per_host_particle,
            })

            data_csv_particle.append({
                'time': deck.timestepValues[t_tstep],
                'number_of_collisions': Ncol_tot_dt,
                'Ave_number_of_collisions_per_particle': Ave_Ncol_dt,
                'Ave_contact_duration_per_collision': Ave_contact_duration_per_collision,
                'total_collision_time': total_collision_time,
                'average_collision_time': average_collision_time,
                'collision_frequency': collision_frequency,
                'Ave_TotalColForce_inSys_byParticle': Ave_TotalColForce_inSys_byParticle,
                'high_impact_event_fraction': high_impact_event_fraction,
                'Ave_SI_normal_per_particle': Ave_SI_normal_per_particle,
                'Ave_SI_shear_per_particle': Ave_SI_shear_per_particle,
                'Ave_SI_total_per_particle': Ave_SI_total_per_particle,
                'Total_normal_specific_energy_by_particle': Total_normal_specific_energy_by_particle,
                'Total_shear_specific_energy_by_particle': Total_shear_specific_energy_by_particle,
                'Total_specific_energy_by_particle': Total_specific_energy_by_particle,
                'Ave_normal_stress_value_per_particle': Ave_normal_stress_value_per_particle,
                'Ave_shear_stress_value_per_particle': Ave_shear_stress_value_per_particle,
                'Ave_stress_value_per_particle': Ave_stress_value_per_particle,
                'Ave_normal_power_per_particle': Ave_normal_power_per_particle,
                'Ave_shear_power_per_particle': Ave_shear_power_per_particle,
                'Ave_power_per_particle': Ave_power_per_particle,
                'Total_normal_power_by_particle':Total_normal_power_by_particle,
                'Total_shear_power_by_particle':Total_shear_power_by_particle,
                'Total_power_by_particle':Total_power_by_particle,
                'Ave_rotational_distance_per_host_particle': Ave_rotational_distance_per_host_particle,
                'Ave_rotational_distance_total_per_host_particle': Ave_rotational_distance_total_per_host_particle,
                'Ave_cumulative_contact_time_per_host_particle': Ave_cumulative_contact_time_per_host_particle,
            })

            # ------------------ extract one timestep ------------------
            if t_tstep == record_tstep:
                row_raw = {
                    'time': deck.timestepValues[t_tstep],
                    'particle_id': particle_ids,
                    'particle_mass': particle_mass,
                    'collision_number_per_particle': Ncol_dt_list,
                    'Ave_TotalColForce_per_particle': Ave_TotalColForce_per_particle,
                    'SI_normal_per_particle': SI_normal_per_particle,
                    'SI_shear_per_particle': SI_shear_per_particle,
                    'SI_total_per_particle': SI_total_per_particle,
                    'specific_energy_normal_per_particle': SI_normal_per_particle,
                    'specific_energy_shear_per_particle': SI_shear_per_particle,
                    'specific_energy_total_per_particle': SI_total_per_particle,
                    'normal_stress_value_per_particle': normal_stress_value_per_particle,
                    'shear_stress_value_per_particle': shear_stress_value_per_particle,
                    'stress_value_per_particle': stress_value_per_particle,
                    'normal_power_per_particle': normal_power_per_particle,
                    'shear_power_per_particle': shear_power_per_particle,
                    'power_per_particle': power_per_particle,
                    'rotational_distance_contact_xi_per_particle': rotational_distance_contact_xi_per_particle,
                    'rotational_distance_per_particle': rotational_distance_per_particle,
                    'rotational_distance_total_per_particle': rotational_distance_total_per_particle,
                    'cumulative_contact_time_per_particle': cumulative_contact_time_per_particle
                }
                data_extract.extend(expand_row_to_table(row_raw))

                row_collision_raw = {
                    'time': deck.timestepValues[t_tstep],
                    'collision_id': np.arange(Ncol, dtype=int),
                    'first_particle_id': pid_st,
                    'second_particle_id': pid_nd,
                    'specific_energy_normal_per_collision': SI_normal_per_collision,
                    'specific_energy_shear_per_collision': SI_shear_per_collision,
                    'specific_energy_total_per_collision': SI_total_per_collision,
                    'collision_area': A_per_collision,
                    'normal_force_magnitude_per_collision': normal_force_mag_per_collision,
                    'shear_force_magnitude_per_collision': shear_force_mag_per_collision,
                    'total_force_magnitude_per_collision': collision_force_mag_per_collision,
                    'normal_stress_value_per_collision': normal_stress_value_per_collision,
                    'shear_stress_value_per_collision': shear_stress_value_per_collision,
                    'stress_value_per_collision': stress_value_per_collision,
                    'normal_power_per_collision': normal_power_per_collision,
                    'shear_power_per_collision': shear_power_per_collision,
                    'power_per_collision': power_per_collision
                }
                data_extract_collision.extend(expand_row_to_table(row_collision_raw))

        # ------------------ write files after loop ------------------
        extract_time_text = format_time_for_filename(extract_data_time)

        if len(data_extract) > 0:
            output_file_extract = os.path.join(root, f"{name}_particle_extracted_at_{extract_time_text}.csv")
            with open(output_file_extract, mode='w', newline='') as csv_file:
                fieldnames = list(data_extract[0].keys())
                writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(data_extract)

        if len(data_extract_collision) > 0:
            output_file_extract_collision = os.path.join(root, f"{name}_collision_extracted_at_{extract_time_text}.csv")
            with open(output_file_extract_collision, mode='w', newline='') as csv_file:
                fieldnames = list(data_extract_collision[0].keys())
                writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(data_extract_collision)

        if len(data_csv_collision) > 0:
            output_file_summary_collision = os.path.join(root, f"{name}_collision_over_time.csv")
            with open(output_file_summary_collision, mode='w', newline='') as csv_file:
                fieldnames = list(data_csv_collision[0].keys())
                writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(data_csv_collision)

            print(f"Data saved to {output_file_summary_collision}")

        if len(data_csv_particle) > 0:
            output_file_summary_particle = os.path.join(root, f"{name}_particle_over_time.csv")
            with open(output_file_summary_particle, mode='w', newline='') as csv_file:
                fieldnames = list(data_csv_particle[0].keys())
                writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(data_csv_particle)

            print(f"Data saved to {output_file_summary_particle}")
