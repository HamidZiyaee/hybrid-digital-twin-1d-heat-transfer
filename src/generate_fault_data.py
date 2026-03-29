from src.simulate_physics import run_simulation, thermal_ode_general
import matplotlib.pyplot as plt
import numpy as np
from src.simulate_physics import heat_input
from scipy.integrate import solve_ivp


def add_measurement_noise(sol):
    rng = np.random.default_rng(42)
    noise_std = 0.3

    T1_true = sol.y[0]
    T3_true = sol.y[2]
    T5_true = sol.y[4]

    T1_meas = T1_true + rng.normal(0, noise_std, size=len(T1_true))
    T3_meas = T3_true + rng.normal(0, noise_std, size=len(T3_true))
    T5_meas = T5_true + rng.normal(0, noise_std, size=len(T5_true))

    return {
    "T1_meas": T1_meas,
    "T3_meas": T3_meas,
    "T5_meas": T5_meas
}


# after 180 seconds, Sensor B begins drifting upward by 0.01 °C/s
def add_sensor_drift_fault(meas_data, sol, drift_start=180, drift_rate=0.01):
    drifted_data = {name: values.copy() for name, values in meas_data.items()}

    mask = sol.t >= drift_start

    # Sensor B = middle sensor = T3
    drifted_data["T3_meas"][mask] += drift_rate * (sol.t[mask] - drift_start)

    return drifted_data


# after 180 seconds, increase heat loss at node 3 by 0.01 °C/s.

def simulate_process_fault(t_fault=180, t_end=300, n_nodes=5, T_amb=25.0, h_base=0.1):
    T0 = np.ones(n_nodes) * T_amb

    # Normal operation
    h_normal = np.ones(n_nodes) * h_base
    t_eval1 = np.linspace(0, t_fault, 300)

    sol1 = solve_ivp(
        lambda t, T: thermal_ode_general(t, T, h_normal),
        (0, t_fault),
        T0,
        t_eval=t_eval1
    )

    # Faulted operation: increased heat loss at node 3
    T_fault0 = sol1.y[:, -1]
    h_fault = np.ones(n_nodes) * h_base
    h_fault[2] = 0.4   # node 3 has stronger heat loss

    t_eval2 = np.linspace(t_fault, t_end, 200)

    sol2 = solve_ivp(
        lambda t, T: thermal_ode_general(t, T, h_fault),
        (t_fault, t_end),
        T_fault0,
        t_eval=t_eval2
    )

    # Concatenate time and state
    t_full = np.concatenate([sol1.t, sol2.t[1:]])
    y_full = np.hstack([sol1.y, sol2.y[:, 1:]])

    return t_full, y_full

def add_measurement_noise_to_array(y_full, noise_std=0.3):
    rng = np.random.default_rng(42)

    T1_true = y_full[0]
    T3_true = y_full[2]
    T5_true = y_full[4]

    return {
        "T1_meas": T1_true + rng.normal(0, noise_std, size=len(T1_true)),
        "T3_meas": T3_true + rng.normal(0, noise_std, size=len(T3_true)),
        "T5_meas": T5_true + rng.normal(0, noise_std, size=len(T5_true)),
    }


def get_baseline_solution():
    return run_simulation()


if __name__ == "__main__":
    sol = run_simulation()
    meas_data = add_measurement_noise(sol)
    drifted_data = add_sensor_drift_fault(meas_data, sol)

    t_faulted, y_faulted = simulate_process_fault()
    fault_meas = add_measurement_noise_to_array(y_faulted)

    plt.figure(figsize=(10, 6))
    # 1. True simulation (normal, node 3)
    plt.plot(sol.t, sol.y[2], label="Normal True (Node 3)")
    # 2. Measured noisy (normal, node 3)
    plt.plot(sol.t, meas_data["T3_meas"], alpha=0.7, label="Normal Measured Noisy (Node 3)")
    # 3. Sensor drift (node 3)
    plt.plot(sol.t, drifted_data["T3_meas"], alpha=0.7, label="Sensor Drift (Node 3)")
    # 4. Process fault with noise (fault simulation, node 3)
    plt.plot(t_faulted, fault_meas["T3_meas"], alpha=0.7, label="Process Fault Noisy (Node 3)")
    plt.axvline(180, linestyle="--", color='k', label="Fault Start")
    plt.xlabel("Time (s)")
    plt.ylabel("Temperature (C)")
    plt.title("Node 3: Comparison of Normal, Drift, and Process Fault Scenarios")
    plt.legend()
    plt.grid(True)
    plt.show()