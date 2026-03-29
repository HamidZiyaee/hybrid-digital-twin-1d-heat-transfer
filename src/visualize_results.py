

import numpy as np


def plot_normal_behavior(sol):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))

    for i in range(sol.y.shape[0]):
        ax.plot(sol.t, sol.y[i], label=f'Node {i+1}')

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (C)")
    ax.set_title("Normal Operation - Temperature Distribution")
    ax.legend()
    ax.grid(True)
    plt.show()
    plt.close(fig)

def plot_sensor_noise(sol, meas_data):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(sol.t, sol.y[2], label='True (Node 3)')
    ax.plot(sol.t, meas_data["T3_meas"], label='Measured (Noisy)', alpha=0.7)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (C)")
    ax.set_title("Sensor Noise vs True Temperature")
    ax.legend()
    ax.grid(True)
    plt.show()
    plt.close(fig)

def plot_sensor_drift(sol, meas_data, drifted_data):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(sol.t, sol.y[2], label='True')
    ax.plot(sol.t, meas_data["T3_meas"], label='Noisy')
    ax.plot(sol.t, drifted_data["T3_meas"], label='Drifted')

    ax.axvline(180, linestyle='--', label='Fault Start')

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (C)")
    ax.set_title("Sensor Drift Fault (Node 3)")
    ax.legend()
    ax.grid(True)
    plt.show()
    plt.close(fig)

def plot_process_fault(sol, t_faulted, y_faulted, fault_meas):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))

    # Normal system
    ax.plot(sol.t, sol.y[2], label='Normal True')

    # Faulted system
    ax.plot(t_faulted, y_faulted[2], label='Faulted True')

    # Measured
    ax.plot(t_faulted, fault_meas["T3_meas"], alpha=0.7, label='Measured')

    ax.axvline(180, linestyle='--', label='Fault Start')

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (C)")
    ax.set_title("Process Fault - Increased Heat Loss at Node 3")
    ax.legend()
    ax.grid(True)
    plt.show()
    plt.close(fig)


def plot_residuals(time, residual, lower, upper, title="Residual Analysis"):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(time, residual, label="Residual")
    ax.axhline(upper, linestyle="--", label="Upper Threshold")
    ax.axhline(lower, linestyle="--", label="Lower Threshold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Residual (C)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
    plt.show()
    plt.close(fig)


def plot_anomaly_flags(time, residual, flags, lower, upper, title="Anomaly Detection"):
    import matplotlib.pyplot as plt

    time = np.asarray(time)
    residual = np.asarray(residual)
    flags = np.asarray(flags)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(time, residual, label="Residual")
    ax.axhline(upper, linestyle="--", label="Upper Threshold")
    ax.axhline(lower, linestyle="--", label="Lower Threshold")
    ax.scatter(time[flags], residual[flags], label="Anomalies")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Residual (C)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
    plt.show()
    plt.close(fig)

def plot_hybrid_vs_physics(time, measured, physics_pred, hybrid_pred, title="Hybrid vs Physics"):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))
    plt.plot(time, measured, label="Measured", alpha=0.7)
    plt.plot(time, physics_pred, label="Physics Prediction")
    plt.plot(time, hybrid_pred, label="Hybrid Prediction")
    plt.xlabel("Time (s)")
    plt.ylabel("Temperature (C)")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()
    