import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Parameters
n_nodes = 5
C = 10.0          # thermal capacitance
k = 0.5           # conduction coefficient
h = 0.1           # convection coefficient
T_amb = 25.0      # ambient temperature (C)

# Heat input only at node 0
def heat_input(t):
    return 20.0 if t >= 10 else 0.0

def thermal_ode_general(t, T, h_profile):
    dTdt = np.zeros_like(T)

    for i in range(n_nodes):
        conduction = 0.0

        if i > 0:
            conduction += k * (T[i-1] - T[i])
        if i < n_nodes - 1:
            conduction += k * (T[i+1] - T[i])

        convection = -h_profile[i] * (T[i] - T_amb)
        q = heat_input(t) if i == 0 else 0.0

        dTdt[i] = (conduction + convection + q) / C

    return dTdt


def thermal_ode(t, T):
    h_profile = np.ones(n_nodes) * h
    return thermal_ode_general(t, T, h_profile)

def run_simulation(t_span=(0, 300), n_eval_points=500, T0=None):
    if T0 is None:
        T0 = np.ones(n_nodes) * T_amb

    t_eval = np.linspace(*t_span, n_eval_points)
    return solve_ivp(thermal_ode, t_span, T0, t_eval=t_eval)


def plot_solution(sol):
    for i in range(n_nodes):
        plt.plot(sol.t, sol.y[i], label=f"Node {i+1}")

    plt.xlabel("Time (s)")
    plt.ylabel("Temperature (C)")
    plt.title("1D Lumped Thermal System - Normal Operation")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    sol = run_simulation()
    plot_solution(sol)