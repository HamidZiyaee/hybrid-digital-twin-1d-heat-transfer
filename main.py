from src.visualize_results import (
    plot_normal_behavior,
    plot_sensor_noise,
    plot_sensor_drift,
    plot_process_fault,
    plot_residuals,
    plot_anomaly_flags,
)
from src.generate_fault_data import (
    add_measurement_noise,
    add_sensor_drift_fault,
    add_measurement_noise_to_array,
    get_baseline_solution,
    simulate_process_fault,
)
from src.detect_anomalies import (
    compute_residual,
    compute_thresholds,
    detect_anomalies,
)
import numpy as np

from src.train_model import build_features, train_residual_model, evaluate_predictions
from src.simulate_physics import heat_input
from src.visualize_results import plot_hybrid_vs_physics
from src.train_model import time_series_split
from src.llm_explainer import (
    generate_anomaly_report,
    save_report_markdown,
)
from src.llm_explainer import build_anomaly_summary  # <-- Key fix



def main():
    print("Hello from 4-hybrid-digital-twin-1d-heat-transfer!")
    sol = get_baseline_solution()
    meas_data = add_measurement_noise(sol)
    drifted_data = add_sensor_drift_fault(meas_data, sol)
    t_faulted, y_faulted = simulate_process_fault()
    fault_meas = add_measurement_noise_to_array(y_faulted)

    plot_normal_behavior(sol)
    plot_sensor_noise(sol, meas_data)
    plot_sensor_drift(sol, meas_data, drifted_data)
    plot_process_fault(sol, t_faulted, y_faulted, fault_meas)

    res_normal = compute_residual(meas_data["T3_meas"], sol.y[2])
    lower, upper, mu, sigma = compute_thresholds(res_normal, n_sigma=3)
    print(f"Residual mean = {mu:.4f}, std = {sigma:.4f}")

    res_drift = compute_residual(drifted_data["T3_meas"], sol.y[2])
    flags_drift = detect_anomalies(res_drift, lower, upper)

    baseline_node3_interp = np.interp(t_faulted, sol.t, sol.y[2])
    res_process = compute_residual(fault_meas["T3_meas"], baseline_node3_interp)
    flags_process = detect_anomalies(res_process, lower, upper)

    plot_residuals(sol.t, res_normal, lower, upper, title="Residuals - Normal Case")
    plot_residuals(sol.t, res_drift, lower, upper, title="Residuals - Sensor Drift Case")
    plot_anomaly_flags(
        sol.t,
        res_drift,
        flags_drift,
        lower,
        upper,
        title="Anomaly Detection - Sensor Drift",
    )

    plot_residuals(t_faulted, res_process, lower, upper, title="Residuals - Process Fault Case")
    plot_anomaly_flags(
        t_faulted,
        res_process,
        flags_process,
        lower,
        upper,
        title="Anomaly Detection - Process Fault",
    )

    # Build features
    X_normal = build_features(sol.t, sol.y[2], heat_input)
    y_normal = res_normal

    # Time-based split
    X_train, X_test, y_train, y_test = time_series_split(X_normal, y_normal, 0.8)

    # Train
    model = train_residual_model(X_train, y_train)

    # Predict
    residual_pred_train = model.predict(X_train)
    residual_pred_test = model.predict(X_test)

    # Hybrid predictions
    hybrid_train = sol.y[2][:len(X_train)] + residual_pred_train
    hybrid_test = sol.y[2][len(X_train):] + residual_pred_test

    # Physics-only
    physics_train = sol.y[2][:len(X_train)]
    physics_test = sol.y[2][len(X_train):]

    metrics_physics_train = evaluate_predictions(meas_data["T3_meas"][:len(X_train)], physics_train)
    metrics_physics_test = evaluate_predictions(meas_data["T3_meas"][len(X_train):], physics_test)

    # Hybrid
    metrics_hybrid_train = evaluate_predictions(meas_data["T3_meas"][:len(X_train)], hybrid_train)
    metrics_hybrid_test = evaluate_predictions(meas_data["T3_meas"][len(X_train):], hybrid_test)

    print("Physics Train:", metrics_physics_train)
    print("Physics Test:", metrics_physics_test)
    print("Hybrid Train:", metrics_hybrid_train)
    print("Hybrid Test:", metrics_hybrid_test)

    plot_hybrid_vs_physics(
        sol.t[len(X_train):],
        meas_data["T3_meas"][len(X_train):],
        physics_test,
        hybrid_test,
        title="Node 3 - Measured vs Physics vs Hybrid (Test)"
    )

    # Build summaries FIRST (deterministic, no LLM here)
    summary_drift = build_anomaly_summary(
        node_name="T3",
        time=sol.t,
        measured=drifted_data["T3_meas"],
        predicted=sol.y[2],
        residual=res_drift,
        flags=flags_drift,
    )

    summary_process = build_anomaly_summary(
        node_name="T3",
        time=t_faulted,
        measured=fault_meas["T3_meas"],
        predicted=baseline_node3_interp,
        residual=res_process,
        flags=flags_process,
    )

    print("\n=== Drift Summary ===")
    print(summary_drift)

    print("\n=== Process Summary ===")
    print(summary_process)

    # Now LLM step only takes the summary!
    report_drift = generate_anomaly_report(summary_drift)
    print(report_drift)
    save_report_markdown(report_drift, "reports/drift_report.md")

    report_process = generate_anomaly_report(summary_process)
    print(report_process)
    save_report_markdown(report_process, "reports/process_fault_report.md")

    return {
        "drift_anomalies": int(flags_drift.sum()),
        "process_anomalies": int(flags_process.sum()),
        "normal_threshold_lower": float(lower),
        "normal_threshold_upper": float(upper),
    }

if __name__ == "__main__":
    main()
