# Hybrid Digital Twin for a 1D Thermal System

Physics-based simulation, residual monitoring, and residual learning for anomaly detection in thermal time-series data.

## Overview

This project demonstrates a compact hybrid digital twin workflow for a simplified one-dimensional thermal system. A first-principles thermal model is used to simulate expected behavior, synthetic sensor measurements are generated under normal and faulty conditions, and residuals between measured and predicted behavior are analyzed to detect anomalies.

The project then extends the physics model with a machine learning residual model, creating a hybrid predictor that improves temperature estimation while preserving physical interpretability.

## Why This Project Matters

In industrial monitoring, raw sensor values are often not enough to determine whether a system is healthy. A temperature that looks high may still be normal for the current operating condition.

The more useful question is:

"Is the measured behavior deviating from what the physics model expects?"

That difference is the residual:

```text
residual = measured_temperature - physics_prediction
```

This is the core signal used for anomaly detection in a digital twin workflow.

## System Description

The physical system is modeled as a 1D thermal domain with 5 lumped nodes:

- heat input is applied at the left boundary
- heat propagates through neighboring nodes by conduction
- each node loses heat to the environment through convection
- temperatures are observed through synthetic sensors
  ```
  Heat Input
      ↓
   [ T1 ] ⇄ [ T2 ] ⇄ [ T3 ] ⇄ [ T4 ] ⇄ [ T5 ]
     ↓        ↓        ↓        ↓        ↓
  Ambient  Ambient  Ambient  Ambient  Ambient
  (loss)    (loss)   (loss)   (loss)   (loss)
  ```

Sensors:

- T1 → Sensor A
- T3 → Sensor B
- T5 → Sensor C

The governing equation for node `i` is:

**For node i:**

<p style="font-size:2em;"><strong>C dTᵢ/dt = k (Tᵢ₊₁ − 2Tᵢ + Tᵢ₋₁) − h (Tᵢ − Tₐₘᵦ) + qᵢ</strong></p>

**Where:**

- Tᵢ: temperature at node i  
- C: thermal capacitance  
- k: effective conduction term  
- h: convective loss term  
- Tₐₘᵦ: ambient temperature  
- qᵢ: heat input  

The system is solved numerically with `scipy.integrate.solve_ivp`.

## Digital Twin Workflow

The project currently implements the following pipeline:

1. Simulate baseline thermal behavior from physics.
2. Generate synthetic sensor measurements with Gaussian noise.
3. Inject a sensor drift fault.
4. Inject a process fault by increasing heat loss at one node.
5. Compute residuals between measured and expected behavior.
6. Estimate anomaly thresholds from normal residual statistics.
7. Flag anomalies using a `mu +/- 3 sigma` rule.
8. Train a machine learning model to learn residual corrections.
9. Compare pure physics predictions against hybrid predictions.

## Fault Scenarios

Three monitoring cases are used:

- `Normal case`: noisy measurements around the nominal physics solution
- `Sensor drift case`: a gradually increasing bias is added to the Node 3 sensor
- `Process fault case`: node 3 experiences increased heat loss, changing the physical behavior

This gives two distinct anomaly types:

- instrumentation fault
- process fault

## Hybrid Model

Instead of replacing the physics model, machine learning is used to learn the residual:

```text
predicted_residual = f(time, physics_temperature, heat_input)
hybrid_prediction = physics_prediction + predicted_residual
```

The current implementation uses a `RandomForestRegressor` and evaluates:

- MAE
- RMSE

with a time-ordered train/test split:

- first 80% of the series for training
- last 20% for testing

This reflects a more realistic forecasting and monitoring setup than random splitting.

## Repository Structure

```text
.
├── main.py
├── pyproject.toml
├── notebooks/
│   └── solve_ivp_vs_euler.png
└── src/
    ├── simulate_physics.py
    ├── generate_fault_data.py
    ├── detect_anomalies.py
    ├── train_model.py
    └── visualize_results.py
```

## What Each File Does

- `src/simulate_physics.py`: baseline 1D thermal model and ODE simulation
- `src/generate_fault_data.py`: noisy measurements, sensor drift, and process fault generation
- `src/detect_anomalies.py`: residual computation, threshold estimation, and anomaly flagging
- `src/train_model.py`: feature engineering, time-based split, residual model training, and evaluation
- `src/visualize_results.py`: plots for normal behavior, faults, residuals, anomaly flags, and hybrid-vs-physics comparison
- `main.py`: end-to-end workflow orchestration

## Current Outputs

Running the main workflow produces plots for:

- normal thermal behavior across nodes
- noisy sensor measurements versus physics truth
- sensor drift behavior
- process fault behavior
- residuals under normal operation
- residuals under sensor drift
- anomaly flags for sensor drift
- residuals under process fault
- anomaly flags for process fault
- hybrid prediction versus physics-only prediction

## Getting Started

### Requirements

- Python 3.11+
- NumPy
- SciPy
- Matplotlib
- scikit-learn

These dependencies are declared in `pyproject.toml`.

### Install

If you are using `uv`:

```bash
uv sync
```

Or with `pip`:

```bash
pip install numpy scipy matplotlib scikit-learn
```

## Run

Execute the full workflow from the project root:

```bash
python main.py
```

## Core Monitoring Logic

Residuals are computed against the baseline physics model:

- `normal residual`: noisy measurement minus nominal physics prediction
- `sensor drift residual`: drifted measurement minus nominal physics prediction
- `process fault residual`: faulted measurement minus interpolated nominal physics prediction

The normal residual distribution is used to build thresholds:

```text
lower = mu - 3 * sigma
upper = mu + 3 * sigma
```

An anomaly is flagged whenever the residual leaves this band.

## Interview-Relevant Strengths

This project is intentionally small, but it demonstrates several ideas that are highly relevant to hybrid digital twins:

- physics-informed monitoring
- time-series anomaly detection
- synthetic fault injection
- residual-based health monitoring
- hybrid physics + ML modeling
- interpretable model correction instead of black-box replacement

## Limitations

This is a simplified educational prototype:

- the physics is lumped rather than spatially continuous
- synthetic data is used instead of plant data
- thresholds are statistical rather than adaptive
- the ML model is a baseline regressor rather than a sequence model

## Summary

This repository shows how to turn a simple thermal simulation into a hybrid digital twin monitoring workflow:

- simulate expected behavior with physics
- compare it against measured behavior
- detect anomalies from residuals
- improve prediction accuracy with residual learning

It is a practical foundation for more advanced digital twin applications in industrial monitoring, condition assessment, and predictive maintenance.