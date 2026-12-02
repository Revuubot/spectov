# CausalTwin Reproducible Evaluation & Baseline Benchmark Report

- **Generated At:** `2026-12-02T12:01:38.824611+00:00`
- **Evaluation Protocol:** 4 Dynamical Twin Domains × 3 Seeds = **12 Crisis Episodes** (360 ticks/episode, horizon $H=20$)
- **Oracle Evaluation:** Every recommended intervention is executed directly inside the **hidden Ground-Truth Differential/Difference Physics Simulator** (`oracle_simulate_do`) to measure true causal remediation vs. correlation traps.

## 1. Aggregate Performance Across All Domains

| Method | Edge Precision | Edge Recall | Structural F1 ↑ | SHD ↓ | ACE-MAE ↓ | Pre-Risk | True Oracle Post-Risk ↓ | Crisis Stabilized (≤20%) ↑ | Backfire Rate ↓ | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CausalTwin (II-DYNOTEARS + MinDo)** | 0.912 | 0.890 | **0.894** | 2.50 | 0.0505 | 83.7% | **14.8%** | **91.7%** | 0.0% | 2568.1 |
| **GBDT-SHAP (Associative ML)** | 0.298 | 0.163 | **0.211** | 15.00 | 0.0845 | 83.7% | **83.8%** | **0.0%** | 0.0% | 192.4 |
| **GBDT-SHAP (Actuators-Only)** | 0.298 | 0.163 | **0.211** | 15.00 | 0.0845 | 83.7% | **47.6%** | **8.3%** | 0.0% | 192.4 |
| **VAR-Granger (Lag-Only Linear)** | 0.544 | 0.618 | **0.564** | 11.00 | 0.1221 | 83.7% | **54.3%** | **33.3%** | 16.7% | 69.7 |
| **PC-Obs (Static Observational DAG)** | 0.371 | 0.383 | **0.374** | 12.58 | 0.0889 | 83.7% | **50.2%** | **41.7%** | 16.7% | 57.4 |

## 2. Per-Domain Breakdown

### 300mm RF Plasma Etch Chamber (`Semiconductor Manufacturing`)

| Method | Structural F1 ↑ | SHD ↓ | ACE-MAE ↓ | Pre-Risk | Oracle Post-Risk ↓ | Stabilized ↑ | Backfire ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| CausalTwin (II-DYNOTEARS + MinDo) | 0.901 | 2.67 | 0.0405 | 86.4% | 16.0% | 100.0% | 0.0% |
| GBDT-SHAP (Associative ML) | 0.200 | 16.00 | 0.0615 | 86.4% | 86.3% | 0.0% | 0.0% |
| GBDT-SHAP (Actuators-Only) | 0.200 | 16.00 | 0.0615 | 86.4% | 43.4% | 0.0% | 0.0% |
| VAR-Granger (Lag-Only Linear) | 0.729 | 6.00 | 0.1067 | 86.4% | 89.9% | 0.0% | 33.3% |
| PC-Obs (Static Observational DAG) | 0.298 | 14.33 | 0.0752 | 86.4% | 66.4% | 0.0% | 33.3% |

### FinTech Kubernetes Payment Cluster (`Cloud Infrastructure & SRE`)

| Method | Structural F1 ↑ | SHD ↓ | ACE-MAE ↓ | Pre-Risk | Oracle Post-Risk ↓ | Stabilized ↑ | Backfire ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| CausalTwin (II-DYNOTEARS + MinDo) | 0.808 | 4.00 | 0.1312 | 81.1% | 21.9% | 66.7% | 0.0% |
| GBDT-SHAP (Associative ML) | 0.222 | 14.00 | 0.1565 | 81.1% | 81.2% | 0.0% | 0.0% |
| GBDT-SHAP (Actuators-Only) | 0.222 | 14.00 | 0.1565 | 81.1% | 21.5% | 33.3% | 0.0% |
| VAR-Granger (Lag-Only Linear) | 0.372 | 14.33 | 0.1546 | 81.1% | 40.8% | 33.3% | 0.0% |
| PC-Obs (Static Observational DAG) | 0.328 | 11.67 | 0.1573 | 81.1% | 82.1% | 0.0% | 33.3% |

### 100MWh Grid Battery Storage (BESS) (`Clean Energy & Smart Grid`)

| Method | Structural F1 ↑ | SHD ↓ | ACE-MAE ↓ | Pre-Risk | Oracle Post-Risk ↓ | Stabilized ↑ | Backfire ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| CausalTwin (II-DYNOTEARS + MinDo) | 0.881 | 3.00 | 0.0270 | 69.8% | 13.6% | 100.0% | 0.0% |
| GBDT-SHAP (Associative ML) | 0.210 | 15.00 | 0.1124 | 69.8% | 70.2% | 0.0% | 0.0% |
| GBDT-SHAP (Actuators-Only) | 0.210 | 15.00 | 0.1124 | 69.8% | 36.4% | 0.0% | 0.0% |
| VAR-Granger (Lag-Only Linear) | 0.596 | 9.33 | 0.1444 | 69.8% | 48.9% | 33.3% | 33.3% |
| PC-Obs (Static Observational DAG) | 0.435 | 12.67 | 0.1095 | 69.8% | 11.9% | 100.0% | 0.0% |

### 5-Axis Aerospace Titanium CNC Cell (`Precision Industrial Robotics`)

| Method | Structural F1 ↑ | SHD ↓ | ACE-MAE ↓ | Pre-Risk | Oracle Post-Risk ↓ | Stabilized ↑ | Backfire ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| CausalTwin (II-DYNOTEARS + MinDo) | 0.987 | 0.33 | 0.0033 | 97.6% | 7.7% | 100.0% | 0.0% |
| GBDT-SHAP (Associative ML) | 0.210 | 15.00 | 0.0075 | 97.6% | 97.6% | 0.0% | 0.0% |
| GBDT-SHAP (Actuators-Only) | 0.210 | 15.00 | 0.0075 | 97.6% | 89.1% | 0.0% | 0.0% |
| VAR-Granger (Lag-Only Linear) | 0.560 | 14.33 | 0.0826 | 97.6% | 37.5% | 66.7% | 0.0% |
| PC-Obs (Static Observational DAG) | 0.436 | 11.67 | 0.0135 | 97.6% | 40.3% | 66.7% | 0.0% |
