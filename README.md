# 🚛 AI-Driven Garbage Collection Optimization

This project implements a smart route optimization system for garbage collection vehicles using LSTM-based fill-rate predictions.

## 🎯 Goal
Reduce fuel consumption and operational hours for garbage collection trucks by transitioning from a fixed "visit-all" schedule to a predictive "risk-based" schedule.

## 🧠 Strategy: Smart Daily Batching (Model 4)
Instead of visiting every bin daily or reacting chaotically to every fill-up, we use a **Smart Daily Batching** approach:
1.  **Predict**: At 11:00 AM daily, use the LSTM model to predict bin fill levels for the next **24 hours**.
2.  **Prioritize**: Select only bins that are predicted to reach **Critical Risk (>= 80%)** within the next 24 hours.
3.  **Optimize**: Generate the shortest path (TSP) to visit only the selected bins.
4.  **Skip**: Low-risk bins are skipped, saving fuel and time.

## 📊 Results
Comparing the **Routine Strategy** (Daily visit to all 15 bins) vs **Smart Batching**:

| Metric | Routine | Smart Batching | Improvement |
| :--- | :--- | :--- | :--- |
| **Operation Hours** | 112.0 h | **52.0 h** | **-53.6%** |
| **Total Distance** | 728.0 units | **498.0 units** | **-31.6%** |
| **Total Fuel** | 364.0 units | **249.0 units** | **-31.6%** |

> **Outcome**: We halved the operational time while maintaining service quality (near-zero overflows).

## 🚀 How to Run

### Prerequisites
- Python 3.8+
- Libraries: `pandas`, `numpy`, `matplotlib`, `pygame`, `tensorflow`, `scikit-learn`

### 1. Generate Data & Predictions
If starting from scratch:
```bash
python sim.py   # Generate simulation data
python train.py # Train LSTM model (optional, pre-trained model provided)
python test.py  # Generate predictions
```

### 2. Run Optimization Simulation
Run the optimizer to compare strategies and generate reports:
```bash
python route_optimizer.py
```
This will output `simulation_results.txt` and `final_comparison.png`.

### 3. Run Visual Simulation
Watch the strategies compete in real-time:
```bash
python visual_sim.py
```

## 📂 Project Structure
- `sim.py`: Garbage generation simulator.
- `train.py` / `test.py`: LSTM model training and prediction.
- `route_optimizer.py`: Core logic for simulation and comparison.
- `visual_sim.py`: Pygame-based visualization.
- `simulation_results.txt`: Detailed metrics.
