import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import random
import os

# ---------------------------
# Configuration
# ---------------------------
GRID_SIZE = 10
CELL_SIZE = 60
DEPOT_LOCATION = (0, 0)
FUEL_CONSUMPTION_PER_UNIT = 0.5
ROUTINE_COLLECTION_HOUR = 11

# Model 4 Config
RISK_THRESHOLD_CRITICAL = 80.0 # Orange/Red
EDGE_TIME_MINUTES = 30

# Bin definitions
bins = [
    {"Bin_ID": 0, "X": 1, "Y": 1, "Area": "Residential"},
    {"Bin_ID": 1, "X": 2, "Y": 3, "Area": "Residential"},
    {"Bin_ID": 2, "X": 4, "Y": 2, "Area": "Residential"},
    {"Bin_ID": 3, "X": 5, "Y": 4, "Area": "Residential"},
    {"Bin_ID": 4, "X": 7, "Y": 1, "Area": "Industrial"},
    {"Bin_ID": 5, "X": 8, "Y": 2, "Area": "Industrial"},
    {"Bin_ID": 6, "X": 9, "Y": 3, "Area": "Industrial"},
    {"Bin_ID": 7, "X": 8, "Y": 4, "Area": "Industrial"},
    {"Bin_ID": 8, "X": 4, "Y": 5, "Area": "Market"},
    {"Bin_ID": 9, "X": 5, "Y": 6, "Area": "Market"},
    {"Bin_ID": 10, "X": 6, "Y": 5, "Area": "Market"},
    {"Bin_ID": 11, "X": 1, "Y": 6, "Area": "Garden"},
    {"Bin_ID": 12, "X": 2, "Y": 7, "Area": "Garden"},
    {"Bin_ID": 13, "X": 7, "Y": 8, "Area": "Random"},
    {"Bin_ID": 14, "X": 9, "Y": 9, "Area": "Random"},
]

# ---------------------------
# Helper Functions
# ---------------------------

def calculate_distance(p1, p2):
    """Manhattan distance for grid-based city."""
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

def solve_tsp_nearest_neighbor(points, start_point):
    """
    Solves TSP using Nearest Neighbor heuristic.
    Returns: (path, total_distance)
    """
    if not points:
        return [start_point, start_point], 0.0

    unvisited = points.copy()
    current = start_point
    path = [start_point]
    total_dist = 0.0

    while unvisited:
        nearest = None
        min_dist = float('inf')
        for p in unvisited:
            dist = calculate_distance(current, p)
            if dist < min_dist:
                min_dist = dist
                nearest = p
        current = nearest
        path.append(current)
        total_dist += min_dist
        unvisited.remove(current)

    dist_home = calculate_distance(current, start_point)
    path.append(start_point)
    total_dist += dist_home

    return path, total_dist

# ---------------------------
# Data Loading
# ---------------------------
print("📂 Loading data...")

# Load Actual Data
actual_dfs = []
for w in [6, 7]:
    fname = f"garbage_sim_week_{w}.csv"
    if os.path.exists(fname):
        actual_dfs.append(pd.read_csv(fname))
    else:
        print(f"⚠️ Warning: {fname} not found.")

if not actual_dfs:
    raise FileNotFoundError("No actual data found for weeks 6-7.")

df_actual = pd.concat(actual_dfs, ignore_index=True)
df_actual['global_hour'] = df_actual['global_hour'].astype(int)

# Load Predictions
pred_fname = "test_predictions_weeks_6_7.csv"
if not os.path.exists(pred_fname):
    raise FileNotFoundError(f"{pred_fname} not found.")
df_pred = pd.read_csv(pred_fname)

# Pre-process fill rates
bin_fill_rates = {}
for bin_id in range(15):
    bin_data = df_actual[df_actual['bin_id'] == bin_id].sort_values('global_hour')
    rates = dict(zip(bin_data['global_hour'], bin_data['fill_rate']))
    bin_fill_rates[bin_id] = rates

# Pre-process predictions
predictions = {}
for _, row in df_pred.iterrows():
    bid = int(row['bin_id'])
    gh = int(row['global_hour'])
    if bid not in predictions:
        predictions[bid] = {}
    
    preds = {}
    for h in range(1, 7):
        col = f'predicted_h{h}'
        if col in row:
            preds[h] = row[col]
    predictions[bid][gh] = preds

def get_24h_max_prediction(bin_id, current_hour, current_fill):
    """
    Chains predictions to estimate max fill in next 24h.
    """
    max_fill = current_fill
    check_hours = [0, 6, 12, 18]
    
    for offset in check_hours:
        check_time = current_hour + offset
        preds = predictions.get(bin_id, {}).get(check_time, {})
        if preds:
            local_max = max(preds.values())
            if local_max > max_fill:
                max_fill = local_max
            
    return max_fill

# ---------------------------
# Simulation Engine
# ---------------------------
print("\n🚀 Starting Simulation: Routine vs Model 4 (Smart Daily Batch)...")

min_hour = df_actual['global_hour'].min()
max_hour = df_actual['global_hour'].max()

# --- ROUTINE SIMULATION ---
print("  -> Running Routine Simulation...")
state_routine = {b['Bin_ID']: 0.0 for b in bins}
res_routine = {
    "total_distance": 0.0,
    "total_fuel": 0.0,
    "overflow_count": 0,
    "trips": 0,
    "waste_collected": 0.0,
    "operation_hours": 0.0
}

for current_hour in range(min_hour, max_hour + 1):
    for b in bins:
        bid = b['Bin_ID']
        rate = bin_fill_rates[bid].get(current_hour, 0.0)
        state_routine[bid] += rate
        if state_routine[bid] > 100.0:
            state_routine[bid] = 100.0
            res_routine["overflow_count"] += 1

    if current_hour % 24 == ROUTINE_COLLECTION_HOUR:
        points = [(b['X'], b['Y']) for b in bins]
        _, dist = solve_tsp_nearest_neighbor(points, DEPOT_LOCATION)
        
        res_routine["total_distance"] += dist
        res_routine["total_fuel"] += dist * FUEL_CONSUMPTION_PER_UNIT
        res_routine["trips"] += 1
        res_routine["operation_hours"] += (len(bins) + 1) * EDGE_TIME_MINUTES / 60.0
        
        collected = sum(state_routine.values())
        res_routine["waste_collected"] += collected
        for bid in state_routine:
            state_routine[bid] = 0.0

# --- MODEL 4 SIMULATION (Smart Daily Batch) ---
print("  -> Running Model 4 Simulation...")
state_m4 = {b['Bin_ID']: 0.0 for b in bins}
res_m4 = {
    "total_distance": 0.0,
    "total_fuel": 0.0,
    "overflow_count": 0,
    "trips": 0,
    "waste_collected": 0.0,
    "operation_hours": 0.0,
    "trip_log": []
}

for current_hour in range(min_hour, max_hour + 1):
    # Add waste
    for b in bins:
        bid = b['Bin_ID']
        rate = bin_fill_rates[bid].get(current_hour, 0.0)
        state_m4[bid] += rate
        if state_m4[bid] > 100.0:
            state_m4[bid] = 100.0
            res_m4["overflow_count"] += 1

    # Collection at 11 AM
    if current_hour % 24 == ROUTINE_COLLECTION_HOUR:
        selected_bins = []
        
        for b in bins:
            bid = b['Bin_ID']
            current_fill = state_m4[bid]
            
            # Get 24h max prediction
            max_pred_24h = get_24h_max_prediction(bid, current_hour, current_fill)
            
            # Selection Logic
            if max_pred_24h >= RISK_THRESHOLD_CRITICAL:
                selected_bins.append(b)
        
        if selected_bins:
            points = [(b['X'], b['Y']) for b in selected_bins]
            _, dist = solve_tsp_nearest_neighbor(points, DEPOT_LOCATION)
            
            res_m4["total_distance"] += dist
            res_m4["total_fuel"] += dist * FUEL_CONSUMPTION_PER_UNIT
            res_m4["trips"] += 1
            
            trip_time_hours = (len(selected_bins) + 1) * EDGE_TIME_MINUTES / 60.0
            res_m4["operation_hours"] += trip_time_hours
            
            collected = sum(state_m4[b['Bin_ID']] for b in selected_bins)
            res_m4["waste_collected"] += collected
            
            res_m4["trip_log"].append({
                "hour": current_hour,
                "bins": [b['Bin_ID'] for b in selected_bins],
                "count": len(selected_bins)
            })
            
            for b in selected_bins:
                state_m4[b['Bin_ID']] = 0.0

# ---------------------------
# Results & Visualization
# ---------------------------
print("\n" + "="*80)
print("📊 FINAL COMPARISON: Routine vs Model 4 (Smart Batch)")
print("="*80)

print(f"{'Metric':<20} | {'Routine':<12} | {'Model 4':<12} | {'Change':<10}")
print("-" * 80)

metrics = [
    ("Total Trips", res_routine["trips"], res_m4["trips"]),
    ("Overflow Hours", res_routine["overflow_count"], res_m4["overflow_count"]),
    ("Operation Hours", res_routine["operation_hours"], res_m4["operation_hours"]),
    ("Total Distance", res_routine["total_distance"], res_m4["total_distance"]),
    ("Total Fuel", res_routine["total_fuel"], res_m4["total_fuel"]),
    ("Waste Collected", res_routine["waste_collected"], res_m4["waste_collected"])
]

for name, r, m4 in metrics:
    diff = m4 - r
    pct = (diff / r * 100) if r != 0 else 0
    print(f"{name:<20} | {r:12.2f} | {m4:12.2f} | {pct:+.2f}%")

# --- Save Results to File ---
with open("simulation_results.txt", "w", encoding="utf-8") as f:
    f.write("SIMULATION RESULTS SUMMARY\n")
    f.write("==========================\n\n")
    f.write(f"{'Metric':<20} | {'Routine':<12} | {'Model 4':<12} | {'Change':<10}\n")
    f.write("-" * 80 + "\n")
    for name, r, m4 in metrics:
        diff = m4 - r
        pct = (diff / r * 100) if r != 0 else 0
        f.write(f"{name:<20} | {r:12.2f} | {m4:12.2f} | {pct:+.2f}%\n")
    
    f.write("\nModel 4 Trip Log:\n")
    for trip in res_m4["trip_log"]:
        f.write(f"  Hour {trip['hour']}: Collected {trip['count']} bins.\n")

print("\n✅ Results saved to simulation_results.txt")

# --- Plotting ---
fig, ax = plt.subplots(figsize=(10, 6))
labels = ['Op Hours', 'Distance', 'Fuel']
x = np.arange(len(labels))
width = 0.35

# Normalize distance/fuel for visualization (divide by 10)
vals_r = [res_routine["operation_hours"], res_routine["total_distance"]/10, res_routine["total_fuel"]/5]
vals_m4 = [res_m4["operation_hours"], res_m4["total_distance"]/10, res_m4["total_fuel"]/5]

rects1 = ax.bar(x - width/2, vals_r, width, label='Routine', color='#1f77b4')
rects2 = ax.bar(x + width/2, vals_m4, width, label='Model 4 (Smart Batch)', color='#2ca02c')

ax.set_ylabel('Value (Scaled)')
ax.set_title('Efficiency: Routine vs Smart Batching', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.legend()

def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.0f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)

plt.tight_layout()
plt.savefig('final_comparison.png', dpi=300)
print("✅ Saved chart: final_comparison.png")
