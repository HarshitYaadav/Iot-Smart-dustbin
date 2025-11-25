import pygame
import pandas as pd
import numpy as np
import math
import os

# ---------------------------
# Configuration
# ---------------------------
GRID_SIZE = 10
CELL_SIZE = 50
MARGIN = 20
INFO_PANEL_HEIGHT = 150
WIDTH = (GRID_SIZE * CELL_SIZE * 2) + (MARGIN * 3)
HEIGHT = (GRID_SIZE * CELL_SIZE) + INFO_PANEL_HEIGHT + (MARGIN * 2)
FPS = 30
SIM_SPEED = 1  # Hours per frame (approx)

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
GREEN = (0, 200, 0)
YELLOW = (255, 220, 0)
RED = (255, 0, 0)
BLUE = (0, 100, 255)
DARK_BLUE = (0, 0, 150)

# Bin definitions (Same as optimizer)
bins = [
    {"Bin_ID": 0, "X": 1, "Y": 1}, {"Bin_ID": 1, "X": 2, "Y": 3},
    {"Bin_ID": 2, "X": 4, "Y": 2}, {"Bin_ID": 3, "X": 5, "Y": 4},
    {"Bin_ID": 4, "X": 7, "Y": 1}, {"Bin_ID": 5, "X": 8, "Y": 2},
    {"Bin_ID": 6, "X": 9, "Y": 3}, {"Bin_ID": 7, "X": 8, "Y": 4},
    {"Bin_ID": 8, "X": 4, "Y": 5}, {"Bin_ID": 9, "X": 5, "Y": 6},
    {"Bin_ID": 10, "X": 6, "Y": 5}, {"Bin_ID": 11, "X": 1, "Y": 6},
    {"Bin_ID": 12, "X": 2, "Y": 7}, {"Bin_ID": 13, "X": 7, "Y": 8},
    {"Bin_ID": 14, "X": 9, "Y": 9},
]
DEPOT = (0, 0)

# ---------------------------
# Data Loading
# ---------------------------
print("📂 Loading data for visualization...")
actual_dfs = []
for w in [6, 7]:
    fname = f"garbage_sim_week_{w}.csv"
    if os.path.exists(fname):
        actual_dfs.append(pd.read_csv(fname))
df_actual = pd.concat(actual_dfs, ignore_index=True)
df_actual['global_hour'] = df_actual['global_hour'].astype(int)

# Load Predictions
df_pred = pd.read_csv("test_predictions_weeks_6_7.csv")

# Pre-process
bin_fill_rates = {}
for bin_id in range(15):
    bin_data = df_actual[df_actual['bin_id'] == bin_id].sort_values('global_hour')
    rates = dict(zip(bin_data['global_hour'], bin_data['fill_rate']))
    bin_fill_rates[bin_id] = rates

predictions = {}
for _, row in df_pred.iterrows():
    bid = int(row['bin_id'])
    gh = int(row['global_hour'])
    if bid not in predictions: predictions[bid] = {}
    preds = {}
    for h in range(1, 7):
        col = f'predicted_h{h}'
        if col in row: preds[h] = row[col]
    predictions[bid][gh] = preds

def get_24h_max_prediction(bin_id, current_hour, current_fill):
    max_fill = current_fill
    for offset in [0, 6, 12, 18]:
        check_time = current_hour + offset
        preds = predictions.get(bin_id, {}).get(check_time, {})
        if preds:
            local_max = max(preds.values())
            if local_max > max_fill: max_fill = local_max
    return max_fill

def calculate_distance(p1, p2):
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

def solve_tsp(points, start):
    if not points: return [], 0
    unvisited = points.copy()
    curr = start
    path = [start]
    dist = 0
    while unvisited:
        nearest = min(unvisited, key=lambda p: calculate_distance(curr, p))
        dist += calculate_distance(curr, nearest)
        path.append(nearest)
        curr = nearest
        unvisited.remove(nearest)
    dist += calculate_distance(curr, start)
    path.append(start)
    return path, dist

# ---------------------------
# Pygame Simulation
# ---------------------------
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Routine vs Smart Batching Simulation")
font = pygame.font.SysFont("Arial", 16)
title_font = pygame.font.SysFont("Arial", 24, bold=True)

# State
min_hour = df_actual['global_hour'].min()
max_hour = df_actual['global_hour'].max()
current_hour = min_hour

# Sim States
state_r = {b['Bin_ID']: 0.0 for b in bins}
state_s = {b['Bin_ID']: 0.0 for b in bins}

metrics_r = {"dist": 0, "fuel": 0, "hours": 0, "overflow": 0}
metrics_s = {"dist": 0, "fuel": 0, "hours": 0, "overflow": 0}

truck_r = {"active": False, "path": [], "target_idx": 0, "progress": 0}
truck_s = {"active": False, "path": [], "target_idx": 0, "progress": 0}

clock = pygame.time.Clock()
running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    screen.fill(WHITE)

    # --- Logic ---
    # 1. Add Waste
    for b in bins:
        bid = b['Bin_ID']
        rate = bin_fill_rates[bid].get(current_hour, 0.0)
        
        # Routine
        state_r[bid] += rate
        if state_r[bid] > 100: 
            state_r[bid] = 100
            metrics_r["overflow"] += 1
            
        # Smart
        state_s[bid] += rate
        if state_s[bid] > 100: 
            state_s[bid] = 100
            metrics_s["overflow"] += 1

    # 2. Check Collection (11 AM)
    if current_hour % 24 == 11:
        # Routine: All bins
        points = [(b['X'], b['Y']) for b in bins]
        path, dist = solve_tsp(points, DEPOT)
        metrics_r["dist"] += dist
        metrics_r["fuel"] += dist * 0.5
        metrics_r["hours"] += (len(bins) + 1) * 0.5
        truck_r["active"] = True
        truck_r["path"] = path
        truck_r["target_idx"] = 1
        truck_r["progress"] = 0
        # Instant empty for sim simplicity (visuals will catch up)
        for bid in state_r: state_r[bid] = 0

        # Smart: High risk only
        selected = []
        for b in bins:
            bid = b['Bin_ID']
            if get_24h_max_prediction(bid, current_hour, state_s[bid]) >= 80:
                selected.append(b)
        
        if selected:
            points_s = [(b['X'], b['Y']) for b in selected]
            path_s, dist_s = solve_tsp(points_s, DEPOT)
            metrics_s["dist"] += dist_s
            metrics_s["fuel"] += dist_s * 0.5
            metrics_s["hours"] += (len(selected) + 1) * 0.5
            truck_s["active"] = True
            truck_s["path"] = path_s
            truck_s["target_idx"] = 1
            truck_s["progress"] = 0
            for b in selected: state_s[b['Bin_ID']] = 0

    # --- Drawing ---
    
    # Draw Maps
    for i, (title, offset_x) in enumerate([("Routine: Visit All (11 AM)", MARGIN), ("Smart: AI Predicted (11 AM)", MARGIN*2 + GRID_SIZE*CELL_SIZE)]):
        # Title
        screen.blit(title_font.render(title, True, BLACK), (offset_x, 10))
        
        # Grid
        start_y = 50
        for x in range(GRID_SIZE + 1):
            pygame.draw.line(screen, GRAY, (offset_x + x*CELL_SIZE, start_y), (offset_x + x*CELL_SIZE, start_y + GRID_SIZE*CELL_SIZE))
        for y in range(GRID_SIZE + 1):
            pygame.draw.line(screen, GRAY, (offset_x, start_y + y*CELL_SIZE), (offset_x + GRID_SIZE*CELL_SIZE, start_y + y*CELL_SIZE))
            
        # Depot
        pygame.draw.rect(screen, BLACK, (offset_x + DEPOT[0]*CELL_SIZE + 10, start_y + DEPOT[1]*CELL_SIZE + 10, 30, 30))
        
        # Bins
        current_state = state_r if i == 0 else state_s
        for b in bins:
            bid = b['Bin_ID']
            fill = current_state[b['Bin_ID']]
            
            # Color based on current fill
            color = GREEN if fill < 50 else YELLOW if fill < 80 else RED
            
            # For Smart Model, if predicted to overflow in 24h, show a special indicator (e.g., thick border or different shade)
            is_predicted_risk = False
            if i == 1:
                pred_max = get_24h_max_prediction(bid, current_hour, fill)
                if pred_max >= 80:
                    is_predicted_risk = True
            
            rect = (offset_x + b['X']*CELL_SIZE + 5, start_y + b['Y']*CELL_SIZE + 5, 40, 40)
            pygame.draw.rect(screen, color, rect)
            
            # Border: Thick Red if predicted risk (Smart Only), else normal
            border_color = BLACK
            border_width = 2
            if i == 1 and is_predicted_risk:
                border_color = (255, 0, 255) # Magenta for "AI Selected"
                border_width = 5
                
            pygame.draw.rect(screen, border_color, rect, border_width)
            
            # Fill text
            text = font.render(f"{int(fill)}%", True, BLACK)
            screen.blit(text, (rect[0]+5, rect[1]+10))
            
            # Show prediction small text for Smart
            if i == 1:
                pred_val = get_24h_max_prediction(bid, current_hour, fill)
                pred_text = font.render(f"P:{int(pred_val)}", True, (0,0,0))
                # Scale down font for prediction
                small_font = pygame.font.SysFont("Arial", 12)
                pred_surf = small_font.render(f"Pred:{int(pred_val)}", True, DARK_BLUE)
                screen.blit(pred_surf, (rect[0], rect[1]-12))

        # Truck Animation
        truck = truck_r if i == 0 else truck_s
        if truck["active"]:
            p1 = truck["path"][truck["target_idx"]-1]
            p2 = truck["path"][truck["target_idx"]]
            
            # Interpolate
            tx = p1[0] + (p2[0] - p1[0]) * truck["progress"]
            ty = p1[1] + (p2[1] - p1[1]) * truck["progress"]
            
            pygame.draw.circle(screen, BLUE, (int(offset_x + tx*CELL_SIZE + 25), int(start_y + ty*CELL_SIZE + 25)), 15)
            
            truck["progress"] += 0.1 # Speed
            if truck["progress"] >= 1:
                truck["progress"] = 0
                truck["target_idx"] += 1
                if truck["target_idx"] >= len(truck["path"]):
                    truck["active"] = False

    # Info Panel
    panel_y = HEIGHT - INFO_PANEL_HEIGHT - MARGIN
    pygame.draw.rect(screen, GRAY, (0, panel_y, WIDTH, INFO_PANEL_HEIGHT))
    
    info_str = f"Hour: {current_hour} | Day: {current_hour//24 + 1} | Time: {current_hour%24}:00"
    screen.blit(title_font.render(info_str, True, BLACK), (20, panel_y + 10))
    
    # Legend
    legend_x = WIDTH - 300
    pygame.draw.rect(screen, (255, 0, 255), (legend_x, panel_y + 10, 20, 20), 5)
    screen.blit(font.render("Magenta Border: AI Predicted Risk", True, BLACK), (legend_x + 30, panel_y + 10))
    
    # Metrics Display
    m_y = panel_y + 50
    
    # Routine Metrics
    screen.blit(font.render(f"Distance: {metrics_r['dist']}", True, BLACK), (MARGIN, m_y))
    screen.blit(font.render(f"Op Hours: {metrics_r['hours']:.1f}", True, BLACK), (MARGIN, m_y + 25))
    screen.blit(font.render(f"Overflows: {metrics_r['overflow']}", True, RED), (MARGIN, m_y + 50))
    
    # Smart Metrics
    off_x = MARGIN*2 + GRID_SIZE*CELL_SIZE
    screen.blit(font.render(f"Distance: {metrics_s['dist']}", True, BLACK), (off_x, m_y))
    screen.blit(font.render(f"Op Hours: {metrics_s['hours']:.1f}", True, BLACK), (off_x, m_y + 25))
    screen.blit(font.render(f"Overflows: {metrics_s['overflow']}", True, RED), (off_x, m_y + 50))
    
    # Comparison
    if metrics_r['hours'] > 0:
        savings = (1 - metrics_s['hours'] / metrics_r['hours']) * 100
        screen.blit(title_font.render(f"Time Savings: {savings:.1f}%", True, GREEN), (WIDTH//2 - 100, m_y + 25))

    pygame.display.flip()
    current_hour += 1
    if current_hour > max_hour:
        current_hour = min_hour # Loop
        # Reset metrics for loop
        metrics_r = {"dist": 0, "fuel": 0, "hours": 0, "overflow": 0}
        metrics_s = {"dist": 0, "fuel": 0, "hours": 0, "overflow": 0}
        state_r = {b['Bin_ID']: 0.0 for b in bins}
        state_s = {b['Bin_ID']: 0.0 for b in bins}
        
    clock.tick(FPS)

pygame.quit()
