import pygame
import pandas as pd
import numpy as np
import math
import os

# ---------------------------
# Configuration
# ---------------------------
GRID_SIZE = 10
CELL_SIZE = 60
MARGIN = 20
INFO_PANEL_HEIGHT = 200 # Taller for more info
WIDTH = (GRID_SIZE * CELL_SIZE) + (MARGIN * 2) + 300 # Wider for side panel
HEIGHT = (GRID_SIZE * CELL_SIZE) + INFO_PANEL_HEIGHT + (MARGIN * 2)
FPS = 30
SIM_SPEED = 1

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
GREEN = (0, 200, 0)
YELLOW = (255, 220, 0)
RED = (255, 0, 0)
BLUE = (0, 100, 255)
MAGENTA = (255, 0, 255)
CYAN = (0, 255, 255)

# Bin definitions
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
print("📂 Loading data for Smart Simulation...")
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
pygame.display.set_caption("Model 4: Smart Daily Batching Simulation")
font = pygame.font.SysFont("Arial", 16)
small_font = pygame.font.SysFont("Arial", 12)
title_font = pygame.font.SysFont("Arial", 24, bold=True)

# State
min_hour = df_actual['global_hour'].min()
max_hour = df_actual['global_hour'].max()
current_hour = min_hour
state = {b['Bin_ID']: 0.0 for b in bins}
metrics = {"dist": 0, "fuel": 0, "hours": 0, "overflow": 0}
truck = {"active": False, "path": [], "target_idx": 0, "progress": 0}
last_collection_log = "No collection yet."

clock = pygame.time.Clock()
running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    screen.fill(WHITE)

    # --- Logic ---
    for b in bins:
        bid = b['Bin_ID']
        rate = bin_fill_rates[bid].get(current_hour, 0.0)
        state[bid] += rate
        if state[bid] > 100: 
            state[bid] = 100
            metrics["overflow"] += 1

    # Check Collection (11 AM)
    if current_hour % 24 == 11 and not truck["active"]:
        selected = []
        log_reasons = []
        for b in bins:
            bid = b['Bin_ID']
            pred_max = get_24h_max_prediction(bid, current_hour, state[bid])
            if pred_max >= 80:
                selected.append(b)
                log_reasons.append(f"#{bid}({int(pred_max)}%)")
        
        if selected:
            points = [(b['X'], b['Y']) for b in selected]
            path, dist = solve_tsp(points, DEPOT)
            
            metrics["dist"] += dist
            metrics["fuel"] += dist * 0.5
            # metrics["hours"] += (len(selected) + 1) * 0.5 # Calculated dynamically
            
            truck["active"] = True
            truck["path"] = path
            truck["target_idx"] = 1
            truck["progress"] = 0
            truck["current_op_time"] = 0.0
            
            last_collection_log = f"Collected {len(selected)} bins: {', '.join(map(str, [b['Bin_ID'] for b in selected]))}"
            
            # for b in selected: state[b['Bin_ID']] = 0 # Reset when visited
        else:
            last_collection_log = "Skipped collection (No high-risk bins)."

    # --- Drawing ---
    offset_x = MARGIN
    start_y = 50
    
    # Title
    screen.blit(title_font.render("Smart Batching: AI Optimized Route", True, BLACK), (offset_x, 10))
    
    # Grid
    for x in range(GRID_SIZE + 1):
        pygame.draw.line(screen, GRAY, (offset_x + x*CELL_SIZE, start_y), (offset_x + x*CELL_SIZE, start_y + GRID_SIZE*CELL_SIZE))
    for y in range(GRID_SIZE + 1):
        pygame.draw.line(screen, GRAY, (offset_x, start_y + y*CELL_SIZE), (offset_x + GRID_SIZE*CELL_SIZE, start_y + y*CELL_SIZE))
        
    # Depot
    pygame.draw.rect(screen, BLACK, (offset_x + DEPOT[0]*CELL_SIZE + 15, start_y + DEPOT[1]*CELL_SIZE + 15, 30, 30))
    screen.blit(font.render("Depot", True, BLACK), (offset_x + DEPOT[0]*CELL_SIZE, start_y + DEPOT[1]*CELL_SIZE - 15))

    # Bins
    for b in bins:
        bid = b['Bin_ID']
        fill = state[bid]
        pred_max = get_24h_max_prediction(bid, current_hour, fill)
        
        color = GREEN if fill < 50 else YELLOW if fill < 80 else RED
        
        # Highlight high risk
        is_risk = pred_max >= 80
        
        rect = (offset_x + b['X']*CELL_SIZE + 5, start_y + b['Y']*CELL_SIZE + 5, 50, 50)
        pygame.draw.rect(screen, color, rect)
        
        if is_risk:
            pygame.draw.rect(screen, MAGENTA, rect, 4)
        else:
            pygame.draw.rect(screen, BLACK, rect, 2)
        
        # Fill text
        text = font.render(f"{int(fill)}%", True, BLACK)
        screen.blit(text, (rect[0]+10, rect[1]+15))
        
        # Pred text
        p_color = RED if is_risk else BLUE
        p_text = small_font.render(f"P:{int(pred_max)}%", True, p_color)
        screen.blit(p_text, (rect[0]+5, rect[1]-12))

    # Truck Animation
    if truck["active"]:
        p1 = truck["path"][truck["target_idx"]-1]
        p2 = truck["path"][truck["target_idx"]]
        
        start_px = (offset_x + p1[0]*CELL_SIZE + 30, start_y + p1[1]*CELL_SIZE + 30)
        end_px = (offset_x + p2[0]*CELL_SIZE + 30, start_y + p2[1]*CELL_SIZE + 30)
        mid_px = (end_px[0], start_px[1])
        
        # Draw current segment
        pygame.draw.line(screen, MAGENTA, start_px, mid_px, 3)
        pygame.draw.line(screen, MAGENTA, mid_px, end_px, 3)
        
        if truck["progress"] < 0.5:
            local_prog = truck["progress"] * 2
            curr_x = start_px[0] + (mid_px[0] - start_px[0]) * local_prog
            curr_y = start_px[1]
        else:
            local_prog = (truck["progress"] - 0.5) * 2
            curr_x = mid_px[0]
            curr_y = mid_px[1] + (end_px[1] - mid_px[1]) * local_prog
        
        pygame.draw.circle(screen, BLUE, (int(curr_x), int(curr_y)), 15)
        
        truck["progress"] += 0.05
        if truck["progress"] >= 1:
            truck["progress"] = 0
            truck["target_idx"] += 1
            truck["current_op_time"] += 0.5
            metrics["hours"] += 0.5
            
            # Empty bin
            finished_node = truck["path"][truck["target_idx"]-1]
            for b in bins:
                if b['X'] == finished_node[0] and b['Y'] == finished_node[1]:
                    state[b['Bin_ID']] = 0
            
            if truck["target_idx"] >= len(truck["path"]):
                truck["active"] = False

    # Info Panel
    panel_y = HEIGHT - INFO_PANEL_HEIGHT - MARGIN
    pygame.draw.rect(screen, GRAY, (0, panel_y, WIDTH, INFO_PANEL_HEIGHT))
    
    # Time
    time_str = f"{current_hour%24}:00"
    if truck["active"]:
        status_str = f"OPTIMIZING... (+{truck['current_op_time']:.1f} hrs)"
        color_status = MAGENTA
    else:
        status_str = "MONITORING"
        color_status = BLACK
        
    info_str = f"Day: {current_hour//24 + 1} | Time: {time_str} | Status: {status_str}"
    screen.blit(title_font.render(info_str, True, color_status), (20, panel_y + 10))
    
    # Metrics
    m_y = panel_y + 50
    screen.blit(font.render(f"Total Distance: {metrics['dist']}", True, BLACK), (20, m_y))
    screen.blit(font.render(f"Total Fuel: {metrics['fuel']:.1f}", True, BLACK), (20, m_y + 25))
    screen.blit(font.render(f"Operation Hours: {metrics['hours']:.1f}", True, BLACK), (20, m_y + 50))
    screen.blit(font.render(f"Overflows: {metrics['overflow']}", True, RED), (20, m_y + 75))
    
    # Log
    screen.blit(font.render("Last Action:", True, BLACK), (300, m_y))
    
    # Wrap text for log
    words = last_collection_log.split(' ')
    lines = []
    curr_line = ""
    for w in words:
        if len(curr_line) + len(w) > 40:
            lines.append(curr_line)
            curr_line = w + " "
        else:
            curr_line += w + " "
    lines.append(curr_line)
    
    for i, line in enumerate(lines):
        screen.blit(small_font.render(line, True, BLACK), (300, m_y + 20 + i*15))

    # Legend (Side Panel)
    side_x = (GRID_SIZE * CELL_SIZE) + (MARGIN * 2)
    pygame.draw.line(screen, BLACK, (side_x, 0), (side_x, HEIGHT), 2)
    
    l_y = 50
    screen.blit(title_font.render("Legend", True, BLACK), (side_x + 20, 20))
    
    # Items
    items = [
        (GREEN, "Low Fill (<50%)"),
        (YELLOW, "Med Fill (50-80%)"),
        (RED, "High Fill (>80%)"),
        (MAGENTA, "Predicted Risk", True), # True for border
        (BLUE, "Truck / Path")
    ]
    
    for color, label, *args in items:
        is_border = args[0] if args else False
        r = (side_x + 20, l_y, 30, 30)
        if is_border:
            pygame.draw.rect(screen, WHITE, r)
            pygame.draw.rect(screen, color, r, 4)
        else:
            pygame.draw.rect(screen, color, r)
            pygame.draw.rect(screen, BLACK, r, 1)
        screen.blit(font.render(label, True, BLACK), (side_x + 60, l_y + 5))
        l_y += 50

    pygame.display.flip()
    
    if not truck["active"]:
        current_hour += 1
        if current_hour > max_hour:
            current_hour = min_hour
            metrics = {"dist": 0, "fuel": 0, "hours": 0, "overflow": 0}
            state = {b['Bin_ID']: 0.0 for b in bins}
        clock.tick(FPS)
    else:
        clock.tick(60)

pygame.quit()
