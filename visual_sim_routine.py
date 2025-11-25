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
INFO_PANEL_HEIGHT = 150
WIDTH = (GRID_SIZE * CELL_SIZE) + (MARGIN * 2)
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
print("📂 Loading data for Routine Simulation...")
actual_dfs = []
for w in [6, 7]:
    fname = f"garbage_sim_week_{w}.csv"
    if os.path.exists(fname):
        actual_dfs.append(pd.read_csv(fname))
    else:
        print(f"Warning: {fname} not found. Simulating with random data if needed.")

if actual_dfs:
    df_actual = pd.concat(actual_dfs, ignore_index=True)
    df_actual['global_hour'] = df_actual['global_hour'].astype(int)
    min_hour = df_actual['global_hour'].min()
    max_hour = df_actual['global_hour'].max()
    
    # Pre-process
    bin_fill_rates = {}
    for bin_id in range(15):
        bin_data = df_actual[df_actual['bin_id'] == bin_id].sort_values('global_hour')
        rates = dict(zip(bin_data['global_hour'], bin_data['fill_rate']))
        bin_fill_rates[bin_id] = rates
else:
    # Fallback if no CSV
    min_hour = 0
    max_hour = 1000
    bin_fill_rates = {i: {} for i in range(15)}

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
pygame.display.set_caption("Routine Strategy Simulation (Daily 11 AM)")
font = pygame.font.SysFont("Arial", 16)
title_font = pygame.font.SysFont("Arial", 24, bold=True)

# State
current_hour = min_hour
state = {b['Bin_ID']: 0.0 for b in bins}
metrics = {"dist": 0, "fuel": 0, "hours": 0, "overflow": 0}
truck = {"active": False, "path": [], "target_idx": 0, "progress": 0}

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
        rate = bin_fill_rates[bid].get(current_hour, 0.0) if bin_fill_rates else 2.0 # Fallback rate
        
        state[bid] += rate
        if state[bid] > 100: 
            state[bid] = 100
            metrics["overflow"] += 1

    # 2. Check Collection (11 AM)
    if current_hour % 24 == 11 and not truck["active"]:
        # Routine: Visit ALL bins
        points = [(b['X'], b['Y']) for b in bins]
        path, dist = solve_tsp(points, DEPOT)
        
        metrics["dist"] += dist
        metrics["fuel"] += dist * 0.5
        # We will calculate hours dynamically as we move
        # metrics["hours"] += (len(bins) + 1) * 0.5 
        
        truck["active"] = True
        truck["path"] = path
        truck["target_idx"] = 1
        truck["progress"] = 0
        truck["current_op_time"] = 0.0 # Track operation time for this trip

    # --- Drawing ---
    offset_x = MARGIN
    start_y = 50
    
    # Title
    screen.blit(title_font.render("Routine Strategy: Visit All Bins", True, BLACK), (offset_x, 10))
    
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
        fill = state[b['Bin_ID']]
        color = GREEN if fill < 50 else YELLOW if fill < 80 else RED
        rect = (offset_x + b['X']*CELL_SIZE + 5, start_y + b['Y']*CELL_SIZE + 5, 50, 50)
        pygame.draw.rect(screen, color, rect)
        pygame.draw.rect(screen, BLACK, rect, 2)
        
        # Fill text
        text = font.render(f"{int(fill)}%", True, BLACK)
        screen.blit(text, (rect[0]+10, rect[1]+15))
        
        # ID
        id_text = font.render(f"#{b['Bin_ID']}", True, (50,50,50))
        screen.blit(id_text, (rect[0]+30, rect[1]+35))

    # Truck Animation
    if truck["active"]:
        p1 = truck["path"][truck["target_idx"]-1]
        p2 = truck["path"][truck["target_idx"]]
        
        # Manhattan Path Logic (L-Shape: Move X then Y)
        # We split progress: 0.0-0.5 for X movement, 0.5-1.0 for Y movement
        
        start_px = (offset_x + p1[0]*CELL_SIZE + 30, start_y + p1[1]*CELL_SIZE + 30)
        end_px = (offset_x + p2[0]*CELL_SIZE + 30, start_y + p2[1]*CELL_SIZE + 30)
        mid_px = (end_px[0], start_px[1]) # Corner point
        
        # Draw full path so far (Manhattan style)
        # This is tricky to draw "all previous" as Manhattan easily without storing segments.
        # We'll just draw the current segment being traversed.
        pygame.draw.line(screen, BLUE, start_px, mid_px, 3)
        pygame.draw.line(screen, BLUE, mid_px, end_px, 3)
        
        # Interpolate Truck Position
        if truck["progress"] < 0.5:
            # Moving X
            local_prog = truck["progress"] * 2
            curr_x = start_px[0] + (mid_px[0] - start_px[0]) * local_prog
            curr_y = start_px[1]
        else:
            # Moving Y
            local_prog = (truck["progress"] - 0.5) * 2
            curr_x = mid_px[0]
            curr_y = mid_px[1] + (end_px[1] - mid_px[1]) * local_prog
            
        pygame.draw.circle(screen, BLUE, (int(curr_x), int(curr_y)), 15)
        
        # Update Progress
        truck["progress"] += 0.05 # Slower animation
        
        if truck["progress"] >= 1:
            truck["progress"] = 0
            truck["target_idx"] += 1
            
            # Add 30 mins to operation time per edge completed
            truck["current_op_time"] += 0.5
            metrics["hours"] += 0.5
            
            # Empty bin if we reached one (target_idx is now next, so we just finished target_idx-1)
            # Wait, p2 was the target. We just finished p2.
            # Find which bin is at p2
            finished_node = truck["path"][truck["target_idx"]-1]
            for b in bins:
                if b['X'] == finished_node[0] and b['Y'] == finished_node[1]:
                    state[b['Bin_ID']] = 0
            
            if truck["target_idx"] >= len(truck["path"]):
                truck["active"] = False

    # Info Panel
    panel_y = HEIGHT - INFO_PANEL_HEIGHT - MARGIN
    pygame.draw.rect(screen, GRAY, (0, panel_y, WIDTH, INFO_PANEL_HEIGHT))
    
    # Time Display
    # If truck is active, we show the "Operation Time" adding up
    display_hour = current_hour
    time_str = f"{current_hour%24}:00"
    if truck["active"]:
        # Show time passing during operation? 
        # Or just show "Collection in Progress (+X.X hours)"
        status_str = f"COLLECTING... (+{truck['current_op_time']:.1f} hrs)"
        color_status = BLUE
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
    screen.blit(font.render(f"Overflows: {metrics['overflow']}", True, RED), (300, m_y))

    pygame.display.flip()
    
    # Only increment global hour if truck is NOT active
    if not truck["active"]:
        current_hour += 1
        if current_hour > max_hour:
            current_hour = min_hour
            # Reset
            metrics = {"dist": 0, "fuel": 0, "hours": 0, "overflow": 0}
            state = {b['Bin_ID']: 0.0 for b in bins}
        clock.tick(FPS) # Normal speed
    else:
        clock.tick(60) # Fast animation for truck

pygame.quit()
