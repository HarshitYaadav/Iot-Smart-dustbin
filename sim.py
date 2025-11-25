import random
import math
import pandas as pd
import time

# Optional visualization
try:
    import pygame
    PYGAME_AVAILABLE = True
except Exception:
    PYGAME_AVAILABLE = False

# ---------------------------
# Configurable simulation params
# ---------------------------
GRID_SIZE = 10
CELL_SIZE = 60
VISUALIZE = True and PYGAME_AVAILABLE  # set to False to skip pygame and speed up
WEEKS = 7
DAYS_PER_WEEK = 7
HOURS_PER_DAY = 24
TICK_DELAY_MS = 120  # pygame frame delay when visualizing
SEED = 42  # reproducible runs

# Autocorrelation blending: how much of new rate vs previous rate affects fill
RATE_BLEND = 0.65  # 65% current rate + 35% last rate

# Rare-outlier probability and magnitude (kept small)
OUTLIER_PROB = 0.003
OUTLIER_MAG_MIN = 2.0
OUTLIER_MAG_MAX = 4.0

# Noise standard deviation (small)
NOISE_SIGMA = 0.12

random.seed(SEED)

# ---------------------------
# Colors / UI (if visualizing)
# ---------------------------
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (180, 180, 180)
GREEN = (0, 200, 0)
YELLOW = (255, 220, 0)
RED = (255, 0, 0)
BLUE = (0, 120, 255)

AREA_COLORS = {
    "Residential": (204, 230, 255),
    "Industrial": (255, 204, 204),
    "Market": (255, 250, 204),
    "Garden": (204, 255, 204),
    "Random": (240, 204, 255),
}

# ---------------------------
# City zoning (same layout semantics as your previous code)
# ---------------------------
CELL_AREAS = {}
for x in range(GRID_SIZE):
    for y in range(GRID_SIZE):
        if x < 6 and y < 5:
            CELL_AREAS[(x, y)] = "Residential"
        elif 6 <= x < 10 and y < 5:
            CELL_AREAS[(x, y)] = "Industrial"
        elif 3 <= x < 7 and 5 <= y < 7:
            CELL_AREAS[(x, y)] = "Market"
        elif x < 3 and 5 <= y < 8:
            CELL_AREAS[(x, y)] = "Garden"
        else:
            CELL_AREAS[(x, y)] = "Random"

# ---------------------------
# Bin placement (example set from your original)
# ---------------------------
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

# Initialize bin dynamic fields ONCE for entire simulation
for b in bins:
    b["Fill"] = 0.0
    b["Full_Since"] = None
    b["Last_Fill_Rate"] = 0.0
    b["Battery"] = 100.0

# population / area multipliers (clear separation)
AREA_MULT = {
    "Residential": 1.20,
    "Industrial": 1.80,
    "Market": 1.60,
    "Garden": 1.10,
    "Random": 1.00,
}

DAYS_OF_WEEK = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# ---------------------------
# Hourly baseline profile (deterministic, learnable)
# ---------------------------
DEFAULT_HOURLY_PROFILE = {
    0: 0.18, 1: 0.12, 2: 0.10, 3: 0.10, 4: 0.10, 5: 0.20,
    6: 0.95, 7: 1.15, 8: 1.00, 9: 0.80, 10: 0.70, 11: 0.65,
    12: 0.85, 13: 0.90, 14: 0.75, 15: 0.70, 16: 0.85,
    17: 1.05, 18: 1.75, 19: 1.90, 20: 1.60, 21: 0.60, 22: 0.40, 23: 0.30
}

# ---------------------------
# Learnable / ML-friendly fill-rate generator
# ---------------------------
def get_fill_rate(area, day_idx, hour, is_holiday, is_rainy):
    """
    Returns a smooth, learnable fill-rate (units = percent per hour).
    """
    # base hourly component (deterministic)
    base = DEFAULT_HOURLY_PROFILE.get(hour, 0.6)

    # apply area multiplier (consistent separation)
    base *= AREA_MULT.get(area, 1.0)

    # weekly effect (weekend mild effect)
    day_name = DAYS_OF_WEEK[day_idx % 7]
    if day_name in ("Sat", "Sun"):
        # market might be quieter on weekend for some sims; keep mild change
        if area == "Market":
            base *= 0.90
        else:
            base *= 1.10

    # weather effect (mild)
    if is_rainy:
        # garden and market get reduced; residential slightly more indoor waste
        if area in ("Garden", "Market"):
            base *= 0.85
        elif area == "Residential":
            base *= 1.08
        else:
            base *= 0.95

    # holiday effect (mild)
    if is_holiday:
        if area in ("Market", "Garden"):
            base *= 1.12
        elif area == "Industrial":
            base *= 0.70
        else:
            base *= 1.05

    # small gaussian noise so model learns robustly
    noise = random.gauss(0, NOISE_SIGMA)
    base += noise

    # rare small outlier
    if random.random() < OUTLIER_PROB:
        base += random.uniform(OUTLIER_MAG_MIN, OUTLIER_MAG_MAX)

    # clamp lower bound
    return max(base, 0.02)


def get_color(bin_data):
    if bin_data["Full_Since"] is not None:
        return BLUE
    fill = bin_data["Fill"]
    if fill < 30:
        return GREEN
    elif fill < 70:
        return YELLOW
    else:
        return RED

# ---------------------------
# Optional: Pygame setup
# ---------------------------
if VISUALIZE:
    if not PYGAME_AVAILABLE:
        print("pygame not available — switching to headless mode")
        VISUALIZE = False
    else:
        import pygame
        pygame.init()
        WIDTH, HEIGHT = GRID_SIZE * CELL_SIZE, GRID_SIZE * CELL_SIZE + 140
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("ML-friendly Garbage Fill Simulation (Continuous)")
        font = pygame.font.SysFont("Arial", 18)

# ---------------------------
# Continuous Simulation runner (7 weeks without reset)
# ---------------------------
all_records = []
week_records = {w: [] for w in range(1, WEEKS + 1)}

print(f"Starting CONTINUOUS simulation for {WEEKS} weeks...")

# Pre-generate day/weather schedule for ALL weeks (so ML sees structured patterns)
day_weather = []
for w in range(WEEKS):
    for d in range(DAYS_PER_WEEK):
        is_holiday = (random.random() < 0.08)  # ~8% chance
        is_rainy = (random.random() < 0.14)    # ~14% chance
        day_weather.append((is_holiday, is_rainy))

day = 0
hour = 0
global_hour = 0
current_week = 1

running = True
# Run continuous simulation
while running:
    # Handle pygame events if visualizing
    if VISUALIZE:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
                VISUALIZE = False

    # Calculate current week
    current_week = (day // DAYS_PER_WEEK) + 1
    week_day = day % DAYS_PER_WEEK
    
    # Get weather / holiday flags for current day
    is_holiday, is_rainy = day_weather[day]

    # Update each bin
    for b in bins:
        if b["Full_Since"] is not None:
            # Simulate collection after N hours awaiting collection
            if global_hour - b["Full_Since"] >= 4:
                # Reset bin and mark picked up
                b["Fill"] = 0.0
                b["Full_Since"] = None
                b["Last_Fill_Rate"] = 0.0
            # Otherwise remain full (awaiting collection)
        else:
            # Compute a smooth, learnable fill rate
            rate = get_fill_rate(b["Area"], day, hour, is_holiday, is_rainy)
            # Blend with last rate for autocorrelation / smoothing
            blended_rate = RATE_BLEND * rate + (1.0 - RATE_BLEND) * b["Last_Fill_Rate"]
            # Update fill (cap at 100)
            b["Fill"] = min(b["Fill"] + blended_rate, 100.0)
            # If full, set timestamp
            if b["Fill"] >= 100.0 - 1e-6:
                b["Fill"] = 100.0
                b["Full_Since"] = global_hour
            # Store last rate for next step
            b["Last_Fill_Rate"] = blended_rate

        # Optionally decay battery slightly (simulated telemetry)
        b["Battery"] = max(0.0, b.get("Battery", 100.0) - random.uniform(0.0, 0.02))

        # Log record (rounded values to keep CSV tidy)
        day_name = DAYS_OF_WEEK[week_day]
        record = {
            "week": current_week,
            "timestamp": f"Week{current_week}_Day{week_day+1}_Hour{hour:02d}",
            "global_hour": global_hour,
            "day_index": week_day + 1,
            "day_name": day_name,
            "hour": hour,
            "area_type": b["Area"],
            "bin_id": b["Bin_ID"],
            "bin_x": b["X"],
            "bin_y": b["Y"],
            "fill_level": round(b["Fill"], 4),
            "fill_rate": round(b["Last_Fill_Rate"], 4),
            "is_holiday": int(is_holiday),
            "is_rainy": int(is_rainy),
            "is_weekend": int(day_name in ["Sat", "Sun"]),
            "area_multiplier": AREA_MULT.get(b["Area"], 1.0),
            "is_full": int(b["Fill"] >= 100.0),
            "awaiting_collection": int(b["Full_Since"] is not None),
            "battery": round(b["Battery"], 3),
        }
        
        # Add to current week's records
        week_records[current_week].append(record)
        all_records.append(record)

    # Visualization (if enabled)
    if VISUALIZE:
        # Draw areas
        for (x, y), area in CELL_AREAS.items():
            pygame.draw.rect(screen, AREA_COLORS[area], (x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE))
        # Grid
        for x in range(0, GRID_SIZE * CELL_SIZE, CELL_SIZE):
            pygame.draw.line(screen, GRAY, (x, 0), (x, GRID_SIZE * CELL_SIZE))
        for y in range(0, GRID_SIZE * CELL_SIZE, CELL_SIZE):
            pygame.draw.line(screen, GRAY, (0, y), (GRID_SIZE * CELL_SIZE, y))
        # Bins
        for b in bins:
            rect = pygame.Rect(b["X"] * CELL_SIZE, b["Y"] * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(screen, get_color(b), rect)
            pygame.draw.rect(screen, BLACK, rect, 2)
            screen.blit(font.render(str(b["Bin_ID"]), True, BLACK), (b["X"] * CELL_SIZE + 5, b["Y"] * CELL_SIZE + 5))
            screen.blit(font.render(f"{int(b['Fill'])}%", True, BLACK), (b["X"] * CELL_SIZE + 5, b["Y"] * CELL_SIZE + 30))
        # Info panel
        info_y = GRID_SIZE * CELL_SIZE + 8
        pygame.draw.rect(screen, WHITE, (0, GRID_SIZE * CELL_SIZE, GRID_SIZE * CELL_SIZE, 140))
        day_name = DAYS_OF_WEEK[week_day]
        full_bins = sum(1 for b in bins if b["Fill"] >= 80.0)
        awaiting_bins = sum(1 for b in bins if b["Full_Since"] is not None)
        info_text = f"Week {current_week}/{WEEKS} | Day {week_day+1}/{DAYS_PER_WEEK} ({day_name}) | Hour {hour:02d}:00 | {'HOLIDAY' if is_holiday else 'Normal'} | {'RAINY' if is_rainy else 'Clear'}"
        stats = f"Bins >80%: {full_bins}/{len(bins)} | Awaiting collection: {awaiting_bins}"
        screen.blit(font.render(info_text, True, BLACK), (10, info_y))
        screen.blit(font.render(stats, True, BLACK), (10, info_y + 26))
        pygame.display.flip()
        pygame.time.delay(TICK_DELAY_MS)
    else:
        # When headless, optionally sleep a tiny bit to avoid 100% CPU
        time.sleep(0.001)

    # Advance time
    hour += 1
    global_hour += 1
    if hour >= HOURS_PER_DAY:
        hour = 0
        day += 1
        
        # Check if week completed
        if day > 0 and day % DAYS_PER_WEEK == 0:
            completed_week = day // DAYS_PER_WEEK
            if completed_week <= WEEKS:
                print(f"  -> Week {completed_week} completed (continuous data, bins NOT reset)")
        
        # Check if all weeks completed
        if day >= WEEKS * DAYS_PER_WEEK:
            running = False

# Save individual weekly CSVs
print("\nSaving weekly CSV files...")
for week_num in range(1, WEEKS + 1):
    if week_records[week_num]:
        df_week = pd.DataFrame(week_records[week_num])
        week_fname = f"garbage_sim_week_{week_num}.csv"
        df_week.to_csv(week_fname, index=False)
        print(f"  -> Week {week_num} saved to {week_fname}  (rows: {len(week_records[week_num])})")

# Save combined CSV
df_all = pd.DataFrame(all_records)
all_fname = "garbage_sim_all_weeks.csv"
df_all.to_csv(all_fname, index=False)
print(f"\nAll weeks combined saved to {all_fname} (rows: {len(all_records)})")

if VISUALIZE and PYGAME_AVAILABLE:
    pygame.quit()

print("\n✅ Continuous simulation complete!")
print(f"📊 Total hours simulated: {global_hour}")
print(f"📊 Total records generated: {len(all_records)}")