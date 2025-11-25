# Smart Garbage Route Optimization: Methodology

## 1. Problem Statement
Traditional garbage collection relies on fixed schedules (e.g., daily or weekly), leading to inefficiencies:
- **Wasted Fuel & Time**: Trucks visit empty bins.
- **Overflows**: Rapidly filling bins are missed between scheduled visits.
- **High Operational Costs**: Unnecessary trips increase labor and vehicle wear.

## 2. Solution Overview
We propose a **Smart Daily Batching System (Model 4)** that utilizes IoT sensor data and AI-driven predictions to optimize collection routes. This system is compared against a **Routine Strategy** to demonstrate efficiency gains.

## 3. Methodology

### 3.1 Data Collection
- **IoT Sensors**: Ultrasonic sensors in each bin measure fill levels in real-time.
- **Dataset**: A 2-month simulation dataset (Weeks 1-8) capturing hourly fill rates for 15 bins across different zones (Residential, Industrial, Market, Garden).

### 3.2 Strategies Compared

#### A. Routine Strategy (Baseline)
- **Schedule**: Fixed daily collection at **11:00 AM**.
- **Logic**: The truck visits **every single bin**, regardless of its fill level.
- **Routing**: Solves the Traveling Salesperson Problem (TSP) to find the shortest path visiting all 15 bins.

#### B. Model 4: Smart Daily Batching (Proposed)
- **Schedule**: Dynamic collection at **11:00 AM**.
- **Prediction Engine**:
    - Uses an **LSTM (Long Short-Term Memory)** neural network.
    - At 11 AM, it predicts the fill level for the **next 24 hours** for every bin.
- **Decision Logic**:
    - A bin is selected for collection **only if** its predicted fill level exceeds the **Critical Threshold (80%)** within the next 24 hours.
    - This proactive approach prevents overflows before they happen while skipping bins that don't need service.
- **Routing**: Solves TSP for only the *selected subset* of bins.

### 3.3 Routing Algorithm
- **Algorithm**: Nearest Neighbor Heuristic for TSP.
- **Distance Metric**: Manhattan Distance ($|x_1 - x_2| + |y_1 - y_2|$), suitable for grid-like city layouts.
- **Optimization**: Minimizes total travel distance starting and ending at the Depot (0,0).

## 4. Key Metrics
We evaluate performance based on:
1.  **Operation Hours**: Total time spent collecting (travel time + service time per bin).
2.  **Distance Traveled**: Total grid units covered.
3.  **Fuel Consumption**: Proportional to distance (0.5 units/km).
4.  **Overflow Count**: Number of times a bin reaches 100% capacity.
5.  **Efficiency**: Percentage reduction in operation hours compared to the Routine strategy.

## 5. Visual Simulation
The `visual_sim.py` tool demonstrates this logic in real-time:
- **Left Map (Routine)**: Shows the truck visiting every bin daily.
- **Right Map (Smart)**: Shows the truck visiting only high-risk bins (highlighted with magenta borders).
- **Indicators**: Real-time fill levels and AI predictions are displayed on the bins.
