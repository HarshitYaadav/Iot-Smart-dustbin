import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow import keras
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("=" * 60)
print("🧪 GARBAGE BIN FILL LEVEL PREDICTION - TESTING")
print("=" * 60)

# ---------------------------
# Load Model and Preprocessors
# ---------------------------
print("\n📂 Loading model and preprocessors...")

model = keras.models.load_model('garbage_bin_predictor.keras')
scaler = joblib.load('scaler.pkl')
area_encoder = joblib.load('area_encoder.pkl')
day_encoder = joblib.load('day_encoder.pkl')
config = joblib.load('model_config.pkl')

LOOKBACK_HOURS = config['lookback_hours']
PREDICTION_HORIZON = config['prediction_horizon']
feature_cols = config['feature_cols']
TRAIN_WEEKS = config['train_weeks']

print(f"  ✅ Model loaded successfully")
print(f"  ✅ Lookback: {LOOKBACK_HOURS} hours")
print(f"  ✅ Horizon: {PREDICTION_HORIZON} hours")
print(f"  ✅ Trained on weeks: {TRAIN_WEEKS}")

# ---------------------------
# Load Test Data
# ---------------------------
TEST_WEEKS = [6, 7]
print(f"\n📂 Loading test data from weeks {TEST_WEEKS}...")

dfs = []
for week in TEST_WEEKS:
    fname = f"garbage_sim_week_{week}.csv"
    if os.path.exists(fname):
        df = pd.read_csv(fname)
        dfs.append(df)
        print(f"  ✅ Loaded {len(df)} rows from {fname} (Week {week})")
    else:
        print(f"  ⚠️  Warning: {fname} not found!")

if not dfs:
    raise FileNotFoundError("No test data found!")

df_test = pd.concat(dfs, ignore_index=True)
print(f"\n📊 Total test data: {len(df_test)} rows from weeks {TEST_WEEKS}")
print(f"Week breakdown: {df_test['week'].value_counts().sort_index().to_dict()}")

# ---------------------------
# Feature Engineering (same as training)
# ---------------------------
print("\n🔧 Engineering features...")

df_test['area_encoded'] = area_encoder.transform(df_test['area_type'])
df_test['day_encoded'] = day_encoder.transform(df_test['day_name'])

df_test['hour_sin'] = np.sin(2 * np.pi * df_test['hour'] / 24)
df_test['hour_cos'] = np.cos(2 * np.pi * df_test['hour'] / 24)

df_test['day_sin'] = np.sin(2 * np.pi * df_test['day_encoded'] / 7)
df_test['day_cos'] = np.cos(2 * np.pi * df_test['day_encoded'] / 7)

# ---------------------------
# Create Test Sequences
# ---------------------------
print(f"\n🔄 Creating test sequences...")

def create_sequences(df, bin_id, lookback=12, horizon=6):
    """Create sequences for a specific bin."""
    bin_data = df[df['bin_id'] == bin_id].sort_values('global_hour').reset_index(drop=True)
    
    if len(bin_data) < lookback + horizon:
        return None, None, None
    
    X_sequences = []
    y_sequences = []
    metadata = []
    
    for i in range(len(bin_data) - lookback - horizon + 1):
        X_seq = bin_data.iloc[i:i+lookback][feature_cols].values
        y_seq = bin_data.iloc[i+lookback:i+lookback+horizon]['fill_level'].values
        
        # Store metadata for analysis
        meta = {
            'bin_id': bin_id,
            'week': bin_data.iloc[i+lookback]['week'],
            'global_hour': bin_data.iloc[i+lookback]['global_hour'],
            'area_type': bin_data.iloc[i+lookback]['area_type'],
            'current_fill': bin_data.iloc[i+lookback-1]['fill_level'],
        }
        
        X_sequences.append(X_seq)
        y_sequences.append(y_seq)
        metadata.append(meta)
    
    return np.array(X_sequences), np.array(y_sequences), metadata

# Create sequences for all bins
all_X = []
all_y = []
all_meta = []
bin_ids = df_test['bin_id'].unique()

for bin_id in bin_ids:
    X_bin, y_bin, meta_bin = create_sequences(df_test, bin_id, LOOKBACK_HOURS, PREDICTION_HORIZON)
    if X_bin is not None:
        all_X.append(X_bin)
        all_y.append(y_bin)
        all_meta.extend(meta_bin)
        print(f"  Bin {bin_id:2d}: Created {len(X_bin):4d} test sequences")

X_test = np.concatenate(all_X, axis=0)
y_test = np.concatenate(all_y, axis=0)

print(f"\n✅ Created {len(X_test)} total test sequences")
print(f"   X shape: {X_test.shape}")
print(f"   y shape: {y_test.shape}")

# ---------------------------
# Normalize Features
# ---------------------------
print("\n📏 Normalizing test features...")

n_samples, n_timesteps, n_features = X_test.shape
X_reshaped = X_test.reshape(-1, n_features)
X_scaled = scaler.transform(X_reshaped)
X_test_scaled = X_scaled.reshape(n_samples, n_timesteps, n_features)

# ---------------------------
# Make Predictions
# ---------------------------
print("\n🔮 Making predictions...")

y_pred = model.predict(X_test_scaled, batch_size=64, verbose=1)

print(f"  ✅ Generated {len(y_pred)} predictions")

# ---------------------------
# Evaluate Overall Performance
# ---------------------------
print("\n" + "="*60)
print("📊 OVERALL TEST RESULTS (Weeks 6 & 7)")
print("="*60)

overall_mae = mean_absolute_error(y_test.flatten(), y_pred.flatten())
overall_rmse = np.sqrt(mean_squared_error(y_test.flatten(), y_pred.flatten()))
overall_r2 = r2_score(y_test.flatten(), y_pred.flatten())

# Calculate MAPE (avoiding division by zero)
mask = y_test.flatten() > 0.1
mape = np.mean(np.abs((y_test.flatten()[mask] - y_pred.flatten()[mask]) / y_test.flatten()[mask])) * 100

print(f"  MAE:  {overall_mae:.3f}%")
print(f"  RMSE: {overall_rmse:.3f}%")
print(f"  MAPE: {mape:.2f}%")
print(f"  R²:   {overall_r2:.4f}")

# ---------------------------
# Per-Hour Analysis
# ---------------------------
print("\n" + "="*60)
print("📊 PER-HOUR PREDICTION ACCURACY")
print("="*60)

for h in range(PREDICTION_HORIZON):
    hour_mae = mean_absolute_error(y_test[:, h], y_pred[:, h])
    hour_rmse = np.sqrt(mean_squared_error(y_test[:, h], y_pred[:, h]))
    hour_r2 = r2_score(y_test[:, h], y_pred[:, h])
    print(f"  Hour +{h+1}: MAE={hour_mae:6.3f}%  RMSE={hour_rmse:6.3f}%  R²={hour_r2:7.4f}")

# ---------------------------
# Per-Week Analysis
# ---------------------------
print("\n" + "="*60)
print("📊 PER-WEEK EVALUATION")
print("="*60)

meta_df = pd.DataFrame(all_meta)
meta_df['predictions'] = [pred for pred in y_pred]
meta_df['actuals'] = [actual for actual in y_test]

for week in TEST_WEEKS:
    week_mask = meta_df['week'] == week
    week_pred = np.concatenate([p for p in meta_df[week_mask]['predictions']])
    week_actual = np.concatenate([a for a in meta_df[week_mask]['actuals']])
    
    week_mae = mean_absolute_error(week_actual, week_pred)
    week_rmse = np.sqrt(mean_squared_error(week_actual, week_pred))
    week_r2 = r2_score(week_actual, week_pred)
    
    print(f"\nWeek {week}:")
    print(f"  MAE:     {week_mae:.3f}%")
    print(f"  RMSE:    {week_rmse:.3f}%")
    print(f"  R²:      {week_r2:.4f}")
    print(f"  Samples: {week_mask.sum()}")

# ---------------------------
# Per-Area Analysis
# ---------------------------
print("\n" + "="*60)
print("📊 PER-AREA EVALUATION")
print("="*60)

for area in sorted(meta_df['area_type'].unique()):
    area_mask = meta_df['area_type'] == area
    area_pred = np.concatenate([p for p in meta_df[area_mask]['predictions']])
    area_actual = np.concatenate([a for a in meta_df[area_mask]['actuals']])
    
    area_mae = mean_absolute_error(area_actual, area_pred)
    area_rmse = np.sqrt(mean_squared_error(area_actual, area_pred))
    area_r2 = r2_score(area_actual, area_pred)
    
    print(f"\n{area}:")
    print(f"  MAE:     {area_mae:.3f}%")
    print(f"  RMSE:    {area_rmse:.3f}%")
    print(f"  R²:      {area_r2:.4f}")
    print(f"  Samples: {area_mask.sum()}")

# ---------------------------
# Per-Bin Analysis
# ---------------------------
print("\n" + "="*60)
print("📊 PER-BIN EVALUATION")
print("="*60)

bin_stats = []
for bin_id in sorted(meta_df['bin_id'].unique()):
    bin_mask = meta_df['bin_id'] == bin_id
    bin_pred = np.concatenate([p for p in meta_df[bin_mask]['predictions']])
    bin_actual = np.concatenate([a for a in meta_df[bin_mask]['actuals']])
    
    bin_mae = mean_absolute_error(bin_actual, bin_pred)
    bin_rmse = np.sqrt(mean_squared_error(bin_actual, bin_pred))
    bin_r2 = r2_score(bin_actual, bin_pred)
    area = meta_df[bin_mask].iloc[0]['area_type']
    
    bin_stats.append({
        'bin_id': bin_id,
        'area': area,
        'mae': bin_mae,
        'rmse': bin_rmse,
        'r2': bin_r2,
        'samples': bin_mask.sum()
    })
    
    print(f"Bin {bin_id:2d} ({area:12s}): MAE={bin_mae:6.3f}%  RMSE={bin_rmse:6.3f}%  R²={bin_r2:7.4f}  (n={bin_mask.sum()})")

# ---------------------------
# Save Predictions
# ---------------------------
print("\n💾 Saving predictions...")

results_df = meta_df.copy()
# Unpack predictions and actuals into separate columns
for h in range(PREDICTION_HORIZON):
    results_df[f'predicted_h{h+1}'] = [pred[h] for pred in y_pred]
    results_df[f'actual_h{h+1}'] = [actual[h] for actual in y_test]

results_df.drop(['predictions', 'actuals'], axis=1, inplace=True)
results_df.to_csv('test_predictions_weeks_6_7.csv', index=False)
print(f"  ✅ Saved predictions to: test_predictions_weeks_6_7.csv")

# ---------------------------
# Visualizations
# ---------------------------
print("\n📊 Creating visualizations...")

# 1. Prediction Error Distribution
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for h in range(PREDICTION_HORIZON):
    errors = y_test[:, h] - y_pred[:, h]
    axes[h].hist(errors, bins=50, edgecolor='black', alpha=0.7)
    axes[h].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[h].set_xlabel('Prediction Error (%)', fontsize=10)
    axes[h].set_ylabel('Frequency', fontsize=10)
    axes[h].set_title(f'Hour +{h+1} Error Distribution\nMAE={mean_absolute_error(y_test[:, h], y_pred[:, h]):.2f}%', 
                     fontsize=10, fontweight='bold')
    axes[h].grid(True, alpha=0.3)

plt.suptitle('Prediction Error Distribution by Hour', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('test_error_distribution.png', dpi=300, bbox_inches='tight')
print("  ✅ Saved: test_error_distribution.png")

# 2. Sample Predictions
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
axes = axes.flatten()

sample_indices = np.random.choice(len(X_test), size=9, replace=False)

for idx, sample_idx in enumerate(sample_indices):
    actual = y_test[sample_idx]
    predicted = y_pred[sample_idx]
    
    hours = range(1, PREDICTION_HORIZON + 1)
    axes[idx].plot(hours, actual, 'o-', label='Actual', linewidth=2, markersize=8, color='blue')
    axes[idx].plot(hours, predicted, 's--', label='Predicted', linewidth=2, markersize=8, color='red')
    
    meta = all_meta[sample_idx]
    axes[idx].set_xlabel('Hours Ahead', fontsize=10)
    axes[idx].set_ylabel('Fill Level (%)', fontsize=10)
    axes[idx].set_title(f'Bin {meta["bin_id"]} ({meta["area_type"]}) - Week {meta["week"]}', 
                       fontsize=10, fontweight='bold')
    axes[idx].legend(fontsize=9)
    axes[idx].grid(True, alpha=0.3)
    axes[idx].set_ylim(0, 100)

plt.suptitle('Sample Test Predictions', fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('test_sample_predictions.png', dpi=300, bbox_inches='tight')
print("  ✅ Saved: test_sample_predictions.png")

# 3. Actual vs Predicted Scatter (all horizons)
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for h in range(PREDICTION_HORIZON):
    axes[h].scatter(y_test[:, h], y_pred[:, h], alpha=0.3, s=10)
    axes[h].plot([0, 100], [0, 100], 'r--', linewidth=2, label='Perfect Prediction')
    axes[h].set_xlabel('Actual Fill Level (%)', fontsize=10)
    axes[h].set_ylabel('Predicted Fill Level (%)', fontsize=10)
    axes[h].set_title(f'Hour +{h+1}\nR²={r2_score(y_test[:, h], y_pred[:, h]):.4f}', 
                     fontsize=10, fontweight='bold')
    axes[h].legend(fontsize=9)
    axes[h].grid(True, alpha=0.3)
    axes[h].set_xlim(0, 100)
    axes[h].set_ylim(0, 100)

plt.suptitle('Actual vs Predicted Fill Levels', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('test_actual_vs_predicted.png', dpi=300, bbox_inches='tight')
print("  ✅ Saved: test_actual_vs_predicted.png")

# 4. Per-Area Performance
fig, ax = plt.subplots(figsize=(10, 6))

areas = sorted(meta_df['area_type'].unique())
area_maes = []

for area in areas:
    area_mask = meta_df['area_type'] == area
    area_pred = np.concatenate([p for p in meta_df[area_mask]['predictions']])
    area_actual = np.concatenate([a for a in meta_df[area_mask]['actuals']])
    area_mae = mean_absolute_error(area_actual, area_pred)
    area_maes.append(area_mae)

bars = ax.bar(areas, area_maes, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
ax.set_xlabel('Area Type', fontsize=12, fontweight='bold')
ax.set_ylabel('MAE (%)', fontsize=12, fontweight='bold')
ax.set_title('Prediction Accuracy by Area Type', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f}%',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('test_area_performance.png', dpi=300, bbox_inches='tight')
print("  ✅ Saved: test_area_performance.png")

# ---------------------------
# Summary
# ---------------------------
print("\n" + "="*60)
print("✅ TESTING COMPLETE!")
print("="*60)
print(f"📊 Test Samples: {len(X_test)}")
print(f"📊 Overall MAE: {overall_mae:.3f}%")
print(f"📊 Overall RMSE: {overall_rmse:.3f}%")
print(f"📊 Overall R²: {overall_r2:.4f}")
print(f"\n📁 Results saved to: test_predictions_weeks_6_7.csv")
print(f"📁 Visualizations saved (4 PNG files)")
print("="*60)