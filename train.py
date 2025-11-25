import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import matplotlib.pyplot as plt
import os

print("=" * 60)
print("🚀 GARBAGE BIN FILL LEVEL PREDICTION - TRAINING")
print("=" * 60)

# ---------------------------
# Configuration
# ---------------------------
TRAIN_WEEKS = [1, 2, 3, 4, 5]  # Training data
LOOKBACK_HOURS = 12  # How many hours of history to use
PREDICTION_HORIZON = 6  # Predict next 6 hours
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.15

# ---------------------------
# Load Data
# ---------------------------
print(f"\n📂 Loading training data from weeks {TRAIN_WEEKS}...")
dfs = []
for week in TRAIN_WEEKS:
    fname = f"garbage_sim_week_{week}.csv"
    if os.path.exists(fname):
        df = pd.read_csv(fname)
        dfs.append(df)
        print(f"  ✅ Loaded {len(df)} rows from {fname} (Week {week})")
    else:
        print(f"  ⚠️  Warning: {fname} not found!")

if not dfs:
    raise FileNotFoundError("No training data found!")

df_train = pd.concat(dfs, ignore_index=True)
print(f"\n📊 Total training data: {len(df_train)} rows from weeks {TRAIN_WEEKS}")
print(f"Week breakdown: {df_train['week'].value_counts().sort_index().to_dict()}")

# ---------------------------
# Feature Engineering
# ---------------------------
print("\n🔧 Engineering features...")

# Encode categorical features
area_encoder = LabelEncoder()
day_encoder = LabelEncoder()

df_train['area_encoded'] = area_encoder.fit_transform(df_train['area_type'])
df_train['day_encoded'] = day_encoder.fit_transform(df_train['day_name'])

# Cyclical encoding for hour (24-hour cycle)
df_train['hour_sin'] = np.sin(2 * np.pi * df_train['hour'] / 24)
df_train['hour_cos'] = np.cos(2 * np.pi * df_train['hour'] / 24)

# Cyclical encoding for day of week (7-day cycle)
df_train['day_sin'] = np.sin(2 * np.pi * df_train['day_encoded'] / 7)
df_train['day_cos'] = np.cos(2 * np.pi * df_train['day_encoded'] / 7)

print(f"  ✅ Encoded area types: {list(area_encoder.classes_)}")
print(f"  ✅ Encoded day names: {list(day_encoder.classes_)}")

# ---------------------------
# Create Sequences for LSTM
# ---------------------------
print(f"\n🔄 Creating sequences (lookback={LOOKBACK_HOURS}h, horizon={PREDICTION_HORIZON}h)...")

# Define features to use
feature_cols = [
    'fill_level',           # Current fill level (most important)
    'fill_rate',            # Current fill rate
    'hour_sin', 'hour_cos', # Time of day (cyclical)
    'day_sin', 'day_cos',   # Day of week (cyclical)
    'is_holiday',           # Holiday flag
    'is_rainy',             # Weather flag
    'is_weekend',           # Weekend flag
    'area_encoded',         # Area type
    'area_multiplier',      # Area-specific multiplier
    'is_full',              # If bin is full
    'awaiting_collection',  # If awaiting pickup
]

def create_sequences(df, bin_id, lookback=12, horizon=6):
    """
    Create sequences for a specific bin.
    X: [lookback_hours, num_features] - historical data
    y: [horizon] - future fill levels to predict
    """
    bin_data = df[df['bin_id'] == bin_id].sort_values('global_hour').reset_index(drop=True)
    
    if len(bin_data) < lookback + horizon:
        return None, None
    
    X_sequences = []
    y_sequences = []
    
    for i in range(len(bin_data) - lookback - horizon + 1):
        # Input: past lookback hours
        X_seq = bin_data.iloc[i:i+lookback][feature_cols].values
        
        # Output: next horizon hours of fill levels
        y_seq = bin_data.iloc[i+lookback:i+lookback+horizon]['fill_level'].values
        
        X_sequences.append(X_seq)
        y_sequences.append(y_seq)
    
    return np.array(X_sequences), np.array(y_sequences)

# Create sequences for all bins
all_X = []
all_y = []
bin_ids = df_train['bin_id'].unique()

for bin_id in bin_ids:
    X_bin, y_bin = create_sequences(df_train, bin_id, LOOKBACK_HOURS, PREDICTION_HORIZON)
    if X_bin is not None:
        all_X.append(X_bin)
        all_y.append(y_bin)
        print(f"  Bin {bin_id:2d}: Created {len(X_bin):4d} sequences")

X_train_full = np.concatenate(all_X, axis=0)
y_train_full = np.concatenate(all_y, axis=0)

print(f"\n✅ Created {len(X_train_full)} total sequences")
print(f"   X shape: {X_train_full.shape} (samples, timesteps, features)")
print(f"   y shape: {y_train_full.shape} (samples, horizon)")

# ---------------------------
# Normalize Features
# ---------------------------
print("\n📏 Normalizing features...")

# Reshape for scaling
n_samples, n_timesteps, n_features = X_train_full.shape
X_reshaped = X_train_full.reshape(-1, n_features)

# Fit scaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_reshaped)

# Reshape back
X_train_scaled = X_scaled.reshape(n_samples, n_timesteps, n_features)

print(f"  ✅ Features normalized using StandardScaler")

# ---------------------------
# Split into train/validation
# ---------------------------
print(f"\n✂️  Splitting data (validation={VALIDATION_SPLIT*100}%)...")
X_train, X_val, y_train, y_val = train_test_split(
    X_train_scaled, y_train_full, 
    test_size=VALIDATION_SPLIT, 
    random_state=42,
    shuffle=True
)

print(f"  Training samples:   {len(X_train)}")
print(f"  Validation samples: {len(X_val)}")

# ---------------------------
# Build LSTM Model
# ---------------------------
print("\n🏗️  Building LSTM model...")

model = keras.Sequential([
    # First LSTM layer with return sequences
    layers.LSTM(128, return_sequences=True, input_shape=(LOOKBACK_HOURS, n_features)),
    layers.Dropout(0.2),
    
    # Second LSTM layer
    layers.LSTM(64, return_sequences=False),
    layers.Dropout(0.2),
    
    # Dense layers for prediction
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.15),
    
    layers.Dense(32, activation='relu'),
    
    # Output layer: predict next PREDICTION_HORIZON hours
    layers.Dense(PREDICTION_HORIZON, activation='linear')
])

# Compile model
optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)
model.compile(
    optimizer=optimizer,
    loss='mse',
    metrics=['mae', 'mse']
)

print("\n📋 Model Architecture:")
model.summary()

# ---------------------------
# Train Model
# ---------------------------
print(f"\n🎯 Training model for {EPOCHS} epochs...")

# Callbacks
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=7,
        min_lr=1e-6,
        verbose=1
    ),
    keras.callbacks.ModelCheckpoint(
        'best_model.keras',
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
]

# Train
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

# ---------------------------
# Evaluate
# ---------------------------
print("\n📊 Evaluating model on validation set...")
val_loss, val_mae, val_mse = model.evaluate(X_val, y_val, verbose=0)

print(f"\n{'='*60}")
print(f"📈 VALIDATION RESULTS")
print(f"{'='*60}")
print(f"  Loss (MSE): {val_loss:.4f}")
print(f"  MAE:        {val_mae:.4f}%")
print(f"  RMSE:       {np.sqrt(val_mse):.4f}%")
print(f"{'='*60}")

# Make predictions on validation set
y_pred_val = model.predict(X_val, verbose=0)

# Calculate per-hour metrics
print(f"\n📊 Per-Hour Prediction Accuracy:")
for h in range(PREDICTION_HORIZON):
    hour_mae = np.mean(np.abs(y_val[:, h] - y_pred_val[:, h]))
    print(f"  Hour +{h+1}: MAE = {hour_mae:.3f}%")

# ---------------------------
# Save Model and Preprocessors
# ---------------------------
print("\n💾 Saving model and preprocessors...")

model.save('garbage_bin_predictor.keras')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(area_encoder, 'area_encoder.pkl')
joblib.dump(day_encoder, 'day_encoder.pkl')

# Save configuration
config = {
    'lookback_hours': LOOKBACK_HOURS,
    'prediction_horizon': PREDICTION_HORIZON,
    'feature_cols': feature_cols,
    'n_features': n_features,
    'train_weeks': TRAIN_WEEKS,
    'area_classes': list(area_encoder.classes_),
    'day_classes': list(day_encoder.classes_),
}
joblib.dump(config, 'model_config.pkl')

print("  ✅ Saved: garbage_bin_predictor.keras")
print("  ✅ Saved: scaler.pkl")
print("  ✅ Saved: area_encoder.pkl")
print("  ✅ Saved: day_encoder.pkl")
print("  ✅ Saved: model_config.pkl")

# ---------------------------
# Plot Training History
# ---------------------------
print("\n📊 Plotting training history...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Loss plot
axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Loss (MSE)', fontsize=12)
axes[0].set_title('Model Loss During Training', fontsize=14, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

# MAE plot
axes[1].plot(history.history['mae'], label='Training MAE', linewidth=2)
axes[1].plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('MAE (%)', fontsize=12)
axes[1].set_title('Model MAE During Training', fontsize=14, fontweight='bold')
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
print("  ✅ Saved: training_history.png")

# ---------------------------
# Sample Predictions Visualization
# ---------------------------
print("\n📊 Creating sample predictions visualization...")

# Take 5 random samples from validation set
sample_indices = np.random.choice(len(X_val), size=min(5, len(X_val)), replace=False)

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for idx, sample_idx in enumerate(sample_indices):
    if idx >= 6:
        break
    
    # Get actual and predicted
    actual = y_val[sample_idx]
    predicted = y_pred_val[sample_idx]
    
    # Plot
    hours = range(1, PREDICTION_HORIZON + 1)
    axes[idx].plot(hours, actual, 'o-', label='Actual', linewidth=2, markersize=6)
    axes[idx].plot(hours, predicted, 's--', label='Predicted', linewidth=2, markersize=6)
    axes[idx].set_xlabel('Hours Ahead', fontsize=10)
    axes[idx].set_ylabel('Fill Level (%)', fontsize=10)
    axes[idx].set_title(f'Sample {idx+1}', fontsize=11, fontweight='bold')
    axes[idx].legend(fontsize=9)
    axes[idx].grid(True, alpha=0.3)
    axes[idx].set_ylim(0, 100)

# Remove extra subplot
if len(sample_indices) < 6:
    fig.delaxes(axes[5])

plt.suptitle('Sample Validation Predictions (6-hour horizon)', fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('sample_predictions.png', dpi=300, bbox_inches='tight')
print("  ✅ Saved: sample_predictions.png")

# ---------------------------
# Summary
# ---------------------------
print("\n" + "="*60)
print("✅ TRAINING COMPLETE!")
print("="*60)
print(f"📁 Model saved as: garbage_bin_predictor.keras")
print(f"📁 Config saved as: model_config.pkl")
print(f"📊 Training samples: {len(X_train)}")
print(f"📊 Validation MAE: {val_mae:.3f}%")
print(f"📊 Validation RMSE: {np.sqrt(val_mse):.3f}%")
print(f"\n🔮 Model can predict fill levels for next {PREDICTION_HORIZON} hours")
print(f"📅 Trained on weeks: {TRAIN_WEEKS}")
print(f"🧪 Ready for testing on weeks 6 & 7!")
print("="*60)