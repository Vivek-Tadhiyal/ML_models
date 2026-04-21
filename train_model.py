import pandas as pd
import numpy as np
import geopandas as gpd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# 1. OPTIMIZED DISTANCE FUNCTION (Haversine)
# ==========================================
def haversine_vectorized(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in kilometers
    
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    
    a = np.sin(dphi/2)**2 + \
        np.cos(phi1) * np.cos(phi2) * np.sin(dlambda/2)**2
    
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    
    return R * c

# ==========================================
# 2. LOAD & PREPROCESS
# ==========================================
print("Loading datasets...")
csv_path = 'bangalore-wards-2019-3-OnlyWeekdays-HourlyAggregate.csv' 
json_path = 'bangalore_wards.json'        

traffic_df = pd.read_csv(csv_path)
zones_gdf = gpd.read_file(json_path)

# Prepare Location Data & Fix CRS Warning
print("Mapping Zones (with flat projection)...")
zones_gdf['MOVEMENT_ID'] = zones_gdf['MOVEMENT_ID'].astype(int)

# FIX 1: Temporarily project to a flat map (EPSG:3857) to find the true centroid, 
# then project back to Lat/Lon to prevent the geometry warning.
zones_gdf['centroid'] = zones_gdf.to_crs(epsg=3857).geometry.centroid.to_crs(zones_gdf.crs)

zones_gdf['lat'] = zones_gdf['centroid'].y
zones_gdf['lon'] = zones_gdf['centroid'].x
location_lookup = zones_gdf[['MOVEMENT_ID', 'lat', 'lon']]

# Merge Data
df = traffic_df.merge(location_lookup, left_on='sourceid', right_on='MOVEMENT_ID').rename(columns={'lat': 'src_lat', 'lon': 'src_lon'}).drop(columns=['MOVEMENT_ID'])
df = df.merge(location_lookup, left_on='dstid', right_on='MOVEMENT_ID').rename(columns={'lat': 'dest_lat', 'lon': 'dest_lon'}).drop(columns=['MOVEMENT_ID'])

# ==========================================
# 3. FAST FEATURE ENGINEERING & DOWNSAMPLING
# ==========================================
print("Calculating distances using Vectorization...")
df['distance_km'] = haversine_vectorized(df['src_lat'], df['src_lon'], df['dest_lat'], df['dest_lon'])

# Filter essential columns
model_data = df[['src_lat', 'src_lon', 'dest_lat', 'dest_lon', 'distance_km', 'hod', 'mean_travel_time']].dropna()

# FIX 2: Downsample to 200,000 rows to prevent RAM crashes
if len(model_data) > 200000:
    print("Downsampling data to 200,000 rows to save system memory...")
    model_data = model_data.sample(n=200000, random_state=42)

# ==========================================
# 4. TRAIN RANDOM FOREST
# ==========================================
print(f"Training models on {len(model_data)} rows...")

X = model_data[['src_lat', 'src_lon', 'dest_lat', 'dest_lon', 'distance_km', 'hod']]
y = model_data['mean_travel_time']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n--- Training Random Forest ---")
# FIX 3: n_jobs=2 limits the CPU usage so it doesn't overwhelm your RAM
rf_model = RandomForestRegressor(
    n_estimators=50, 
    max_depth=15,       
    n_jobs=2,           
    random_state=42
)

rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_r2 = r2_score(y_test, rf_predictions)

print(f"Random Forest MAE: {rf_mae:.2f} seconds")
print(f"Random Forest R2: {rf_r2:.2f}")

joblib.dump(rf_model, 'traffic_model.pkl')
print("Random Forest Model Saved to 'traffic_model.pkl'")

# ==========================================
# 5. TRAIN XGBOOST CHALLENGER
# ==========================================
print("\n--- Training XGBoost Challenger Model ---")
xgb_model = XGBRegressor(
    n_estimators=100, 
    max_depth=10, 
    learning_rate=0.1, 
    n_jobs=2, # Limited to 2 cores for safety
    random_state=42
)

xgb_model.fit(X_train, y_train)
xgb_predictions = xgb_model.predict(X_test)

xgb_mae = mean_absolute_error(y_test, xgb_predictions)
xgb_r2 = r2_score(y_test, xgb_predictions)

print(f"XGBoost MAE: {xgb_mae:.2f} seconds")
print(f"XGBoost R2: {xgb_r2:.2f}")

# ==========================================
# 6. GENERATE PAPER GRAPHICS
# ==========================================
os.makedirs("paper_visuals", exist_ok=True)
print("\nGenerating High-Resolution Graphics for IEEE Paper...")

# Feature Importance Chart
features = X.columns
importances = rf_model.feature_importances_ 

plt.figure(figsize=(10, 6))
sns.barplot(x=importances, y=features, hue=features, palette="viridis", legend=False)
plt.title("Random Forest Feature Importance", fontsize=14)
plt.xlabel("Importance Score", fontsize=12)
plt.ylabel("Features", fontsize=12)
plt.tight_layout()
plt.savefig("paper_visuals/feature_importance.png", dpi=300) 
plt.close()

# Actual vs. Predicted Scatter Plot
plt.figure(figsize=(8, 8))
plt.scatter(y_test, xgb_predictions, alpha=0.1, color='#1f77b4', s=10)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title("XGBoost: Actual vs Predicted Travel Time", fontsize=14)
plt.xlabel("Actual Time (seconds)", fontsize=12)
plt.ylabel("Predicted Time (seconds)", fontsize=12)
plt.tight_layout()
plt.savefig("paper_visuals/actual_vs_predicted.png", dpi=300)
plt.close()

print("="*40)
print("Pipeline Complete! Graphics saved in 'paper_visuals' folder.")
print("="*40)