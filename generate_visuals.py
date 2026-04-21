import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
import folium
import os

print("="*40)
print("Generating Exploratory Data Visuals...")
print("="*40)

# 1. Create the output folder
os.makedirs("paper_visuals", exist_ok=True)

# 2. Load the Datasets
print("Loading data...")
csv_path = 'bangalore-wards-2019-3-OnlyWeekdays-HourlyAggregate.csv' 
json_path = 'bangalore_wards.json'        

df = pd.read_csv(csv_path)
gdf = gpd.read_file(json_path)

# Ensure IDs match for merging later
gdf['MOVEMENT_ID'] = gdf['MOVEMENT_ID'].astype(int)

# ==========================================
# 3. HOURLY TRAFFIC TREND (Line Chart)
# ==========================================
print("Generating Hourly Trend Chart...")
hourly_avg = df.groupby('hod')['mean_travel_time'].mean().reset_index()

plt.figure(figsize=(10, 5))
sns.lineplot(data=hourly_avg, x='hod', y='mean_travel_time', marker="o", color="#d62728", linewidth=2)
plt.title("Average Travel Time Across the Day", fontsize=14)
plt.xlabel("Hour of the Day (0-23)", fontsize=12)
plt.ylabel("Average Travel Time (seconds)", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.6)
plt.xticks(range(0, 24))
plt.tight_layout()
plt.savefig("paper_visuals/hourly_traffic_trend.png", dpi=300)
plt.close()

# ==========================================
# 4. DISTANCE VS TIME (Scatter Plot)
# ==========================================
# We will use a random sample of 10,000 rows to prevent the scatter plot from becoming a solid block of color
print("Generating Distance vs Time Scatter Plot...")
sample_df = df.sample(n=10000, random_state=42) if len(df) > 10000 else df

plt.figure(figsize=(8, 6))
sns.scatterplot(data=sample_df, x='standard_deviation_travel_time', y='mean_travel_time', alpha=0.3, color="#1f77b4", s=15)
plt.title("Travel Time Variance (Sampled)", fontsize=14)
plt.xlabel("Standard Deviation of Travel Time", fontsize=12)
plt.ylabel("Mean Travel Time (seconds)", fontsize=12)
plt.tight_layout()
plt.savefig("paper_visuals/time_variance_scatter.png", dpi=300)
plt.close()

# ==========================================
# 5. GEOSPATIAL CONGESTION HEATMAP
# ==========================================
print("Generating Interactive Folium Map...")
# Calculate the average travel time originating from each specific ward
ward_congestion = df.groupby('sourceid')['mean_travel_time'].mean().reset_index()
ward_congestion.rename(columns={'sourceid': 'MOVEMENT_ID'}, inplace=True)

# Merge the traffic data with the GeoJSON polygons
merged_gdf = gdf.merge(ward_congestion, on='MOVEMENT_ID')

# Create a base map centered on Bangalore
# Coordinates: Latitude 12.9716, Longitude 77.5946
m = folium.Map(location=[12.9716, 77.5946], zoom_start=11, tiles="CartoDB positron")

# Add the choropleth (color-coded regions)
folium.Choropleth(
    geo_data=merged_gdf,
    name='Traffic Congestion',
    data=merged_gdf,
    columns=['MOVEMENT_ID', 'mean_travel_time'],
    key_on='feature.properties.MOVEMENT_ID',
    fill_color='YlOrRd', # Yellow to Orange to Red
    fill_opacity=0.7,
    line_opacity=0.2,
    legend_name='Average Travel Time (seconds)'
).add_to(m)

# Save the map as an interactive HTML file
m.save("paper_visuals/bangalore_congestion_map.html")

print("Success! Check the 'paper_visuals' folder.")