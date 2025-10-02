import pandas as pd
import geopandas
from shapely.geometry import Point
from geocube.api.core import make_geocube

# --- Configuration ---
# 1. Define the input file name (MUST match your CSV name)
INPUT_CSV = 'wildlife_gps_data.csv'

# 2. Define the output file name (the raster grid)
OUTPUT_RASTER = 'wildlife_movement_density.tif'

# 3. Define the raster cell size (Resolution)
# 0.001 decimal degrees is a good starting point (~111 meters near the equator).
RESOLUTION = 0.001 

# --- Step 1: Load and Prepare Data ---
try:
    df = pd.read_csv(INPUT_CSV)
    print(f"Successfully loaded {len(df)} records from {INPUT_CSV}")
except FileNotFoundError:
    print(f"Error: The file '{INPUT_CSV}' was not found. Please check the file name and path.")
    exit()

# Add a simple 'count' column. Each GPS point counts as 1 for density aggregation.
df['count'] = 1 

# --- Step 2: Convert to GeoDataFrame ---
# Create 'geometry' objects from the coordinates
geometry = [Point(xy) for xy in zip(df['longitude'], df['latitude'])]

# Create a GeoDataFrame, setting the standard GPS Coordinate Reference System (CRS)
gdf = geopandas.GeoDataFrame(
    df, 
    geometry=geometry, 
    crs='EPSG:4326' 
)

print("Data converted to GeoDataFrame with CRS: EPSG:4326")

# --- Step 3: Rasterization (Vector to Raster) ---
print(f"Starting rasterization with resolution: {RESOLUTION} degrees...")

# 'make_geocube' creates the raster grid.
geo_grid = make_geocube(
    vector_data=gdf,
    measurements=['count'], # Rasterize the 'count' column
    # Use '-RESOLUTION' for y-axis to ensure correct orientation
    resolution=(RESOLUTION, -RESOLUTION), 
    fill=0, # Fill cells with no points with 0
    method='count' # Aggregation: count the points in each cell
)

# --- Step 4: Export the Raster ---
# Export the resulting grid to a GeoTIFF file.
try:
    geo_grid.rio.to_raster(OUTPUT_RASTER)
    print(f"\n--- SUCCESS ---")
    print(f"Raster grid successfully saved to: {OUTPUT_RASTER}")
    print(f"Raster dimensions (lat, lon): {geo_grid['count'].shape}")
    print("This GeoTIFF file is now ready for use in subsequent ML models.")
except Exception as e:
    print(f"An error occurred during file export: {e}")