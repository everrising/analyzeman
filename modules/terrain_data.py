import math
import requests
import os
from config import Config
from PIL import Image
from io import BytesIO
import numpy as np

class TerrainDataFetcher:
    def __init__(self):
        self.google_maps_key = Config.GOOGLE_MAPS_API_KEY
        self.baidu_maps_key = Config.BAIDU_MAPS_API_KEY
        self.output_dir = Config.OUTPUT_DIR
        self.temp_dir = Config.TEMP_DIR
        
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.temp_dir, exist_ok=True)
    
    def latlng_to_tile(self, lat, lng, zoom):
        n = 2.0 ** zoom
        xtile = int((lng + 180.0) / 360.0 * n)
        ytile = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)
        return xtile, ytile
    
    def tile_to_latlng(self, xtile, ytile, zoom):
        n = 2.0 ** zoom
        lon_deg = xtile / n * 360.0 - 180.0
        lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * ytile / n)))
        lat_deg = math.degrees(lat_rad)
        return lat_deg, lon_deg
    
    def calculate_bounds(self, center_lat, center_lng, radius_km):
        lat_delta = radius_km / 111.0
        lng_delta = radius_km / (111.0 * math.cos(math.radians(center_lat)))
        
        return {
            'min_lat': center_lat - lat_delta,
            'max_lat': center_lat + lat_delta,
            'min_lng': center_lng - lng_delta,
            'max_lng': center_lng + lng_delta
        }
    
    def get_google_terrain_tile(self, xtile, ytile, zoom):
        if not self.google_maps_key:
            raise ValueError("Google Maps API key not configured")
        
        url = f"https://mt1.google.com/vt/lyrs=t&x={xtile}&y={ytile}&z={zoom}"
        response = requests.get(url)
        if response.status_code == 200:
            return Image.open(BytesIO(response.content))
        return None
    
    def get_baidu_terrain_tile(self, xtile, ytile, zoom):
        if not self.baidu_maps_key:
            raise ValueError("Baidu Maps API key not configured")
        
        url = f"http://api.map.baidu.com/customimage/tile?&x={xtile}&y={ytile}&z={zoom}&ak={self.baidu_maps_key}"
        response = requests.get(url)
        if response.status_code == 200:
            return Image.open(BytesIO(response.content))
        return None
    
    def fetch_terrain_map(self, center_lat, center_lng, radius_km, zoom=Config.DEFAULT_ZOOM, source=Config.DEFAULT_MAP_SOURCE):
        bounds = self.calculate_bounds(center_lat, center_lng, radius_km)
        
        min_x, min_y = self.latlng_to_tile(bounds['min_lat'], bounds['min_lng'], zoom)
        max_x, max_y = self.latlng_to_tile(bounds['max_lat'], bounds['max_lng'], zoom)
        
        tiles = []
        for x in range(min_x, max_x + 1):
            row = []
            for y in range(min_y, max_y + 1):
                if source == 'google':
                    tile = self.get_google_terrain_tile(x, y, zoom)
                elif source == 'baidu':
                    tile = self.get_baidu_terrain_tile(x, y, zoom)
                else:
                    raise ValueError(f"Unsupported map source: {source}")
                
                if tile:
                    row.append(tile)
            if row:
                tiles.append(row)
        
        if not tiles:
            raise ValueError("Failed to fetch terrain tiles")
        
        tile_width, tile_height = tiles[0][0].size
        total_width = tile_width * len(tiles[0])
        total_height = tile_height * len(tiles)
        
        merged_image = Image.new('RGB', (total_width, total_height))
        
        for y_idx, row in enumerate(tiles):
            for x_idx, tile in enumerate(row):
                merged_image.paste(tile, (x_idx * tile_width, y_idx * tile_height))
        
        return merged_image, bounds
    
    def fetch_elevation_data(self, lat, lng):
        if self.google_maps_key:
            return self._fetch_google_elevation(lat, lng)
        elif self.baidu_maps_key:
            return self._fetch_baidu_elevation(lat, lng)
        return None
    
    def _fetch_google_elevation(self, lat, lng):
        url = f"https://maps.googleapis.com/maps/api/elevation/json?locations={lat},{lng}&key={self.google_maps_key}"
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            if data['status'] == 'OK' and data['results']:
                return data['results'][0]['elevation']
        return None
    
    def _fetch_baidu_elevation(self, lat, lng):
        url = f"http://api.map.baidu.com/geoconv/v1/?coords={lng},{lat}&from=1&to=5&ak={self.baidu_maps_key}"
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            if data['status'] == 0 and data['result']:
                bd_lat = data['result'][0]['y']
                bd_lng = data['result'][0]['x']
                elevation_url = f"http://api.map.baidu.com/elevation/?locations={bd_lat},{bd_lng}&ak={self.baidu_maps_key}"
                elevation_response = requests.get(elevation_url)
                if elevation_response.status_code == 200:
                    elevation_data = elevation_response.json()
                    if elevation_data['status'] == 0 and elevation_data['result']:
                        return elevation_data['result'][0]['elevation']
        return None
    
    def generate_elevation_grid(self, bounds, grid_size=100):
        lats = np.linspace(bounds['min_lat'], bounds['max_lat'], grid_size)
        lngs = np.linspace(bounds['min_lng'], bounds['max_lng'], grid_size)
        
        elevation_grid = []
        for lat in lats:
            row = []
            for lng in lngs:
                elevation = self.fetch_elevation_data(lat, lng)
                row.append(elevation if elevation is not None else 0)
            elevation_grid.append(row)
        
        return np.array(elevation_grid)
