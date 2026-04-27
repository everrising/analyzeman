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
        tile_servers = ['mt1', 'mt2', 'mt3']
        for server in tile_servers:
            try:
                url = f"https://{server}.google.com/vt/lyrs=t&x={xtile}&y={ytile}&z={zoom}"
                headers = {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
                }
                response = requests.get(url, headers=headers, timeout=10)
                if response.status_code == 200:
                    return Image.open(BytesIO(response.content))
            except Exception as e:
                print(f"谷歌瓦片获取失败 (服务器 {server}): {e}")
                continue
        
        return None
    
    def get_baidu_terrain_tile(self, xtile, ytile, zoom):
        if not self.baidu_maps_key:
            print("警告: 百度地图API密钥未配置，尝试使用公开瓦片服务器")
        
        try:
            url = f"http://api.map.baidu.com/customimage/tile?&x={xtile}&y={ytile}&z={zoom}"
            if self.baidu_maps_key:
                url += f"&ak={self.baidu_maps_key}"
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            if response.status_code == 200:
                return Image.open(BytesIO(response.content))
        except Exception as e:
            print(f"百度瓦片获取失败: {e}")
        
        return None
    
    def generate_simulated_terrain(self, center_lat, center_lng, bounds, zoom):
        print("\n[提示] 无法获取真实地形数据，使用模拟数据模式...")
        print("[提示] 请配置地图API密钥以获取真实地形数据\n")
        
        np.random.seed(int(abs(center_lat * center_lng * 1000)) % (2**32))
        
        grid_size = 256
        terrain_data = np.zeros((grid_size, grid_size, 3), dtype=np.uint8)
        
        lat_range = bounds['max_lat'] - bounds['min_lat']
        lng_range = bounds['max_lng'] - bounds['min_lng']
        
        center_lat_normalized = (center_lat + 90) / 180
        center_lng_normalized = (center_lng + 180) / 360
        
        base_elevation = int((center_lat_normalized + center_lng_normalized) * 100)
        
        for y in range(grid_size):
            for x in range(grid_size):
                noise1 = np.sin(x * 0.1 + center_lat) * 50
                noise2 = np.cos(y * 0.1 + center_lng) * 50
                noise3 = np.sin((x + y) * 0.05) * 30
                
                elevation = base_elevation + noise1 + noise2 + noise3
                
                if elevation < 0:
                    r, g, b = 0, 0, int(139 + elevation * 2)
                elif elevation < 50:
                    r, g, b = 34, 139, 34
                elif elevation < 100:
                    r, g, b = 124, 185, 124
                elif elevation < 200:
                    r, g, b = 139, 69, 19
                elif elevation < 300:
                    r, g, b = 160, 82, 45
                elif elevation < 400:
                    r, g, b = 192, 192, 192
                else:
                    r, g, b = 255, 250, 250
                
                terrain_data[y, x] = [
                    max(0, min(255, int(r))),
                    max(0, min(255, int(g))),
                    max(0, min(255, int(b)))
                ]
        
        simulated_image = Image.fromarray(terrain_data, 'RGB')
        return simulated_image
    
    def generate_simulated_elevation(self, bounds, grid_size=50):
        print("\n[提示] 使用模拟高程数据...")
        
        center_lat = (bounds['min_lat'] + bounds['max_lat']) / 2
        center_lng = (bounds['min_lng'] + bounds['max_lng']) / 2
        
        np.random.seed(int(abs(center_lat * center_lng * 1000)) % (2**32))
        
        lats = np.linspace(bounds['min_lat'], bounds['max_lat'], grid_size)
        lngs = np.linspace(bounds['min_lng'], bounds['max_lng'], grid_size)
        
        elevation_grid = np.zeros((grid_size, grid_size))
        
        base_elevation = 50 + np.random.rand() * 100
        
        for i, lat in enumerate(lats):
            for j, lng in enumerate(lngs):
                noise1 = np.sin((lat - bounds['min_lat']) * 0.5) * 80
                noise2 = np.cos((lng - bounds['min_lng']) * 0.5) * 80
                noise3 = np.random.randn() * 20
                
                elevation = base_elevation + noise1 + noise2 + noise3
                elevation_grid[i, j] = max(-50, min(800, elevation))
        
        return elevation_grid
    
    def fetch_terrain_map(self, center_lat, center_lng, radius_km, zoom=Config.DEFAULT_ZOOM, source=Config.DEFAULT_MAP_SOURCE):
        bounds = self.calculate_bounds(center_lat, center_lng, radius_km)
        
        min_x, min_y = self.latlng_to_tile(bounds['min_lat'], bounds['min_lng'], zoom)
        max_x, max_y = self.latlng_to_tile(bounds['max_lat'], bounds['max_lng'], zoom)
        
        if min_y > max_y:
            min_y, max_y = max_y, min_y
        
        print(f"瓦片范围: x={min_x}到{max_x}, y={min_y}到{max_y}")
        print(f"需要获取的瓦片数量: {(max_x - min_x + 1) * (max_y - min_y + 1)}")
        
        tiles = []
        successful_tiles = 0
        total_tiles = 0
        
        for x in range(min_x, max_x + 1):
            row = []
            for y in range(min_y, max_y + 1):
                total_tiles += 1
                try:
                    if source == 'google':
                        tile = self.get_google_terrain_tile(x, y, zoom)
                    elif source == 'baidu':
                        tile = self.get_baidu_terrain_tile(x, y, zoom)
                    else:
                        raise ValueError(f"不支持的地图源: {source}")
                    
                    if tile:
                        row.append(tile)
                        successful_tiles += 1
                        print(f"成功获取瓦片: x={x}, y={y} ({successful_tiles}/{total_tiles})")
                    else:
                        print(f"警告: 无法获取瓦片 x={x}, y={y}")
                except Exception as e:
                    print(f"获取瓦片时出错 x={x}, y={y}: {e}")
            
            if row:
                tiles.append(row)
        
        print(f"\n瓦片获取统计: 成功 {successful_tiles}/{total_tiles}")
        
        if not tiles or successful_tiles < total_tiles * 0.5:
            print("\n警告: 无法获取足够的真实地形数据")
            print("切换到模拟数据模式...")
            simulated_image = self.generate_simulated_terrain(center_lat, center_lng, bounds, zoom)
            return simulated_image, bounds
        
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
        try:
            url = f"https://maps.googleapis.com/maps/api/elevation/json?locations={lat},{lng}&key={self.google_maps_key}"
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data['status'] == 'OK' and data['results']:
                    return data['results'][0]['elevation']
        except Exception as e:
            print(f"获取谷歌高程数据失败: {e}")
        return None
    
    def _fetch_baidu_elevation(self, lat, lng):
        try:
            url = f"http://api.map.baidu.com/geoconv/v1/?coords={lng},{lat}&from=1&to=5&ak={self.baidu_maps_key}"
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data['status'] == 0 and data['result']:
                    bd_lat = data['result'][0]['y']
                    bd_lng = data['result'][0]['x']
                    elevation_url = f"http://api.map.baidu.com/elevation/?locations={bd_lat},{bd_lng}&ak={self.baidu_maps_key}"
                    elevation_response = requests.get(elevation_url, timeout=10)
                    if elevation_response.status_code == 200:
                        elevation_data = elevation_response.json()
                        if elevation_data['status'] == 0 and elevation_data['result']:
                            return elevation_data['result'][0]['elevation']
        except Exception as e:
            print(f"获取百度高程数据失败: {e}")
        return None
    
    def generate_elevation_grid(self, bounds, grid_size=50):
        lats = np.linspace(bounds['min_lat'], bounds['max_lat'], grid_size)
        lngs = np.linspace(bounds['min_lng'], bounds['max_lng'], grid_size)
        
        has_api_key = self.google_maps_key or self.baidu_maps_key
        
        if not has_api_key:
            return self.generate_simulated_elevation(bounds, grid_size)
        
        elevation_grid = []
        successful_points = 0
        total_points = 0
        
        for i, lat in enumerate(lats):
            row = []
            for j, lng in enumerate(lngs):
                total_points += 1
                try:
                    elevation = self.fetch_elevation_data(lat, lng)
                    if elevation is not None:
                        row.append(elevation)
                        successful_points += 1
                    else:
                        row.append(0)
                except Exception as e:
                    print(f"获取高程数据失败 ({lat}, {lng}): {e}")
                    row.append(0)
            
            elevation_grid.append(row)
            
            if (i + 1) % 10 == 0:
                print(f"高程数据获取进度: {i + 1}/{grid_size} 行")
        
        print(f"\n高程数据获取统计: 成功 {successful_points}/{total_points}")
        
        if successful_points < total_points * 0.5:
            print("\n警告: 无法获取足够的真实高程数据")
            print("切换到模拟高程数据模式...")
            return self.generate_simulated_elevation(bounds, grid_size)
        
        return np.array(elevation_grid)
