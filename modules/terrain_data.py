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
    
    def _get_terrain_type_by_location(self, lat, lng):
        """
        根据经纬度判断大致的地形类型
        返回基础海拔和地形特征描述
        """
        
        # 中国主要城市的地形特征
        city_terrain = {
            # 长江三角洲地区（上海、苏州、杭州等）- 低海拔平原
            'shanghai': {'lat_range': (30.5, 32.0), 'lng_range': (120.5, 122.5), 
                        'base_elev': 4, 'elev_range': (-5, 20), 'terrain': 'delta'},
            # 华北平原（北京、天津、石家庄等）
            'beijing': {'lat_range': (38.5, 41.0), 'lng_range': (115.5, 117.5),
                       'base_elev': 40, 'elev_range': (10, 100), 'terrain': 'plain'},
            # 四川盆地（成都、重庆等）
            'chengdu': {'lat_range': (29.0, 31.5), 'lng_range': (103.0, 106.5),
                       'base_elev': 500, 'elev_range': (300, 700), 'terrain': 'basin'},
            # 珠江三角洲（广州、深圳、珠海等）
            'guangzhou': {'lat_range': (22.0, 23.5), 'lng_range': (112.8, 114.5),
                         'base_elev': 10, 'elev_range': (-2, 50), 'terrain': 'delta'},
            # 青藏高原（拉萨、西宁等）
            'lhasa': {'lat_range': (29.0, 36.0), 'lng_range': (85.0, 103.0),
                     'base_elev': 4000, 'elev_range': (3000, 5000), 'terrain': 'plateau'},
            # 黄土高原（西安、太原等）
            'xian': {'lat_range': (33.0, 38.0), 'lng_range': (107.0, 113.0),
                    'base_elev': 800, 'elev_range': (400, 1500), 'terrain': 'loess_plateau'},
            # 长江中下游平原（武汉、南京、合肥等）
            'wuhan': {'lat_range': (29.5, 34.0), 'lng_range': (114.0, 119.5),
                     'base_elev': 30, 'elev_range': (10, 80), 'terrain': 'plain'},
        }
        
        # 检查是否匹配特定城市
        for city, data in city_terrain.items():
            if (data['lat_range'][0] <= lat <= data['lat_range'][1] and
                data['lng_range'][0] <= lng <= data['lng_range'][1]):
                return {
                    'base_elevation': data['base_elev'],
                    'min_elevation': data['elev_range'][0],
                    'max_elevation': data['elev_range'][1],
                    'terrain_type': data['terrain'],
                    'city': city
                }
        
        # 通用地形判断（基于经纬度）
        # 大致估算：中国东部沿海地区海拔低，西部内陆海拔高
        
        # 经度小于110°E 可能是西部，海拔较高
        # 经度大于115°E 可能是东部沿海，海拔较低
        
        if lng < 105:
            # 西部高海拔地区
            return {
                'base_elevation': 1500,
                'min_elevation': 500,
                'max_elevation': 3000,
                'terrain_type': 'highland',
                'city': 'western_china'
            }
        elif lng < 115:
            # 中部地区
            return {
                'base_elevation': 200,
                'min_elevation': 50,
                'max_elevation': 500,
                'terrain_type': 'hills',
                'city': 'central_china'
            }
        else:
            # 东部沿海地区
            return {
                'base_elevation': 20,
                'min_elevation': -10,
                'max_elevation': 100,
                'terrain_type': 'coastal_plain',
                'city': 'eastern_china'
            }
    
    def _generate_perlin_noise(self, grid_size, seed, scale=10.0, octaves=6):
        """
        生成高分辨率Perlin风格的噪声用于模拟地形
        使用更多八度和细节来减少方块感
        """
        np.random.seed(seed)
        
        noise = np.zeros((grid_size, grid_size))
        
        for octave in range(octaves):
            freq = 2 ** octave
            amplitude = 1.0 / (freq ** 0.7)
            
            x = np.linspace(0, scale * freq, grid_size)
            y = np.linspace(0, scale * freq, grid_size)
            xx, yy = np.meshgrid(x, y)
            
            phase1 = np.random.rand() * 100
            phase2 = np.random.rand() * 100
            phase3 = np.random.rand() * 100
            
            octave_noise = (
                np.sin(xx * 0.5 + phase1) * 
                np.cos(yy * 0.5 + phase2) * amplitude * 0.5 +
                np.sin(xx * 1.2 + phase3) * 
                np.sin(yy * 0.8 + phase1) * amplitude * 0.3 +
                np.cos(xx * 0.3 + phase2) * 
                np.sin(yy * 1.5 + phase3) * amplitude * 0.2
            )
            
            noise += octave_noise
        
        noise = (noise - noise.mean()) / (noise.std() + 1e-6)
        
        return noise
    
    def _upsample_grid(self, grid, target_size):
        """
        使用双三次插值上采样网格，消除方块感
        """
        from scipy.ndimage import zoom
        
        scale_factor = target_size / grid.shape[0]
        
        upsampled = zoom(grid, scale_factor, order=3)
        
        return upsampled
    
    def _elevation_to_color(self, elevation):
        """
        根据海拔高度返回对应的RGB颜色
        """
        if elevation < -50:
            # 深水
            return (0, 0, 100)
        elif elevation < -10:
            # 中等深度水域
            return (0, 0, 140)
        elif elevation < 0:
            # 浅水/近岸
            return (0, 50, 200)
        elif elevation < 5:
            # 海岸线/潮汐带
            return (210, 180, 140)  # 沙色
        elif elevation < 20:
            # 低地平原（如上海）
            return (34, 139, 34)  # 深绿色
        elif elevation < 50:
            # 平原
            return (50, 160, 50)
        elif elevation < 100:
            # 低丘陵
            return (107, 142, 35)  # 橄榄绿
        elif elevation < 200:
            # 丘陵
            return (139, 69, 19)  # 棕色
        elif elevation < 500:
            # 低山
            return (160, 82, 45)  # 红棕色
        elif elevation < 1000:
            # 中山
            return (128, 128, 128)  # 灰色
        elif elevation < 2000:
            # 高山
            return (169, 169, 169)  # 深灰色
        elif elevation < 3500:
            # 更高山
            return (200, 200, 200)  # 浅灰色
        else:
            # 雪峰
            return (255, 250, 250)  # 白色
    
    def generate_simulated_terrain(self, center_lat, center_lng, bounds, zoom):
        print("\n[提示] 无法获取真实地形数据，使用模拟数据模式...")
        print("[提示] 请配置地图API密钥以获取真实地形数据\n")
        
        terrain_info = self._get_terrain_type_by_location(center_lat, center_lng)
        print(f"[模拟地形] 检测到的地形类型: {terrain_info['terrain_type']}")
        print(f"[模拟地形] 基础海拔: {terrain_info['base_elevation']} 米")
        print(f"[模拟地形] 海拔范围: {terrain_info['min_elevation']} - {terrain_info['max_elevation']} 米\n")
        
        seed = int(abs(center_lat * center_lng * 1000)) % (2**32)
        np.random.seed(seed)
        
        high_res_size = 1024
        low_res_size = 256
        
        base_elev = terrain_info['base_elevation']
        min_elev = terrain_info['min_elevation']
        max_elev = terrain_info['max_elevation']
        elev_range = max_elev - min_elev
        
        low_res_elevation = np.zeros((low_res_size, low_res_size))
        
        noise = self._generate_perlin_noise(low_res_size, seed, scale=20.0, octaves=6)
        
        for y in range(low_res_size):
            for x in range(low_res_size):
                noise_val = noise[y, x]
                elevation = base_elev + noise_val * (elev_range / 2.5)
                elevation += np.random.randn() * 0.5
                low_res_elevation[y, x] = elevation
        
        high_res_elevation = self._upsample_grid(low_res_elevation, high_res_size)
        
        terrain_data = np.zeros((high_res_size, high_res_size, 3), dtype=np.uint8)
        
        for y in range(high_res_size):
            for x in range(high_res_size):
                elevation = high_res_elevation[y, x]
                elevation = max(min_elev - 10, min(max_elev + 50, elevation))
                r, g, b = self._elevation_to_color_smooth(elevation, min_elev, max_elev)
                terrain_data[y, x] = [r, g, b]
        
        simulated_image = Image.fromarray(terrain_data, 'RGB')
        return simulated_image
    
    def _elevation_to_color_smooth(self, elevation, min_elev, max_elev):
        """
        平滑颜色插值，避免方块感
        """
        color_stops = [
            (-100, (0, 0, 64)),
            (-50, (0, 0, 100)),
            (-20, (0, 0, 139)),
            (-10, (0, 30, 180)),
            (-5, (0, 60, 200)),
            (0, (0, 100, 220)),
            (2, (210, 180, 140)),
            (5, (194, 178, 128)),
            (10, (160, 200, 140)),
            (20, (120, 180, 100)),
            (30, (100, 160, 80)),
            (50, (80, 140, 60)),
            (100, (140, 120, 60)),
            (150, (160, 110, 50)),
            (200, (180, 100, 40)),
            (300, (160, 80, 30)),
            (400, (140, 70, 25)),
            (500, (120, 100, 90)),
            (700, (150, 130, 120)),
            (1000, (180, 170, 160)),
            (1500, (200, 190, 180)),
            (2000, (220, 215, 210)),
            (2500, (240, 235, 230)),
            (3000, (250, 248, 245)),
            (3500, (255, 253, 252)),
            (5000, (255, 255, 255)),
        ]
        
        elevations = np.array([c[0] for c in color_stops])
        colors = np.array([c[1] for c in color_stops])
        
        if elevation <= elevations[0]:
            return tuple(colors[0])
        if elevation >= elevations[-1]:
            return tuple(colors[-1])
        
        idx = np.searchsorted(elevations, elevation) - 1
        
        e0, e1 = elevations[idx], elevations[idx + 1]
        c0, c1 = colors[idx], colors[idx + 1]
        
        t = (elevation - e0) / (e1 - e0 + 1e-6)
        t = np.clip(t, 0, 1)
        
        r = int(c0[0] + (c1[0] - c0[0]) * t)
        g = int(c0[1] + (c1[1] - c0[1]) * t)
        b = int(c0[2] + (c1[2] - c0[2]) * t)
        
        return (r, g, b)
    
    def generate_simulated_elevation(self, bounds, grid_size=150):
        print("\n[提示] 使用模拟高程数据...")
        
        center_lat = (bounds['min_lat'] + bounds['max_lat']) / 2
        center_lng = (bounds['min_lng'] + bounds['max_lng']) / 2
        
        terrain_info = self._get_terrain_type_by_location(center_lat, center_lng)
        print(f"[模拟高程] 地形类型: {terrain_info['terrain_type']}")
        print(f"[模拟高程] 基础海拔: {terrain_info['base_elevation']} 米")
        print(f"[模拟高程] 海拔范围: {terrain_info['min_elevation']} - {terrain_info['max_elevation']} 米")
        
        seed = int(abs(center_lat * center_lng * 1000)) % (2**32)
        np.random.seed(seed)
        
        base_elev = terrain_info['base_elevation']
        min_elev = terrain_info['min_elevation']
        max_elev = terrain_info['max_elevation']
        elev_range = max_elev - min_elev
        
        high_res_size = max(grid_size, 200)
        low_res_size = grid_size
        
        low_res_elevation = np.zeros((low_res_size, low_res_size))
        
        noise = self._generate_perlin_noise(low_res_size, seed, scale=12.0, octaves=6)
        
        for i in range(low_res_size):
            for j in range(low_res_size):
                noise_val = noise[i, j]
                
                elevation = base_elev + noise_val * (elev_range / 2)
                
                elevation += np.random.randn() * 1
                
                elevation = max(min_elev - 5, min(max_elev + 20, elevation))
                
                low_res_elevation[i, j] = elevation
        
        elevation_grid = self._upsample_grid(low_res_elevation, high_res_size)
        
        print(f"[模拟高程] 生成的海拔统计:")
        print(f"  最低: {elevation_grid.min():.2f} 米")
        print(f"  最高: {elevation_grid.max():.2f} 米")
        print(f"  平均: {elevation_grid.mean():.2f} 米")
        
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
