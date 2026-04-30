import os
import sys
import json
import base64
import math
import hashlib
import time
from collections import OrderedDict
from datetime import datetime
from io import BytesIO
import numpy as np
from flask import Flask, render_template, request, jsonify, send_from_directory, redirect, url_for
from flask_cors import CORS
from werkzeug.utils import secure_filename
import matplotlib.pyplot as plt

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from modules.terrain_data import TerrainDataFetcher
from modules.map_renderer import MapRenderer
from modules.llm_assistant import LLMAssistant
from modules.path_planner import PathPlanner
from config import Config

class LRUCache:
    def __init__(self, max_size=100, ttl=3600):
        self.cache = OrderedDict()
        self.max_size = max_size
        self.ttl = ttl
    
    def _generate_key(self, *args, **kwargs):
        key_string = json.dumps({'args': args, 'kwargs': kwargs}, sort_keys=True, default=str)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def get(self, key):
        if key not in self.cache:
            return None
        
        item = self.cache[key]
        
        if time.time() - item['timestamp'] > self.ttl:
            del self.cache[key]
            return None
        
        self.cache.move_to_end(key)
        return item['value']
    
    def set(self, key, value):
        if key in self.cache:
            self.cache.move_to_end(key)
        else:
            if len(self.cache) >= self.max_size:
                self.cache.popitem(last=False)
        
        self.cache[key] = {
            'value': value,
            'timestamp': time.time()
        }
    
    def clear(self):
        self.cache.clear()
    
    def __len__(self):
        return len(self.cache)

app = Flask(__name__)
CORS(app)

# 确保输出和静态目录存在
os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
os.makedirs('static', exist_ok=True)
os.makedirs('templates', exist_ok=True)

# 初始化缓存
llm_cache = LRUCache(
    max_size=Config.CACHE_MAX_SIZE,
    ttl=Config.CACHE_TTL
) if Config.CACHE_ENABLED else None

print(f"[系统] 缓存状态: {'已启用' if Config.CACHE_ENABLED else '已禁用'}")
if Config.CACHE_ENABLED:
    print(f"[系统] 缓存大小: {Config.CACHE_MAX_SIZE} 项, TTL: {Config.CACHE_TTL} 秒")

# 初始化模块
fetcher = TerrainDataFetcher()
renderer = MapRenderer()
assistant = LLMAssistant()
path_planner = PathPlanner()

def pil_to_base64(img):
    """将PIL图像转换为base64字符串"""
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str

def calculate_scale(bounds, image_width):
    """计算比例尺"""
    lat_center = (bounds['min_lat'] + bounds['max_lat']) / 2
    lng_range = bounds['max_lng'] - bounds['min_lng']
    
    # 计算经度方向的实际距离（公里）
    km_per_degree_lng = 111.32 * math.cos(math.radians(lat_center))
    total_km = lng_range * km_per_degree_lng
    
    # 计算每像素代表的公里数
    km_per_pixel = total_km / image_width
    
    # 计算合适的比例尺刻度
    scale_km = 1
    while km_per_pixel * 100 > scale_km:
        scale_km *= 2
    
    scale_pixels = int(scale_km / km_per_pixel)
    
    return {
        'scale_km': scale_km,
        'scale_pixels': scale_pixels,
        'km_per_pixel': km_per_pixel
    }

@app.route('/')
def index():
    """主页 - 输入界面"""
    return render_template('index.html')

@app.route('/result/<task_id>')
def result(task_id):
    """结果页面"""
    return render_template('result.html', task_id=task_id)

@app.route('/api/generate', methods=['POST'])
def generate_map():
    """生成地图API"""
    try:
        data = request.json
        
        lat = float(data.get('lat'))
        lng = float(data.get('lng'))
        radius = float(data.get('radius'))
        zoom = int(data.get('zoom', 12))
        source = data.get('source', 'google')
        use_llm = data.get('use_llm', True)
        
        print(f"收到请求: 纬度={lat}, 经度={lng}, 半径={radius}km, 缩放={zoom}")
        
        # 生成任务ID
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        task_id = f"task_{timestamp}"
        
        # 步骤1: 获取地形地图
        print("[步骤1] 获取地形地图...")
        try:
            terrain_image, bounds = fetcher.fetch_terrain_map(
                lat, lng, radius, zoom, source
            )
            print(f"地形地图获取成功，尺寸: {terrain_image.size}")
        except Exception as e:
            print(f"获取真实地形失败: {e}，使用模拟数据")
            bounds = fetcher.calculate_bounds(lat, lng, radius)
            terrain_image = fetcher.generate_simulated_terrain(lat, lng, bounds, zoom)
        
        # 步骤2: 获取高程数据
        print("[步骤2] 获取高程数据...")
        try:
            elevation_grid = fetcher.generate_elevation_grid(bounds, grid_size=50)
            print(f"高程数据获取成功，形状: {elevation_grid.shape}")
            print(f"海拔范围: {elevation_grid.min():.2f}m - {elevation_grid.max():.2f}m")
        except Exception as e:
            print(f"获取高程数据失败: {e}，使用模拟数据")
            elevation_grid = fetcher.generate_simulated_elevation(bounds, grid_size=50)
        
        # 步骤3: 渲染地图
        print("[步骤3] 渲染地图...")
        
        # 生成带比例尺的地图
        scale_info = calculate_scale(bounds, terrain_image.size[0])
        
        # 保存原始地形图像
        terrain_image_path = os.path.join(Config.OUTPUT_DIR, f"{task_id}_terrain.png")
        terrain_image.save(terrain_image_path)
        
        # 渲染高程地图
        elevation_map_path = os.path.join(Config.OUTPUT_DIR, f"{task_id}_elevation.png")
        fig, ax = renderer.render_terrain_from_elevation(
            elevation_grid, bounds,
            output_path=elevation_map_path,
            show=False
        )
        plt.close(fig)
        
        # 渲染组合地图
        combined_map_path = os.path.join(Config.OUTPUT_DIR, f"{task_id}_combined.png")
        fig, axes = renderer.render_combined_map(
            terrain_image, elevation_grid, bounds,
            output_path=combined_map_path,
            show=False
        )
        plt.close(fig)
        
        # 步骤4: AI地形分析
        terrain_analysis = ""
        if use_llm:
            print("[步骤4] AI地形分析...")
            try:
                terrain_analysis = assistant.analyze_terrain(
                    elevation_grid, bounds, radius
                )
                print("AI分析完成")
            except Exception as e:
                print(f"AI分析失败: {e}")
                terrain_analysis = "AI分析暂时不可用，请配置OpenAI API密钥以启用此功能。"
        
        # 准备响应数据
        result_data = {
            'task_id': task_id,
            'center': {'lat': lat, 'lng': lng},
            'radius': radius,
            'bounds': bounds,
            'elevation_stats': {
                'min': float(elevation_grid.min()),
                'max': float(elevation_grid.max()),
                'mean': float(elevation_grid.mean()),
                'range': float(elevation_grid.max() - elevation_grid.min())
            },
            'scale': scale_info,
            'terrain_analysis': terrain_analysis,
            'images': {
                'terrain': f'/output/{task_id}_terrain.png',
                'elevation': f'/output/{task_id}_elevation.png',
                'combined': f'/output/{task_id}_combined.png'
            }
        }
        
        # 保存结果到JSON文件
        result_json_path = os.path.join(Config.OUTPUT_DIR, f"{task_id}_result.json")
        with open(result_json_path, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, ensure_ascii=False, indent=2)
        
        return jsonify({
            'success': True,
            'task_id': task_id,
            'message': '地图生成成功',
            'redirect_url': f'/result/{task_id}'
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': f'生成地图时出错: {str(e)}'
        }), 500

@app.route('/api/result/<task_id>')
def get_result(task_id):
    """获取任务结果"""
    try:
        result_json_path = os.path.join(Config.OUTPUT_DIR, f"{task_id}_result.json")
        if os.path.exists(result_json_path):
            with open(result_json_path, 'r', encoding='utf-8') as f:
                result_data = json.load(f)
            return jsonify(result_data)
        else:
            return jsonify({
                'success': False,
                'message': '任务不存在'
            }), 404
    except Exception as e:
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/output/<filename>')
def serve_output(filename):
    """提供输出文件"""
    return send_from_directory(Config.OUTPUT_DIR, filename)

@app.route('/api/cities')
def get_cities():
    """获取预设城市列表"""
    cities = [
        {'name': '北京', 'lat': 39.9042, 'lng': 116.4074, 'terrain': '华北平原'},
        {'name': '上海', 'lat': 31.2304, 'lng': 121.4737, 'terrain': '长江三角洲'},
        {'name': '广州', 'lat': 23.1291, 'lng': 113.2644, 'terrain': '珠江三角洲'},
        {'name': '深圳', 'lat': 22.5431, 'lng': 114.0579, 'terrain': '沿海平原'},
        {'name': '杭州', 'lat': 30.2741, 'lng': 120.1551, 'terrain': '长江三角洲'},
        {'name': '成都', 'lat': 30.5728, 'lng': 104.0668, 'terrain': '四川盆地'},
        {'name': '西安', 'lat': 34.3416, 'lng': 108.9398, 'terrain': '黄土高原'},
        {'name': '武汉', 'lat': 30.5928, 'lng': 114.3055, 'terrain': '江汉平原'},
        {'name': '拉萨', 'lat': 29.6548, 'lng': 91.1453, 'terrain': '青藏高原'},
        {'name': '重庆', 'lat': 29.4316, 'lng': 106.9123, 'terrain': '川东丘陵'},
    ]
    return jsonify(cities)

@app.route('/api/query', methods=['POST'])
def query_geography():
    """地理信息查询"""
    try:
        data = request.json
        question = data.get('question', '')
        context = data.get('context', '')
        task_id = data.get('task_id', '')
        
        if not question:
            return jsonify({
                'success': False,
                'message': '请输入问题'
            })
        
        if task_id:
            result_data = _load_result_data(task_id)
            if result_data:
                enhanced_context = assistant.generate_context_summary(result_data)
                if context:
                    context = enhanced_context + "\n\n" + context
                else:
                    context = enhanced_context
        
        answer = assistant.query_geographic_info(question, context)
        
        return jsonify({
            'success': True,
            'answer': answer
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/analyze/drone-landing', methods=['POST'])
def analyze_drone_landing():
    """无人机起降点分析"""
    try:
        data = request.json
        task_id = data.get('task_id', '')
        
        if not task_id:
            return jsonify({
                'success': False,
                'message': '请提供任务ID'
            })
        
        result_data = _load_result_data(task_id)
        if not result_data:
            return jsonify({
                'success': False,
                'message': '任务不存在或数据已过期'
            })
        
        bounds = result_data.get('bounds', {})
        radius = result_data.get('radius', 5)
        
        terrain_image = None
        terrain_image_path = os.path.join(Config.OUTPUT_DIR, f"{task_id}_terrain.png")
        if os.path.exists(terrain_image_path):
            terrain_image = terrain_image_path
        
        if not bounds:
            lat = result_data.get('center', {}).get('lat', 0)
            lng = result_data.get('center', {}).get('lng', 0)
            bounds = fetcher.calculate_bounds(lat, lng, radius)
        
        elevation_grid = fetcher.generate_simulated_elevation(bounds, grid_size=50)
        
        analysis = assistant.analyze_drone_landing_sites(
            elevation_grid, bounds, radius, terrain_image
        )
        
        return jsonify({
            'success': True,
            'analysis': analysis
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/analyze/construction', methods=['POST'])
def analyze_construction():
    """建筑选址分析"""
    try:
        data = request.json
        task_id = data.get('task_id', '')
        construction_type = data.get('construction_type', 'general')
        
        if not task_id:
            return jsonify({
                'success': False,
                'message': '请提供任务ID'
            })
        
        result_data = _load_result_data(task_id)
        if not result_data:
            return jsonify({
                'success': False,
                'message': '任务不存在或数据已过期'
            })
        
        radius = result_data.get('radius', 5)
        bounds = result_data.get('bounds', {})
        
        if not bounds:
            lat = result_data.get('center', {}).get('lat', 0)
            lng = result_data.get('center', {}).get('lng', 0)
            bounds = fetcher.calculate_bounds(lat, lng, radius)
        
        elevation_grid = fetcher.generate_simulated_elevation(bounds, grid_size=50)
        
        analysis = assistant.analyze_construction_suitability(
            elevation_grid, bounds, radius, construction_type
        )
        
        return jsonify({
            'success': True,
            'analysis': analysis
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/analyze/image', methods=['POST'])
def analyze_terrain_image():
    """多模态地形图像分析"""
    try:
        if 'image' in request.files:
            image_file = request.files['image']
            if image_file.filename == '':
                return jsonify({
                    'success': False,
                    'message': '未选择图像文件'
                })
            
            from PIL import Image
            image = Image.open(image_file.stream)
            
            question = request.form.get('question', '')
            context = request.form.get('context', '')
            
            analysis = assistant.analyze_terrain_image(image, question, context)
            
            return jsonify({
                'success': True,
                'analysis': analysis
            })
        
        else:
            data = request.json
            image_base64 = data.get('image', '')
            question = data.get('question', '')
            context = data.get('context', '')
            task_id = data.get('task_id', '')
            
            if task_id:
                terrain_image_path = os.path.join(Config.OUTPUT_DIR, f"{task_id}_terrain.png")
                if os.path.exists(terrain_image_path):
                    analysis = assistant.analyze_terrain_image(
                        terrain_image_path, question, context
                    )
                    return jsonify({
                        'success': True,
                        'analysis': analysis
                    })
            
            if not image_base64:
                return jsonify({
                    'success': False,
                    'message': '请提供图像数据或任务ID'
                })
            
            analysis = assistant.analyze_terrain_image(image_base64, question, context)
            
            return jsonify({
                'success': True,
                'analysis': analysis
            })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/path/plan', methods=['POST'])
def plan_path():
    """路径规划API"""
    try:
        data = request.json
        task_id = data.get('task_id', '')
        start_lat = float(data.get('start_lat', 0))
        start_lng = float(data.get('start_lng', 0))
        end_lat = float(data.get('end_lat', 0))
        end_lng = float(data.get('end_lng', 0))
        
        if not task_id:
            return jsonify({
                'success': False,
                'message': '请提供任务ID'
            })
        
        result_data = _load_result_data(task_id)
        if not result_data:
            return jsonify({
                'success': False,
                'message': '任务不存在或数据已过期'
            })
        
        bounds = result_data.get('bounds', {})
        radius = result_data.get('radius', 5)
        
        if not bounds:
            lat = result_data.get('center', {}).get('lat', 0)
            lng = result_data.get('center', {}).get('lng', 0)
            bounds = fetcher.calculate_bounds(lat, lng, radius)
        
        min_lat, max_lat = bounds['min_lat'], bounds['max_lat']
        min_lng, max_lng = bounds['min_lng'], bounds['max_lng']
        
        if not (min_lat <= start_lat <= max_lat and min_lat <= end_lat <= max_lat and
                min_lng <= start_lng <= max_lng and min_lng <= end_lng <= max_lng):
            return jsonify({
                'success': False,
                'message': '起点或终点坐标超出当前分析区域范围'
            })
        
        elevation_grid = fetcher.generate_simulated_elevation(bounds, grid_size=100)
        
        path_result = path_planner.plan_path(
            elevation_grid, bounds,
            start_lat, start_lng,
            end_lat, end_lng
        )
        
        if path_result['success']:
            path_image_path = os.path.join(Config.OUTPUT_DIR, f"{task_id}_path.png")
            renderer.render_path_map(
                elevation_grid, bounds, path_result,
                output_path=path_image_path, show=False
            )
            
            path_result['path_image_url'] = f"/output/{task_id}_path.png"
        
        return jsonify(path_result)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/path/analyze', methods=['POST'])
def analyze_path():
    """使用大模型分析路径"""
    try:
        data = request.json
        task_id = data.get('task_id', '')
        path_result = data.get('path_result', None)
        
        if not path_result or not path_result.get('success'):
            return jsonify({
                'success': False,
                'message': '无效的路径规划结果'
            })
        
        if not Config.is_llm_available():
            return jsonify({
                'success': False,
                'message': 'LLM API未配置，请先配置LLM API密钥'
            })
        
        prompt = path_planner.generate_path_analysis_prompt(path_result)
        
        if not prompt:
            return jsonify({
                'success': False,
                'message': '无法生成分析提示词'
            })
        
        cache_key = None
        if llm_cache:
            cache_key = llm_cache._generate_key('path_analysis', path_result.get('stats', {}))
            cached_result = llm_cache.get(cache_key)
            if cached_result:
                return jsonify({
                    'success': True,
                    'analysis': cached_result,
                    'cached': True
                })
        
        analysis = assistant.ask_question(prompt, None)
        
        if llm_cache and cache_key:
            llm_cache.set(cache_key, analysis)
        
        return jsonify({
            'success': True,
            'analysis': analysis,
            'cached': False
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

def _load_result_data(task_id):
    """加载任务结果数据"""
    result_json_path = os.path.join(Config.OUTPUT_DIR, f"{task_id}_result.json")
    if os.path.exists(result_json_path):
        with open(result_json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

def _get_point_elevation_info(elevation_grid, bounds, lat, lng):
    """获取指定点的高程和坡度信息"""
    rows, cols = elevation_grid.shape
    min_lat, max_lat = bounds['min_lat'], bounds['max_lat']
    min_lng, max_lng = bounds['min_lng'], bounds['max_lng']
    
    row = int(rows * (lat - min_lat) / (max_lat - min_lat))
    col = int(cols * (lng - min_lng) / (max_lng - min_lng))
    
    row = max(0, min(rows - 1, row))
    col = max(0, min(cols - 1, col))
    
    elevation = elevation_grid[row, col]
    
    grad_y, grad_x = np.gradient(elevation_grid)
    slopes = np.sqrt(grad_x**2 + grad_y**2)
    slope = slopes[row, col]
    
    window_size = 3
    row_min = max(0, row - window_size)
    row_max = min(rows, row + window_size + 1)
    col_min = max(0, col - window_size)
    col_max = min(cols, col + window_size + 1)
    
    local_elevations = elevation_grid[row_min:row_max, col_min:col_max]
    local_slopes = slopes[row_min:row_max, col_min:col_max]
    
    return {
        'elevation': float(elevation),
        'slope': float(slope),
        'local_min_elev': float(local_elevations.min()),
        'local_max_elev': float(local_elevations.max()),
        'local_avg_elev': float(local_elevations.mean()),
        'local_avg_slope': float(local_slopes.mean()),
        'local_max_slope': float(local_slopes.max()),
        'grid_row': row,
        'grid_col': col
    }

@app.route('/api/analyze/drone-landing-point', methods=['POST'])
def analyze_drone_landing_point():
    """无人机起降点定点分析"""
    try:
        data = request.json
        task_id = data.get('task_id', '')
        lat = float(data.get('lat', 0))
        lng = float(data.get('lng', 0))
        
        if not task_id:
            return jsonify({
                'success': False,
                'message': '请提供任务ID'
            })
        
        result_data = _load_result_data(task_id)
        if not result_data:
            return jsonify({
                'success': False,
                'message': '任务不存在或数据已过期'
            })
        
        bounds = result_data.get('bounds', {})
        radius = result_data.get('radius', 5)
        
        if not bounds:
            center_lat = result_data.get('center', {}).get('lat', 0)
            center_lng = result_data.get('center', {}).get('lng', 0)
            bounds = fetcher.calculate_bounds(center_lat, center_lng, radius)
        
        min_lat, max_lat = bounds['min_lat'], bounds['max_lat']
        min_lng, max_lng = bounds['min_lng'], bounds['max_lng']
        
        if not (min_lat <= lat <= max_lat and min_lng <= lng <= max_lng):
            return jsonify({
                'success': False,
                'message': '选择的点超出当前分析区域范围'
            })
        
        elevation_grid = fetcher.generate_simulated_elevation(bounds, grid_size=100)
        
        point_info = _get_point_elevation_info(elevation_grid, bounds, lat, lng)
        
        terrain_image_path = os.path.join(Config.OUTPUT_DIR, f"{task_id}_terrain.png")
        terrain_image = terrain_image_path if os.path.exists(terrain_image_path) else None
        
        analysis = assistant.analyze_drone_landing_point(
            elevation_grid, bounds, radius, lat, lng, point_info, terrain_image
        )
        
        return jsonify({
            'success': True,
            'analysis': analysis,
            'point_info': point_info
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/analyze/construction-point', methods=['POST'])
def analyze_construction_point():
    """建筑选址定点分析"""
    try:
        data = request.json
        task_id = data.get('task_id', '')
        lat = float(data.get('lat', 0))
        lng = float(data.get('lng', 0))
        construction_type = data.get('construction_type', 'general')
        
        if not task_id:
            return jsonify({
                'success': False,
                'message': '请提供任务ID'
            })
        
        result_data = _load_result_data(task_id)
        if not result_data:
            return jsonify({
                'success': False,
                'message': '任务不存在或数据已过期'
            })
        
        bounds = result_data.get('bounds', {})
        radius = result_data.get('radius', 5)
        
        if not bounds:
            center_lat = result_data.get('center', {}).get('lat', 0)
            center_lng = result_data.get('center', {}).get('lng', 0)
            bounds = fetcher.calculate_bounds(center_lat, center_lng, radius)
        
        min_lat, max_lat = bounds['min_lat'], bounds['max_lat']
        min_lng, max_lng = bounds['min_lng'], bounds['max_lng']
        
        if not (min_lat <= lat <= max_lat and min_lng <= lng <= max_lng):
            return jsonify({
                'success': False,
                'message': '选择的点超出当前分析区域范围'
            })
        
        elevation_grid = fetcher.generate_simulated_elevation(bounds, grid_size=100)
        
        point_info = _get_point_elevation_info(elevation_grid, bounds, lat, lng)
        
        analysis = assistant.analyze_construction_point(
            elevation_grid, bounds, radius, lat, lng, point_info, construction_type
        )
        
        return jsonify({
            'success': True,
            'analysis': analysis,
            'point_info': point_info
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/analyze/comprehensive', methods=['POST'])
def analyze_comprehensive():
    """综合分析：无人机起降 + 建筑选址（全区域）"""
    try:
        data = request.json
        task_id = data.get('task_id', '')
        
        if not task_id:
            return jsonify({
                'success': False,
                'message': '请提供任务ID'
            })
        
        result_data = _load_result_data(task_id)
        if not result_data:
            return jsonify({
                'success': False,
                'message': '任务不存在或数据已过期'
            })
        
        bounds = result_data.get('bounds', {})
        radius = result_data.get('radius', 5)
        
        if not bounds:
            lat = result_data.get('center', {}).get('lat', 0)
            lng = result_data.get('center', {}).get('lng', 0)
            bounds = fetcher.calculate_bounds(lat, lng, radius)
        
        elevation_grid = fetcher.generate_simulated_elevation(bounds, grid_size=50)
        
        terrain_image_path = os.path.join(Config.OUTPUT_DIR, f"{task_id}_terrain.png")
        terrain_image = terrain_image_path if os.path.exists(terrain_image_path) else None
        
        drone_analysis = assistant.analyze_drone_landing_sites(
            elevation_grid, bounds, radius, terrain_image
        )
        
        construction_analysis = assistant.analyze_construction_suitability(
            elevation_grid, bounds, radius, 'general'
        )
        
        comprehensive_analysis = f"""
{'='*60}
            综合分析报告（全区域）
{'='*60}

【一、无人机起降区域分析】
{drone_analysis}

{'='*60}

【二、建筑选址区域分析】
{construction_analysis}

{'='*60}
                    综合评估与建议
{'='*60}

本报告综合了无人机起降分析和建筑选址分析的结果。

【区域特点总结】
1. 地形特性：该区域的海拔范围、坡度分布、地形起伏程度
   决定了其在无人机起降和建筑建设方面的适用性。

2. 用途建议：
   - 适合无人机起降的区域通常具有较低的坡度和平坦的地形
   - 适合建筑建设的区域需要考虑地基承载力、排水条件等因素

【综合考量要点】
1. 地形兼容性：某些区域可能同时适合无人机起降和特定类型建筑
2. 功能分区：建议根据具体需求进行功能分区规划
3. 基础设施：评估交通、水电等基础设施的可达性

【最终建议】
- 如需在该区域进行综合开发，建议进行详细的工程勘察
- 考虑无人机起降点与建筑区域的安全距离
- 评估当地法规和环保要求

{'='*60}
【数据来源说明】
本报告基于地形高程数据生成，结合了无人机起降和建筑选址的双重评估。
{'='*60}
"""
        
        return jsonify({
            'success': True,
            'analysis': comprehensive_analysis,
            'drone_analysis': drone_analysis,
            'construction_analysis': construction_analysis
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/analyze/comprehensive-point', methods=['POST'])
def analyze_comprehensive_point():
    """综合分析：无人机起降 + 建筑选址（定点分析）"""
    try:
        data = request.json
        task_id = data.get('task_id', '')
        lat = float(data.get('lat', 0))
        lng = float(data.get('lng', 0))
        construction_type = data.get('construction_type', 'general')
        
        if not task_id:
            return jsonify({
                'success': False,
                'message': '请提供任务ID'
            })
        
        result_data = _load_result_data(task_id)
        if not result_data:
            return jsonify({
                'success': False,
                'message': '任务不存在或数据已过期'
            })
        
        bounds = result_data.get('bounds', {})
        radius = result_data.get('radius', 5)
        
        if not bounds:
            center_lat = result_data.get('center', {}).get('lat', 0)
            center_lng = result_data.get('center', {}).get('lng', 0)
            bounds = fetcher.calculate_bounds(center_lat, center_lng, radius)
        
        min_lat, max_lat = bounds['min_lat'], bounds['max_lat']
        min_lng, max_lng = bounds['min_lng'], bounds['max_lng']
        
        if not (min_lat <= lat <= max_lat and min_lng <= lng <= max_lng):
            return jsonify({
                'success': False,
                'message': '选择的点超出当前分析区域范围'
            })
        
        elevation_grid = fetcher.generate_simulated_elevation(bounds, grid_size=100)
        
        point_info = _get_point_elevation_info(elevation_grid, bounds, lat, lng)
        
        terrain_image_path = os.path.join(Config.OUTPUT_DIR, f"{task_id}_terrain.png")
        terrain_image = terrain_image_path if os.path.exists(terrain_image_path) else None
        
        drone_analysis = assistant.analyze_drone_landing_point(
            elevation_grid, bounds, radius, lat, lng, point_info, terrain_image
        )
        
        construction_analysis = assistant.analyze_construction_point(
            elevation_grid, bounds, radius, lat, lng, point_info, construction_type
        )
        
        construction_types = {
            'general': '一般建筑',
            'residential': '住宅建筑',
            'commercial': '商业建筑',
            'industrial': '工业建筑',
            'infrastructure': '基础设施',
            'agricultural': '农业设施'
        }
        type_name = construction_types.get(construction_type, '一般建筑')
        
        comprehensive_analysis = f"""
{'='*60}
            综合分析报告（定点分析）
{'='*60}

【选点位置】
纬度: {lat:.6f}°N
经度: {lng:.6f}°E
建筑类型: {type_name}

【选点地形数据】
海拔高度: {point_info['elevation']:.1f} 米
该点坡度: {point_info['slope']:.4f}

{'='*60}

【一、无人机起降定点分析】
{drone_analysis}

{'='*60}

【二、建筑选址定点分析】
{construction_analysis}

{'='*60}
                    综合评估与建议
{'='*60}

【选点适用性综合评估】

基于无人机起降分析和建筑选址分析的结果，对该选点进行综合评估：

1. 地形条件分析
   - 海拔: {point_info['elevation']:.1f} 米
   - 坡度: {point_info['slope']:.4f}
   - 局部平均坡度: {point_info['local_avg_slope']:.4f}

2. 无人机起降适用性
   - 该点的坡度和海拔决定了其无人机起降的适用性
   - 需要考虑周围障碍物、风速等环境因素

3. 建筑建设适用性
   - 针对{type_name}类型的建筑，需要评估地基条件
   - 坡度对建设成本的影响需要专业勘察

4. 综合兼容性评估
   - 如果该点同时用于无人机起降和建筑建设，需要考虑：
     * 安全距离要求
     * 功能分区规划
     * 噪音和隐私影响

5. 建议事项
   - 进行详细的工程地质勘察
   - 评估当地无人机飞行管制规定
   - 确认建筑许可和土地使用规划
   - 考虑周边基础设施条件

{'='*60}
【数据来源说明】
本报告基于选点的地形高程数据生成，结合了无人机起降和建筑选址的双重评估。
{'='*60}
"""
        
        return jsonify({
            'success': True,
            'analysis': comprehensive_analysis,
            'point_info': point_info,
            'drone_analysis': drone_analysis,
            'construction_analysis': construction_analysis
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/config/status', methods=['GET'])
def get_config_status():
    """获取配置状态"""
    try:
        llm_available = Config.is_llm_available()
        google_available = bool(Config.GOOGLE_MAPS_API_KEY)
        baidu_available = bool(Config.BAIDU_MAPS_API_KEY)
        
        llm_config = Config.get_llm_config()
        
        return jsonify({
            'success': True,
            'config': {
                'llm': {
                    'available': llm_available,
                    'provider': llm_config.get('provider', 'unknown'),
                    'model': llm_config.get('model', 'unknown')
                },
                'maps': {
                    'google': google_available,
                    'baidu': baidu_available
                }
            }
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

if __name__ == '__main__':
    print("=" * 60)
    print("地形地图生成器 - Web服务")
    print("=" * 60)
    print(f"输出目录: {os.path.abspath(Config.OUTPUT_DIR)}")
    print(f"服务地址: http://localhost:7000")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=7000)
