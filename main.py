import argparse
import os
import sys
from datetime import datetime
import warnings

# 抑制matplotlib警告
warnings.filterwarnings('ignore')

# 添加modules目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from modules.terrain_data import TerrainDataFetcher
from modules.map_renderer import MapRenderer
from modules.llm_assistant import LLMAssistant
from config import Config

class TerrainMapGenerator:
    def __init__(self):
        self.fetcher = TerrainDataFetcher()
        self.renderer = MapRenderer()
        self.assistant = LLMAssistant()
        
        # 确保输出目录存在
        os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
        os.makedirs(Config.TEMP_DIR, exist_ok=True)
        
        # 检查API密钥配置
        self._check_api_keys()
    
    def _check_api_keys(self):
        print("\n[系统检查] API密钥配置状态:")
        has_google_key = bool(Config.GOOGLE_MAPS_API_KEY)
        has_baidu_key = bool(Config.BAIDU_MAPS_API_KEY)
        has_openai_key = bool(Config.OPENAI_API_KEY)
        
        print(f"  - Google Maps API: {'已配置' if has_google_key else '未配置'}")
        print(f"  - Baidu Maps API: {'已配置' if has_baidu_key else '未配置'}")
        print(f"  - OpenAI API: {'已配置' if has_openai_key else '未配置'}")
        
        if not has_google_key and not has_baidu_key:
            print("\n[警告] 未配置任何地图API密钥")
            print("[提示] 程序将使用模拟数据模式运行")
            print("[提示] 请参考README.md配置API密钥以获取真实地形数据\n")
    
    def generate_map(self, center_lat, center_lng, radius_km, zoom=Config.DEFAULT_ZOOM, 
                     source=Config.DEFAULT_MAP_SOURCE, show=True, use_llm=True):
        print(f"=" * 60)
        print(f"地形地图生成器")
        print(f"=" * 60)
        print(f"中心坐标: 纬度 {center_lat}, 经度 {center_lng}")
        print(f"搜索半径: {radius_km} 公里")
        print(f"地图源: {source}")
        print(f"缩放级别: {zoom}")
        print(f"=" * 60)
        
        # 生成时间戳用于文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 初始化返回值
        terrain_image_path = None
        image_map_path = None
        elevation_map_path = None
        combined_map_path = None
        bounds = None
        elevation_grid = None
        
        try:
            # 步骤1: 获取地形地图
            print("\n[步骤1] 获取地形地图...")
            try:
                terrain_image, bounds = self.fetcher.fetch_terrain_map(
                    center_lat, center_lng, radius_km, zoom, source
                )
                print(f"成功获取地形地图，图像尺寸: {terrain_image.size}")
                print(f"地理边界: 纬度 {bounds['min_lat']:.4f} - {bounds['max_lat']:.4f}")
                print(f"         经度 {bounds['min_lng']:.4f} - {bounds['max_lng']:.4f}")
                
                # 保存原始地形图像
                terrain_image_path = os.path.join(Config.OUTPUT_DIR, f"terrain_map_{timestamp}.png")
                terrain_image.save(terrain_image_path)
                print(f"原始地形图像已保存到: {terrain_image_path}")
            except Exception as e:
                print(f"获取真实地形地图失败: {e}")
                print("尝试使用模拟数据...")
                # 使用模拟数据
                bounds = self.fetcher.calculate_bounds(center_lat, center_lng, radius_km)
                terrain_image = self.fetcher.generate_simulated_terrain(
                    center_lat, center_lng, bounds, zoom
                )
                terrain_image_path = os.path.join(Config.OUTPUT_DIR, f"simulated_terrain_map_{timestamp}.png")
                terrain_image.save(terrain_image_path)
                print(f"模拟地形图像已保存到: {terrain_image_path}")
            
            # 步骤2: 获取高程数据
            print("\n[步骤2] 获取高程数据...")
            try:
                elevation_grid = self.fetcher.generate_elevation_grid(bounds, grid_size=30)
                print(f"成功获取高程数据，网格大小: {elevation_grid.shape}")
                print(f"最低海拔: {elevation_grid.min():.2f} 米")
                print(f"最高海拔: {elevation_grid.max():.2f} 米")
                print(f"平均海拔: {elevation_grid.mean():.2f} 米")
            except Exception as e:
                print(f"获取高程数据时出错: {e}")
                print("使用模拟高程数据...")
                elevation_grid = self.fetcher.generate_simulated_elevation(bounds, grid_size=30)
            
            # 步骤3: 渲染地图
            print("\n[步骤3] 渲染地图...")
            
            # 渲染基于图像的地形地图
            try:
                image_map_path = os.path.join(Config.OUTPUT_DIR, f"image_based_map_{timestamp}.png")
                self.renderer.render_terrain_from_image(
                    terrain_image, bounds, 
                    output_path=image_map_path,
                    show=show,
                    add_elevation_info=True
                )
                print(f"图像渲染地图已保存到: {image_map_path}")
            except Exception as e:
                print(f"渲染图像地图时出错: {e}")
            
            # 如果有高程数据，渲染基于高程的地形地图
            if elevation_grid is not None:
                try:
                    elevation_map_path = os.path.join(Config.OUTPUT_DIR, f"elevation_based_map_{timestamp}.png")
                    self.renderer.render_terrain_from_elevation(
                        elevation_grid, bounds,
                        output_path=elevation_map_path,
                        show=show
                    )
                    print(f"高程渲染地图已保存到: {elevation_map_path}")
                    
                    # 渲染组合地图
                    try:
                        combined_map_path = os.path.join(Config.OUTPUT_DIR, f"combined_map_{timestamp}.png")
                        self.renderer.render_combined_map(
                            terrain_image, elevation_grid, bounds,
                            output_path=combined_map_path,
                            show=show
                        )
                        print(f"组合地图已保存到: {combined_map_path}")
                    except Exception as e:
                        print(f"渲染组合地图时出错: {e}")
                except Exception as e:
                    print(f"渲染高程地图时出错: {e}")
            
            # 步骤4: AI地形分析（如果可用）
            if use_llm and elevation_grid is not None:
                print("\n[步骤4] AI地形分析...")
                try:
                    terrain_analysis = self.assistant.analyze_terrain(
                        elevation_grid, bounds, radius_km
                    )
                    print("\n地形分析结果:")
                    print("-" * 60)
                    print(terrain_analysis)
                    print("-" * 60)
                    
                    # 保存分析结果到文本文件
                    analysis_path = os.path.join(Config.OUTPUT_DIR, f"terrain_analysis_{timestamp}.txt")
                    with open(analysis_path, 'w', encoding='utf-8') as f:
                        f.write(f"地形分析报告\n")
                        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                        f.write(f"中心坐标: 纬度 {center_lat}, 经度 {center_lng}\n")
                        f.write(f"搜索半径: {radius_km} 公里\n")
                        f.write(f"地图源: {source}\n")
                        f.write(f"缩放级别: {zoom}\n")
                        f.write("=" * 60 + "\n\n")
                        f.write(terrain_analysis)
                    print(f"地形分析报告已保存到: {analysis_path}")
                except Exception as e:
                    print(f"AI地形分析失败: {e}")
                    print("继续执行，跳过AI分析...")
            
            print("\n" + "=" * 60)
            print("地图生成完成!")
            print(f"所有输出文件保存在: {os.path.abspath(Config.OUTPUT_DIR)}")
            print("=" * 60)
            
            return {
                'terrain_image_path': terrain_image_path,
                'image_map_path': image_map_path,
                'elevation_map_path': elevation_map_path,
                'combined_map_path': combined_map_path,
                'bounds': bounds,
                'elevation_grid': elevation_grid
            }
            
        except Exception as e:
            print(f"\n错误: 生成地图时出现问题 - {str(e)}")
            import traceback
            traceback.print_exc()
            
            # 即使出错也尝试返回已生成的文件
            return {
                'terrain_image_path': terrain_image_path,
                'image_map_path': image_map_path,
                'elevation_map_path': elevation_map_path,
                'combined_map_path': combined_map_path,
                'bounds': bounds,
                'elevation_grid': elevation_grid
            } if terrain_image_path else None


def main():
    parser = argparse.ArgumentParser(
        description='地形地图生成器 - 根据经纬度和半径生成详细地形图',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例用法:
  python main.py --lat 39.9042 --lng 116.4074 --radius 5
  python main.py --lat 39.9042 --lng 116.4074 --radius 10 --zoom 13 --source google
  python main.py --lat 31.2304 --lng 121.4737 --radius 15 --no-show --no-llm

配置说明:
  1. 复制 .env.example 文件为 .env
  2. 在 .env 文件中配置相应的API密钥
  3. 支持 Google Maps API 和 Baidu Maps API
  4. 支持 OpenAI API 用于AI地形分析
        '''
    )
    
    # 必需参数
    parser.add_argument('--lat', type=float, required=True, 
                        help='中心纬度 (例如: 39.9042 表示北京)')
    parser.add_argument('--lng', type=float, required=True, 
                        help='中心经度 (例如: 116.4074 表示北京)')
    parser.add_argument('--radius', type=float, required=True, 
                        help='搜索半径 (公里)')
    
    # 可选参数
    parser.add_argument('--zoom', type=int, default=Config.DEFAULT_ZOOM, 
                        help=f'地图缩放级别 (默认: {Config.DEFAULT_ZOOM})')
    parser.add_argument('--source', type=str, default=Config.DEFAULT_MAP_SOURCE,
                        choices=['google', 'baidu'],
                        help=f'地图数据源 (默认: {Config.DEFAULT_MAP_SOURCE}, 可选: google, baidu)')
    parser.add_argument('--no-show', action='store_true',
                        help='不显示地图窗口 (适合脚本模式)')
    parser.add_argument('--no-llm', action='store_true',
                        help='不使用AI地形分析')
    
    args = parser.parse_args()
    
    # 验证参数
    if args.radius <= 0:
        print("错误: 搜索半径必须大于0")
        sys.exit(1)
    
    if args.zoom < 1 or args.zoom > 20:
        print("错误: 缩放级别必须在1-20之间")
        sys.exit(1)
    
    # 创建地图生成器并执行
    generator = TerrainMapGenerator()
    result = generator.generate_map(
        center_lat=args.lat,
        center_lng=args.lng,
        radius_km=args.radius,
        zoom=args.zoom,
        source=args.source,
        show=not args.no_show,
        use_llm=not args.no_llm
    )
    
    if result:
        print("\n生成成功!")
        sys.exit(0)
    else:
        print("\n生成失败!")
        sys.exit(1)


if __name__ == '__main__':
    main()
