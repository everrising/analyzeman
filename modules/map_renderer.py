import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Rectangle
from config import Config
from PIL import Image, ImageEnhance, ImageFilter
import os
import math

class MapRenderer:
    def __init__(self):
        self.output_dir = Config.OUTPUT_DIR
        self.terrain_colors = Config.TERRAIN_COLORS
        self.elevation_levels = Config.ELEVATION_LEVELS
        
        self._init_professional_colormaps()
        self._set_matplotlib_style()
    
    def _set_matplotlib_style(self):
        plt.style.use('default')
        plt.rcParams['font.family'] = ['Microsoft YaHei', 'SimHei', 'Arial', 'sans-serif']
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.labelsize'] = 10
        plt.rcParams['axes.titlesize'] = 12
        plt.rcParams['xtick.labelsize'] = 9
        plt.rcParams['ytick.labelsize'] = 9
        plt.rcParams['figure.dpi'] = 150
        plt.rcParams['savefig.dpi'] = 300
        plt.rcParams['savefig.bbox'] = 'tight'
        plt.rcParams['savefig.pad_inches'] = 0.1
    
    def _init_professional_colormaps(self):
        terrain_colors_list = [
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
        
        elevations = np.array([c[0] for c in terrain_colors_list])
        colors = np.array([c[1] for c in terrain_colors_list]) / 255.0
        
        norm_elev = (elevations - elevations.min()) / (elevations.max() - elevations.min())
        color_tuples = list(zip(norm_elev, colors))
        
        self.terrain_cmap = LinearSegmentedColormap.from_list('professional_terrain', color_tuples)
        
        self.elevation_bounds = elevations
        self.color_list = colors
    
    def _calculate_hillshade(self, elevation, azimuth=315, altitude=45):
        """
        计算晕渲效果（Hillshading）
        模拟阳光照射地形产生的阴影效果
        """
        azimuth = 360.0 - azimuth
        
        x, y = np.gradient(elevation)
        
        slope = np.pi/2. - np.arctan(np.sqrt(x*x + y*y))
        
        aspect = np.arctan2(-x, y)
        
        azimuthrad = azimuth * np.pi / 180.
        altituderad = altitude * np.pi / 180.
        
        shaded = np.sin(altituderad) * np.sin(slope) + \
                 np.cos(altituderad) * np.cos(slope) * \
                 np.cos((azimuthrad - np.pi/2.) - aspect)
        
        return 255 * (shaded + 1) / 2
    
    def _create_contour_levels(self, min_elev, max_elev):
        """
        根据海拔范围自动选择合适的等高线间距
        """
        elev_range = max_elev - min_elev
        
        if elev_range < 50:
            interval = 5
        elif elev_range < 100:
            interval = 10
        elif elev_range < 200:
            interval = 20
        elif elev_range < 500:
            interval = 50
        elif elev_range < 1000:
            interval = 100
        elif elev_range < 2000:
            interval = 200
        else:
            interval = 500
        
        min_level = math.floor(min_elev / interval) * interval
        max_level = math.ceil(max_elev / interval) * interval
        
        levels = np.arange(min_level, max_level + interval, interval)
        
        return levels, interval
    
    def render_terrain_from_elevation(self, elevation_grid, bounds, output_path=None, show=True, 
                                        add_hillshade=True, add_contours=True, add_colorbar=True):
        """
        专业级地形渲染
        支持晕渲效果、等高线、色阶等高级功能
        使用平滑插值消除方块感
        """
        fig_width = 16
        fig_height = 14
        
        fig = plt.figure(figsize=(fig_width, fig_height), dpi=150)
        
        gs = fig.add_gridspec(1, 1)
        ax = fig.add_subplot(gs[0, 0])
        
        min_elev = elevation_grid.min()
        max_elev = elevation_grid.max()
        
        if add_hillshade:
            hillshade = self._calculate_hillshade(elevation_grid)
            
            hillshade_cmap = plt.cm.gray
            ax.imshow(
                hillshade,
                cmap=hillshade_cmap,
                extent=[
                    bounds['min_lng'],
                    bounds['max_lng'],
                    bounds['min_lat'],
                    bounds['max_lat']
                ],
                origin='lower',
                alpha=0.35,
                interpolation='lanczos'
            )
        
        im = ax.imshow(
            elevation_grid,
            cmap=self.terrain_cmap,
            extent=[
                bounds['min_lng'],
                bounds['max_lng'],
                bounds['min_lat'],
                bounds['max_lat']
            ],
            origin='lower',
            vmin=min_elev,
            vmax=max_elev,
            alpha=0.8 if add_hillshade else 1.0,
            interpolation='lanczos'
        )
        
        if add_contours:
            levels, interval = self._create_contour_levels(min_elev, max_elev)
            
            if len(levels) > 1:
                x = np.linspace(bounds['min_lng'], bounds['max_lng'], elevation_grid.shape[1])
                y = np.linspace(bounds['min_lat'], bounds['max_lat'], elevation_grid.shape[0])
                X, Y = np.meshgrid(x, y)
                
                contour = ax.contour(
                    X, Y, elevation_grid,
                    levels=levels,
                    colors=['#333333'],
                    linewidths=[0.3],
                    alpha=0.5,
                    zorder=3
                )
                
                if len(levels) > 5:
                    label_levels = levels[::len(levels)//5]
                else:
                    label_levels = levels
                
                try:
                    ax.clabel(
                        contour,
                        levels=label_levels,
                        inline=True,
                        fontsize=7,
                        fmt='%d',
                        colors=['#000000'],
                        zorder=4
                    )
                except:
                    pass
        
        ax.set_xlabel('经度 (°E)', fontsize=10, fontweight='medium')
        ax.set_ylabel('纬度 (°N)', fontsize=10, fontweight='medium')
        
        ax.set_title(
            '高程渲染地形图\n'
            f'海拔范围: {min_elev:.1f}m ~ {max_elev:.1f}m',
            fontsize=12,
            fontweight='bold',
            pad=15
        )
        
        ax.set_aspect('equal', adjustable='box')
        
        ax.tick_params(axis='both', which='major', labelsize=8)
        ax.ticklabel_format(useOffset=False, style='plain')
        
        if add_colorbar:
            cbar = plt.colorbar(
                im, 
                ax=ax,
                orientation='vertical',
                fraction=0.045,
                pad=0.04
            )
            cbar.set_label('海拔高度 (m)', fontsize=10, fontweight='medium')
            cbar.ax.tick_params(labelsize=8)
        
        info_text = (
            f"区域范围:\n"
            f"纬度: {bounds['min_lat']:.4f}° ~ {bounds['max_lat']:.4f}°\n"
            f"经度: {bounds['min_lng']:.4f}° ~ {bounds['max_lng']:.4f}°\n"
            f"平均海拔: {elevation_grid.mean():.1f}m\n"
            f"海拔差: {max_elev - min_elev:.1f}m"
        )
        
        props = dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='#cccccc')
        ax.text(
            0.02, 0.98, info_text,
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment='top',
            bbox=props,
            zorder=10
        )
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(
                output_path,
                dpi=300,
                bbox_inches='tight',
                facecolor='white',
                edgecolor='none',
                pad_inches=0.1
            )
            print(f"高程渲染地图已保存到: {output_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
        
        return fig, ax
    
    def _enhance_terrain_image(self, image):
        """
        增强地形图像质量
        提升对比度、锐化等
        """
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.15)
        
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(1.2)
        
        enhancer = ImageEnhance.Color(image)
        image = enhancer.enhance(1.1)
        
        return image
    
    def render_terrain_from_image(self, terrain_image, bounds, output_path=None, show=True, add_elevation_info=True):
        """
        渲染基于图像的地形地图
        """
        terrain_image = self._enhance_terrain_image(terrain_image)
        
        if add_elevation_info:
            fig = plt.figure(figsize=(16, 10))
            gs = fig.add_gridspec(1, 5)
            
            ax1 = fig.add_subplot(gs[0, 0:4])
            ax2 = fig.add_subplot(gs[0, 4])
        else:
            fig, ax1 = plt.subplots(figsize=(12, 10))
        
        ax1.imshow(terrain_image)
        ax1.set_title(
            '地形卫星图\n'
            f'范围: {bounds["min_lat"]:.4f}°N ~ {bounds["max_lat"]:.4f}°N, '
            f'{bounds["min_lng"]:.4f}°E ~ {bounds["max_lng"]:.4f}°E',
            fontsize=12,
            fontweight='bold',
            pad=15
        )
        ax1.axis('off')
        
        if add_elevation_info:
            ax2.set_title('海拔图例', fontsize=10, fontweight='bold', pad=10)
            ax2.axis('off')
            
            legend_items = [
                ('深水', '< -50m', (0, 0, 64)),
                ('中水', '-50~-20m', (0, 0, 100)),
                ('浅水', '-20~0m', (0, 30, 180)),
                ('海岸线', '0~5m', (210, 180, 140)),
                ('低平原', '5~20m', (160, 200, 140)),
                ('平原', '20~50m', (120, 180, 100)),
                ('高平原', '50~100m', (80, 140, 60)),
                ('低丘陵', '100~200m', (180, 100, 40)),
                ('丘陵', '200~500m', (140, 70, 25)),
                ('低山', '500~1000m', (150, 130, 120)),
                ('中山', '1000~2000m', (200, 190, 180)),
                ('高山', '2000~3500m', (240, 235, 230)),
                ('雪峰', '> 3500m', (255, 255, 255)),
            ]
            
            y_pos = 0.95
            for name, elev_range, color in legend_items:
                color_norm = tuple(c / 255 for c in color)
                
                rect = Rectangle((0.1, y_pos - 0.06), 0.15, 0.045, color=color_norm, ec='#333333', lw=0.5)
                ax2.add_patch(rect)
                
                ax2.text(
                    0.28, y_pos - 0.035,
                    f"{name}\n{elev_range}",
                    fontsize=7,
                    verticalalignment='center',
                    linespacing=1.2
                )
                
                y_pos -= 0.072
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(
                output_path,
                dpi=300,
                bbox_inches='tight',
                facecolor='white'
            )
            print(f"图像渲染地图已保存到: {output_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
        
        return fig, (ax1, ax2) if add_elevation_info else ax1
    
    def render_combined_map(self, terrain_image, elevation_grid, bounds, output_path=None, show=True):
        """
        渲染组合地图（对比视图）
        使用平滑插值消除方块感
        """
        terrain_image = self._enhance_terrain_image(terrain_image)
        
        fig = plt.figure(figsize=(20, 10), dpi=150)
        
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.15)
        
        ax1 = fig.add_subplot(gs[0, 0])
        
        ax1.imshow(terrain_image, interpolation='lanczos')
        ax1.set_title(
            '地形卫星图',
            fontsize=13,
            fontweight='bold',
            pad=10
        )
        ax1.axis('off')
        
        ax2 = fig.add_subplot(gs[0, 1])
        
        min_elev = elevation_grid.min()
        max_elev = elevation_grid.max()
        
        hillshade = self._calculate_hillshade(elevation_grid)
        ax2.imshow(
            hillshade,
            cmap=plt.cm.gray,
            extent=[
                bounds['min_lng'],
                bounds['max_lng'],
                bounds['min_lat'],
                bounds['max_lat']
            ],
            origin='lower',
            alpha=0.35,
            interpolation='lanczos'
        )
        
        im = ax2.imshow(
            elevation_grid,
            cmap=self.terrain_cmap,
            extent=[
                bounds['min_lng'],
                bounds['max_lng'],
                bounds['min_lat'],
                bounds['max_lat']
            ],
            origin='lower',
            vmin=min_elev,
            vmax=max_elev,
            alpha=0.8,
            interpolation='lanczos'
        )
        
        ax2.set_title(
            f'高程渲染图 (海拔: {min_elev:.1f}~{max_elev:.1f}m)',
            fontsize=12,
            fontweight='bold',
            pad=10
        )
        ax2.set_xlabel('经度', fontsize=9)
        ax2.set_ylabel('纬度', fontsize=9)
        ax2.tick_params(labelsize=7)
        
        cbar = plt.colorbar(im, ax=ax2, fraction=0.045, pad=0.04)
        cbar.set_label('海拔 (m)', fontsize=9)
        cbar.ax.tick_params(labelsize=7)
        
        fig.suptitle(
            f'地形对比分析 - 坐标: ({bounds["min_lat"] + (bounds["max_lat"]-bounds["min_lat"])/2:.4f}°N, '
            f'{bounds["min_lng"] + (bounds["max_lng"]-bounds["min_lng"])/2:.4f}°E)',
            fontsize=14,
            fontweight='bold',
            y=1.02
        )
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(
                output_path,
                dpi=300,
                bbox_inches='tight',
                facecolor='white'
            )
            print(f"组合对比地图已保存到: {output_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
        
        return fig, (ax1, ax2)
    
    def save_map(self, image, filename):
        output_path = os.path.join(self.output_dir, filename)
        
        if isinstance(image, Image.Image):
            image.save(output_path)
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image)
            pil_image.save(output_path)
        
        print(f"地图已保存到: {output_path}")
        return output_path
    
    def render_path_map(self, elevation_grid, bounds, path_result, output_path=None, show=True):
        """
        渲染带有路径的地形地图
        路径用高亮线段显示，起点和终点用特殊标记
        """
        fig_width = 16
        fig_height = 14
        
        fig = plt.figure(figsize=(fig_width, fig_height), dpi=150)
        gs = fig.add_gridspec(1, 1)
        ax = fig.add_subplot(gs[0, 0])
        
        min_elev = elevation_grid.min()
        max_elev = elevation_grid.max()
        
        hillshade = self._calculate_hillshade(elevation_grid)
        hillshade_cmap = plt.cm.gray
        ax.imshow(
            hillshade,
            cmap=hillshade_cmap,
            extent=[
                bounds['min_lng'],
                bounds['max_lng'],
                bounds['min_lat'],
                bounds['max_lat']
            ],
            origin='lower',
            alpha=0.35,
            interpolation='lanczos'
        )
        
        im = ax.imshow(
            elevation_grid,
            cmap=self.terrain_cmap,
            extent=[
                bounds['min_lng'],
                bounds['max_lng'],
                bounds['min_lat'],
                bounds['max_lat']
            ],
            origin='lower',
            vmin=min_elev,
            vmax=max_elev,
            alpha=0.8,
            interpolation='lanczos'
        )
        
        levels, interval = self._create_contour_levels(min_elev, max_elev)
        if len(levels) > 1:
            x = np.linspace(bounds['min_lng'], bounds['max_lng'], elevation_grid.shape[1])
            y = np.linspace(bounds['min_lat'], bounds['max_lat'], elevation_grid.shape[0])
            X, Y = np.meshgrid(x, y)
            
            contour = ax.contour(
                X, Y, elevation_grid,
                levels=levels,
                colors=['#333333'],
                linewidths=[0.3],
                alpha=0.5,
                zorder=3
            )
            
            if len(levels) > 5:
                label_levels = levels[::len(levels)//5]
            else:
                label_levels = levels
            
            try:
                ax.clabel(
                    contour,
                    levels=label_levels,
                    inline=True,
                    fontsize=7,
                    fmt='%d',
                    colors=['#000000'],
                    zorder=4
                )
            except:
                pass
        
        if path_result and path_result['success']:
            path = path_result['path']
            stats = path_result['stats']
            start = path_result['start']
            end = path_result['end']
            
            path_lngs = [p['lng'] for p in path]
            path_lats = [p['lat'] for p in path]
            
            ax.plot(
                path_lngs, path_lats,
                color='#FF6B6B',
                linewidth=4,
                linestyle='-',
                alpha=0.8,
                zorder=10,
                label='规划路径'
            )
            
            ax.plot(
                path_lngs, path_lats,
                color='#FFFFFF',
                linewidth=2,
                linestyle='-',
                alpha=0.9,
                zorder=11
            )
            
            ax.scatter(
                start['lng'], start['lat'],
                color='#4CAF50',
                s=200,
                marker='o',
                zorder=15,
                edgecolor='#FFFFFF',
                linewidth=3,
                label='起点'
            )
            
            ax.text(
                start['lng'], start['lat'],
                '  起点',
                fontsize=12,
                fontweight='bold',
                color='#2E7D32',
                ha='left',
                va='center',
                zorder=16
            )
            
            ax.scatter(
                end['lng'], end['lat'],
                color='#F44336',
                s=200,
                marker='s',
                zorder=15,
                edgecolor='#FFFFFF',
                linewidth=3,
                label='终点'
            )
            
            ax.text(
                end['lng'], end['lat'],
                '  终点',
                fontsize=12,
                fontweight='bold',
                color='#C62828',
                ha='left',
                va='center',
                zorder=16
            )
        
        ax.set_xlabel('经度 (°E)', fontsize=10, fontweight='medium')
        ax.set_ylabel('纬度 (°N)', fontsize=10, fontweight='medium')
        
        if path_result and path_result['success']:
            stats = path_result['stats']
            ax.set_title(
                '路径规划地形图\n'
                f'距离: {stats["total_distance_km"]:.2f}km | '
                f'爬升: {stats["total_climb"]:.0f}m | '
                f'难度: {stats["difficulty"]}',
                fontsize=12,
                fontweight='bold',
                pad=15
            )
        else:
            ax.set_title(
                '路径规划地形图',
                fontsize=12,
                fontweight='bold',
                pad=15
            )
        
        ax.set_aspect('equal', adjustable='box')
        ax.tick_params(axis='both', which='major', labelsize=8)
        ax.ticklabel_format(useOffset=False, style='plain')
        
        cbar = plt.colorbar(
            im, 
            ax=ax,
            orientation='vertical',
            fraction=0.045,
            pad=0.04
        )
        cbar.set_label('海拔高度 (m)', fontsize=10, fontweight='medium')
        cbar.ax.tick_params(labelsize=8)
        
        if path_result and path_result['success']:
            stats = path_result['stats']
            info_text = (
                f"路径信息:\n"
                f"总距离: {stats['total_distance_km']:.2f} 公里\n"
                f"最低海拔: {stats['min_elevation']:.1f} 米\n"
                f"最高海拔: {stats['max_elevation']:.1f} 米\n"
                f"累计爬升: {stats['total_climb']:.1f} 米\n"
                f"累计下降: {stats['total_descent']:.1f} 米\n"
                f"平均坡度: {stats['avg_slope']:.2f}\n"
                f"路径点数: {stats['path_points']}"
            )
            
            props = dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='#cccccc')
            ax.text(
                0.02, 0.98, info_text,
                transform=ax.transAxes,
                fontsize=8,
                verticalalignment='top',
                bbox=props,
                zorder=20
            )
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(
                output_path,
                dpi=300,
                bbox_inches='tight',
                facecolor='white',
                edgecolor='none',
                pad_inches=0.1
            )
            print(f"路径地图已保存到: {output_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
        
        return fig, ax
