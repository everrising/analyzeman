import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from config import Config
from PIL import Image
import os

class MapRenderer:
    def __init__(self):
        self.output_dir = Config.OUTPUT_DIR
        self.terrain_colors = Config.TERRAIN_COLORS
        self.elevation_levels = Config.ELEVATION_LEVELS
        
        self._init_colormaps()
    
    def _init_colormaps(self):
        colors = [
            (0.0, (0, 0, 139)),           # 深海 (-9999到0)
            (0.1, (0, 0, 255)),           # 浅海 (0附近)
            (0.2, (34, 139, 34)),         # 低地 (0-100m)
            (0.4, (124, 185, 124)),       # 丘陵 (100-500m)
            (0.6, (139, 69, 19)),         # 山地 (500-1000m)
            (0.8, (160, 82, 45)),         # 高山 (1000-2000m)
            (0.9, (192, 192, 192)),       # 更高山 (2000-4000m)
            (1.0, (255, 250, 250)),       # 雪峰 (4000m以上)
        ]
        
        normalized_colors = [(pos, (r/255, g/255, b/255)) for pos, (r, g, b) in colors]
        self.terrain_cmap = LinearSegmentedColormap.from_list('terrain_custom', normalized_colors)
    
    def render_terrain_from_elevation(self, elevation_grid, bounds, output_path=None, show=True):
        fig, ax = plt.subplots(figsize=(12, 10))
        
        im = ax.imshow(
            elevation_grid,
            cmap=self.terrain_cmap,
            extent=[
                bounds['min_lng'],
                bounds['max_lng'],
                bounds['min_lat'],
                bounds['max_lat']
            ],
            origin='lower'
        )
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Elevation (m)')
        
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title('Terrain Map with Elevation')
        
        ax.set_aspect('equal', adjustable='box')
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Elevation-based terrain map saved to: {output_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
        
        return fig, ax
    
    def render_terrain_from_image(self, terrain_image, bounds, output_path=None, show=True, add_elevation_info=True):
        fig, axes = plt.subplots(1, 2 if add_elevation_info else 1, figsize=(16, 8) if add_elevation_info else (12, 10))
        
        if add_elevation_info:
            ax1, ax2 = axes
        else:
            ax1 = axes
        
        ax1.imshow(terrain_image)
        ax1.set_title('Terrain Map from Source')
        ax1.axis('off')
        
        if add_elevation_info:
            self._add_elevation_legend(ax2)
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Image-based terrain map saved to: {output_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
        
        return fig, axes
    
    def _add_elevation_legend(self, ax):
        ax.set_title('Elevation Legend')
        ax.axis('off')
        
        legend_items = [
            ('Deep Water', -9999, 0, (0, 0, 139)),
            ('Shallow Water', 0, 0, (0, 0, 255)),
            ('Lowland', 0, 100, (34, 139, 34)),
            ('Foothills', 100, 500, (124, 185, 124)),
            ('Mountains', 500, 1000, (139, 69, 19)),
            ('High Mountains', 1000, 2000, (160, 82, 45)),
            ('Peaks', 2000, 4000, (192, 192, 192)),
            ('Snow Peaks', 4000, 9999, (255, 250, 250)),
        ]
        
        y_pos = 0.9
        for name, min_elev, max_elev, color in legend_items:
            color_norm = (c / 255 for c in color)
            ax.add_patch(plt.Rectangle((0.1, y_pos - 0.08), 0.1, 0.07, color=tuple(c/255 for c in color)))
            
            if name == 'Deep Water':
                elev_text = f'< 0m'
            elif name == 'Shallow Water':
                elev_text = '~0m'
            elif name == 'Snow Peaks':
                elev_text = f'> 4000m'
            else:
                elev_text = f'{min_elev}-{max_elev}m'
            
            ax.text(0.25, y_pos - 0.04, f"{name}: {elev_text}", 
                   verticalalignment='center', fontsize=10)
            y_pos -= 0.1
    
    def render_combined_map(self, terrain_image, elevation_grid, bounds, output_path=None, show=True):
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        ax1, ax2 = axes
        
        ax1.imshow(terrain_image)
        ax1.set_title('Terrain Map (Source)')
        ax1.axis('off')
        
        im = ax2.imshow(
            elevation_grid,
            cmap=self.terrain_cmap,
            extent=[
                bounds['min_lng'],
                bounds['max_lng'],
                bounds['min_lat'],
                bounds['max_lat']
            ],
            origin='lower'
        )
        ax2.set_title('Elevation-based Terrain Map')
        ax2.set_xlabel('Longitude')
        ax2.set_ylabel('Latitude')
        
        cbar = plt.colorbar(im, ax=ax2)
        cbar.set_label('Elevation (m)')
        
        plt.suptitle('Combined Terrain Visualization', fontsize=14)
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Combined terrain map saved to: {output_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
        
        return fig, axes
    
    def save_map(self, image, filename):
        output_path = os.path.join(self.output_dir, filename)
        
        if isinstance(image, Image.Image):
            image.save(output_path)
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image)
            pil_image.save(output_path)
        
        print(f"Map saved to: {output_path}")
        return output_path
