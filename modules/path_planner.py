import numpy as np
import heapq
import math
from config import Config

class PathPlanner:
    def __init__(self):
        pass
    
    def _calculate_cost(self, elevation_grid, from_idx, to_idx):
        from_row, from_col = from_idx
        to_row, to_col = to_idx
        
        from_elev = elevation_grid[from_row, from_col]
        to_elev = elevation_grid[to_row, to_col]
        
        dx = abs(to_col - from_col)
        dy = abs(to_row - from_row)
        
        if dx == 0 or dy == 0:
            distance = 1.0
        else:
            distance = math.sqrt(2)
        
        elev_diff = to_elev - from_elev
        
        if elev_diff > 0:
            slope_cost = elev_diff * 0.5
        else:
            slope_cost = abs(elev_diff) * 0.1
        
        grad_y, grad_x = np.gradient(elevation_grid)
        slope_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        current_slope = slope_magnitude[to_row, to_col]
        
        if current_slope > 5:
            slope_penalty = current_slope * 2
        elif current_slope > 3:
            slope_penalty = current_slope * 1
        elif current_slope > 1:
            slope_penalty = current_slope * 0.3
        else:
            slope_penalty = 0
        
        total_cost = distance + slope_cost + slope_penalty
        
        return total_cost
    
    def _heuristic(self, from_idx, to_idx):
        from_row, from_col = from_idx
        to_row, to_col = to_idx
        
        dx = abs(to_col - from_col)
        dy = abs(to_row - from_row)
        
        return math.sqrt(dx*dx + dy*dy)
    
    def a_star_search(self, elevation_grid, start_idx, end_idx):
        rows, cols = elevation_grid.shape
        
        open_heap = []
        heapq.heappush(open_heap, (0, start_idx))
        
        came_from = {}
        g_score = {}
        f_score = {}
        
        came_from[start_idx] = None
        g_score[start_idx] = 0
        f_score[start_idx] = self._heuristic(start_idx, end_idx)
        
        directions = [(-1, -1), (-1, 0), (-1, 1),
                      (0, -1),          (0, 1),
                      (1, -1),  (1, 0), (1, 1)]
        
        max_iterations = rows * cols * 2
        iterations = 0
        
        while open_heap and iterations < max_iterations:
            iterations += 1
            current_f, current = heapq.heappop(open_heap)
            
            if current == end_idx:
                path = []
                while current is not None:
                    path.append(current)
                    current = came_from.get(current)
                path.reverse()
                return path, g_score.get(end_idx, 0)
            
            if current_f > f_score.get(current, float('inf')):
                continue
            
            row, col = current
            
            for dr, dc in directions:
                new_row, new_col = row + dr, col + dc
                
                if 0 <= new_row < rows and 0 <= new_col < cols:
                    neighbor = (new_row, new_col)
                    
                    tentative_g = g_score.get(current, float('inf')) + \
                                  self._calculate_cost(elevation_grid, current, neighbor)
                    
                    if tentative_g < g_score.get(neighbor, float('inf')):
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        f_score[neighbor] = tentative_g + self._heuristic(neighbor, end_idx)
                        heapq.heappush(open_heap, (f_score[neighbor], neighbor))
        
        return None, 0
    
    def _coord_to_grid(self, lat, lng, bounds, grid_shape):
        rows, cols = grid_shape
        
        min_lat, max_lat = bounds['min_lat'], bounds['max_lat']
        min_lng, max_lng = bounds['min_lng'], bounds['max_lng']
        
        row = int(rows * (lat - min_lat) / (max_lat - min_lat))
        col = int(cols * (lng - min_lng) / (max_lng - min_lng))
        
        row = max(0, min(rows - 1, row))
        col = max(0, min(cols - 1, col))
        
        return (row, col)
    
    def _grid_to_coord(self, row, col, bounds, grid_shape):
        rows, cols = grid_shape
        
        min_lat, max_lat = bounds['min_lat'], bounds['max_lat']
        min_lng, max_lng = bounds['min_lng'], bounds['max_lng']
        
        lat = min_lat + (row + 0.5) * (max_lat - min_lat) / rows
        lng = min_lng + (col + 0.5) * (max_lng - min_lng) / cols
        
        return lat, lng
    
    def plan_path(self, elevation_grid, bounds, start_lat, start_lng, end_lat, end_lng):
        grid_shape = elevation_grid.shape
        
        start_idx = self._coord_to_grid(start_lat, start_lng, bounds, grid_shape)
        end_idx = self._coord_to_grid(end_lat, end_lng, bounds, grid_shape)
        
        path, total_cost = self.a_star_search(elevation_grid, start_idx, end_idx)
        
        if path is None:
            return {
                'success': False,
                'message': '无法找到可行路径'
            }
        
        coords = []
        elevations = []
        cumulative_distance = 0
        
        center_lat = (bounds['min_lat'] + bounds['max_lat']) / 2
        km_per_degree_lat = 111.32
        km_per_degree_lng = 111.32 * math.cos(math.radians(center_lat))
        
        for i, (row, col) in enumerate(path):
            lat, lng = self._grid_to_coord(row, col, bounds, grid_shape)
            elev = elevation_grid[row, col]
            
            coords.append({'lat': lat, 'lng': lng})
            elevations.append(float(elev))
            
            if i > 0:
                prev_lat, prev_lng = self._grid_to_coord(path[i-1][0], path[i-1][1], bounds, grid_shape)
                d_lat = (lat - prev_lat) * km_per_degree_lat
                d_lng = (lng - prev_lng) * km_per_degree_lng
                cumulative_distance += math.sqrt(d_lat*d_lat + d_lng*d_lng)
        
        path_elevations = np.array(elevations)
        min_elev = path_elevations.min()
        max_elev = path_elevations.max()
        avg_elev = path_elevations.mean()
        
        grad_y, grad_x = np.gradient(elevation_grid)
        slopes = np.sqrt(grad_x**2 + grad_y**2)
        path_slopes = [slopes[r, c] for r, c in path]
        avg_slope = np.mean(path_slopes)
        max_slope = np.max(path_slopes)
        
        total_climb = 0
        total_descent = 0
        for i in range(1, len(elevations)):
            diff = elevations[i] - elevations[i-1]
            if diff > 0:
                total_climb += diff
            else:
                total_descent += abs(diff)
        
        difficulty = '简单'
        if avg_slope > 3:
            difficulty = '困难'
        elif avg_slope > 1:
            difficulty = '中等'
        
        return {
            'success': True,
            'path': coords,
            'path_indices': path,
            'start': {'lat': start_lat, 'lng': start_lng},
            'end': {'lat': end_lat, 'lng': end_lng},
            'stats': {
                'total_distance_km': cumulative_distance,
                'min_elevation': float(min_elev),
                'max_elevation': float(max_elev),
                'avg_elevation': float(avg_elev),
                'avg_slope': float(avg_slope),
                'max_slope': float(max_slope),
                'total_climb': float(total_climb),
                'total_descent': float(total_descent),
                'path_points': len(path),
                'difficulty': difficulty
            },
            'bounds': bounds
        }
    
    def generate_path_analysis_prompt(self, path_result):
        if not path_result['success']:
            return None
        
        stats = path_result['stats']
        start = path_result['start']
        end = path_result['end']
        bounds = path_result['bounds']
        
        prompt = f"""
你是一位资深的户外徒步向导和地形分析专家。请根据以下路径数据，对这条步行路径进行专业分析。

【路径信息】
- 起点坐标: {start['lat']:.4f}°N, {start['lng']:.4f}°E
- 终点坐标: {end['lat']:.4f}°N, {end['lng']:.4f}°E
- 总距离: {stats['total_distance_km']:.2f} 公里
- 路径点数: {stats['path_points']} 个

【地形数据】
- 最低海拔: {stats['min_elevation']:.1f} 米
- 最高海拔: {stats['max_elevation']:.1f} 米
- 平均海拔: {stats['avg_elevation']:.1f} 米
- 累计爬升: {stats['total_climb']:.1f} 米
- 累计下降: {stats['total_descent']:.1f} 米
- 平均坡度: {stats['avg_slope']:.2f}
- 最大坡度: {stats['max_slope']:.2f}
- 综合难度等级: {stats['difficulty']}

请提供以下方面的专业分析：

1. 【总体评估】
   - 这条路径的整体难度如何？
   - 适合哪些类型的步行者？
   - 预计需要多少时间完成？

2. 【地形分析】
   - 路径的海拔变化有什么特点？
   - 坡度分布如何，哪些路段需要特别注意？
   - 是否存在陡坡、悬崖等危险路段？

3. 【行程建议】
   - 建议的休息点位置（根据爬升情况）
   - 需要携带哪些装备？
   - 安全注意事项

4. 【替代建议】
   - 如果存在困难路段，是否有更平缓的替代路线？
   - 适合观看风景的地点

请用中文回答，要求：
- 专业但实用
- 结合具体数据进行分析
- 提供可操作的建议
- 总字数控制在800-1200字
"""
        
        return prompt
