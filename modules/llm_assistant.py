import json
from config import Config
from openai import OpenAI

class LLMAssistant:
    def __init__(self):
        self.api_key = Config.OPENAI_API_KEY
        self.client = None
        
        if self.api_key:
            self.client = OpenAI(api_key=self.api_key)
    
    def analyze_terrain(self, elevation_data, bounds, radius_km):
        if not self.client:
            return self._default_terrain_analysis(elevation_data, bounds, radius_km)
        
        try:
            min_elev = elevation_data.min()
            max_elev = elevation_data.max()
            avg_elev = elevation_data.mean()
            
            prompt = f"""
            请分析以下地形数据并提供详细的地形描述：
            
            地理范围：
            - 纬度范围：{bounds['min_lat']:.4f} 到 {bounds['max_lat']:.4f}
            - 经度范围：{bounds['min_lng']:.4f} 到 {bounds['max_lng']:.4f}
            - 搜索半径：{radius_km} 公里
            
            高程数据：
            - 最低海拔：{min_elev:.2f} 米
            - 最高海拔：{max_elev:.2f} 米
            - 平均海拔：{avg_elev:.2f} 米
            - 海拔差：{max_elev - min_elev:.2f} 米
            
            请根据以上数据，分析该地区的地形特征，包括：
            1. 主要地形类型（平原、丘陵、山地、高原、盆地等）
            2. 地形起伏程度
            3. 可能的地形形成原因
            4. 该地区的地形特点总结
            
            请用中文回答，保持专业且易懂。
            """
            
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "你是一位专业的地理学家和地形分析专家，擅长分析地形数据并提供专业的地形描述。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=1000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"Error in terrain analysis: {e}")
            return self._default_terrain_analysis(elevation_data, bounds, radius_km)
    
    def _default_terrain_analysis(self, elevation_data, bounds, radius_km):
        min_elev = elevation_data.min()
        max_elev = elevation_data.max()
        avg_elev = elevation_data.mean()
        elev_diff = max_elev - min_elev
        
        terrain_types = []
        if min_elev < 0:
            terrain_types.append("可能包含水域或低洼地区")
        if avg_elev < 100:
            terrain_types.append("平原或低地")
        elif avg_elev < 500:
            terrain_types.append("丘陵地带")
        elif avg_elev < 1000:
            terrain_types.append("山地")
        else:
            terrain_types.append("高原或高山地区")
        
        relief = "平缓" if elev_diff < 200 else "中等起伏" if elev_diff < 500 else "起伏较大"
        
        return f"""
        地形分析结果（默认模式）：
        
        地理范围：
        - 纬度范围：{bounds['min_lat']:.4f} 到 {bounds['max_lat']:.4f}
        - 经度范围：{bounds['min_lng']:.4f} 到 {bounds['max_lng']:.4f}
        - 搜索半径：{radius_km} 公里
        
        高程数据：
        - 最低海拔：{min_elev:.2f} 米
        - 最高海拔：{max_elev:.2f} 米
        - 平均海拔：{avg_elev:.2f} 米
        - 海拔差：{elev_diff:.2f} 米
        
        地形特征：
        - 主要地形类型：{', '.join(terrain_types)}
        - 地形起伏程度：{relief}
        - 建议：配置OpenAI API密钥以获取更详细的AI分析结果
        
        提示：请在.env文件中设置OPENAI_API_KEY以启用AI辅助分析功能。
        """
    
    def query_geographic_info(self, question, context=None):
        if not self.client:
            return "抱歉，需要配置OpenAI API密钥才能使用地理信息查询功能。请在.env文件中设置OPENAI_API_KEY。"
        
        try:
            system_prompt = "你是一位专业的地理学家和地图专家，能够回答关于地理、地形、气候等方面的问题。请用中文回答用户的问题。"
            
            if context:
                system_prompt += f"\n\n以下是相关上下文信息：\n{context}"
            
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question}
                ],
                temperature=0.7,
                max_tokens=1000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"查询过程中出现错误：{str(e)}"
    
    def suggest_map_improvements(self, current_map_features, user_requirements=None):
        if not self.client:
            return "需要配置OpenAI API密钥才能获取地图改进建议。请在.env文件中设置OPENAI_API_KEY。"
        
        try:
            prompt = f"""
            请根据以下地图特征，提供改进建议：
            
            当前地图特征：
            {json.dumps(current_map_features, ensure_ascii=False, indent=2)}
            
            """
            
            if user_requirements:
                prompt += f"""
                用户需求：
                {user_requirements}
                
                """
            
            prompt += """
            请提供以下方面的建议：
            1. 颜色方案优化建议
            2. 数据展示方式改进
            3. 交互元素建议
            4. 其他可能的增强功能
            
            请用中文回答。
            """
            
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "你是一位专业的地图设计专家和UI/UX设计师，擅长提供地图可视化的改进建议。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=1000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"生成建议过程中出现错误：{str(e)}"
