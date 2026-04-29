import json
import base64
import numpy as np
from io import BytesIO
from PIL import Image
from config import Config
from openai import OpenAI

class LLMAssistant:
    def __init__(self):
        self.llm_config = Config.get_llm_config()
        self.client = None
        self.model = self.llm_config['model']
        self.provider = self.llm_config['provider']
        
        if self.llm_config['api_key'] and self.llm_config['base_url']:
            try:
                self.client = OpenAI(
                    api_key=self.llm_config['api_key'],
                    base_url=self.llm_config['base_url']
                )
                print(f"[LLM] 已配置模型提供商: {self.provider}")
                print(f"[LLM] API端点: {self.llm_config['base_url']}")
                print(f"[LLM] 模型: {self.model}")
            except Exception as e:
                print(f"[LLM] 初始化客户端失败: {e}")
                self.client = None
        elif self.llm_config['api_key']:
            print(f"[LLM] 警告: API密钥已配置，但缺少API端点地址")
            print(f"[LLM] 当前提供商: {self.provider}")
            print(f"[LLM] 请确保 LLM_BASE_URL 已正确配置")
    
    def _calculate_terrain_stats(self, elevation_data):
        """
        计算详细的地形统计数据
        """
        min_elev = elevation_data.min()
        max_elev = elevation_data.max()
        avg_elev = elevation_data.mean()
        median_elev = np.median(elevation_data)
        std_elev = elevation_data.std()
        elev_range = max_elev - min_elev
        
        grad_y, grad_x = np.gradient(elevation_data)
        slope = np.sqrt(grad_x**2 + grad_y**2)
        avg_slope = slope.mean()
        max_slope = slope.max()
        
        terrain_type = self._classify_terrain(avg_elev, elev_range, avg_slope)
        
        return {
            'min_elev': min_elev,
            'max_elev': max_elev,
            'avg_elev': avg_elev,
            'median_elev': median_elev,
            'std_elev': std_elev,
            'elev_range': elev_range,
            'avg_slope': avg_slope,
            'max_slope': max_slope,
            'terrain_type': terrain_type
        }
    
    def _classify_terrain(self, avg_elev, elev_range, avg_slope):
        """
        根据海拔和坡度数据分类地形类型
        更注重坡度对建设的实际影响
        """
        if avg_elev < 0:
            return '水域'
        
        is_flat = avg_slope < 1.0
        is_mildly_undulating = 1.0 <= avg_slope < 3.0
        is_undulating = 3.0 <= avg_slope < 5.0
        is_steep = avg_slope >= 5.0
        
        if avg_elev < 20:
            if is_flat:
                return '冲积平原/三角洲'
            else:
                return '低海拔起伏平原'
        elif avg_elev < 50:
            if is_flat:
                return '平原'
            else:
                return '起伏平原'
        elif avg_elev < 200:
            if is_flat:
                return '台地'
            elif is_mildly_undulating:
                return '缓坡丘陵'
            else:
                return '低丘陵'
        elif avg_elev < 500:
            if is_flat:
                return '高平原'
            elif is_mildly_undulating:
                return '缓坡台地'
            else:
                return '丘陵'
        elif avg_elev < 1000:
            if is_flat:
                return '高原台地'
            elif is_mildly_undulating:
                return '缓坡低山'
            else:
                return '低山'
        elif avg_elev < 2000:
            if is_flat:
                return '高原'
            elif is_mildly_undulating:
                return '缓坡中山'
            else:
                return '中山'
        elif avg_elev < 3500:
            if is_flat:
                return '高原'
            else:
                return '高山'
        else:
            if avg_elev > 4000:
                return '极高山/雪峰'
            else:
                return '高山/高原'
    
    def _get_location_info(self, lat, lng):
        """
        根据经纬度获取地理位置信息
        """
        region_info = {
            'region': '',
            'climate': '',
            'typical_terrain': '',
            'geological_context': ''
        }
        
        if 30.5 <= lat <= 32.0 and 120.5 <= lng <= 122.5:
            region_info.update({
                'region': '长江三角洲',
                'climate': '亚热带季风气候',
                'typical_terrain': '冲积平原、三角洲',
                'geological_context': '长江入海口冲积平原，地势低平，平均海拔约4米'
            })
        elif 38.5 <= lat <= 41.0 and 115.5 <= lng <= 117.5:
            region_info.update({
                'region': '华北平原（北京地区）',
                'climate': '温带季风气候',
                'typical_terrain': '冲积平原',
                'geological_context': '海河冲积平原，海拔20-60米'
            })
        elif 22.0 <= lat <= 23.5 and 112.8 <= lng <= 114.5:
            region_info.update({
                'region': '珠江三角洲',
                'climate': '亚热带季风气候',
                'typical_terrain': '三角洲平原',
                'geological_context': '珠江入海口冲积平原，平均海拔约10米'
            })
        elif 29.0 <= lat <= 31.5 and 103.0 <= lng <= 106.5:
            region_info.update({
                'region': '四川盆地（成都地区）',
                'climate': '亚热带季风气候',
                'typical_terrain': '盆地、丘陵',
                'geological_context': '四川盆地西部，海拔约500米'
            })
        elif 33.0 <= lat <= 38.0 and 107.0 <= lng <= 113.0:
            region_info.update({
                'region': '黄土高原（西安地区）',
                'climate': '温带季风气候',
                'typical_terrain': '高原、沟壑',
                'geological_context': '黄土高原南部，海拔400-800米'
            })
        elif 29.0 <= lat <= 36.0 and 85.0 <= lng <= 103.0:
            region_info.update({
                'region': '青藏高原',
                'climate': '高原山地气候',
                'typical_terrain': '高原、高山',
                'geological_context': '世界屋脊，平均海拔4000米以上'
            })
        else:
            if lng < 105:
                region_info.update({
                    'region': '中国西部地区',
                    'climate': '温带大陆性/高原山地气候',
                    'typical_terrain': '高原、山地',
                    'geological_context': '地势较高，多山地高原'
                })
            elif lng < 115:
                region_info.update({
                    'region': '中国中部地区',
                    'climate': '亚热带/温带季风气候',
                    'typical_terrain': '丘陵、低山',
                    'geological_context': '地势起伏，多丘陵低山'
                })
            else:
                region_info.update({
                    'region': '中国东部沿海地区',
                    'climate': '亚热带/温带季风气候',
                    'typical_terrain': '平原、丘陵',
                    'geological_context': '地势低平，多冲积平原'
                })
        
        return region_info
    
    def analyze_terrain(self, elevation_data, bounds, radius_km):
        """
        地形分析主函数
        """
        stats = self._calculate_terrain_stats(elevation_data)
        
        center_lat = (bounds['min_lat'] + bounds['max_lat']) / 2
        center_lng = (bounds['min_lng'] + bounds['max_lng']) / 2
        
        location_info = self._get_location_info(center_lat, center_lng)
        
        if not self.client:
            return self._generate_enhanced_default_analysis(stats, location_info, bounds, radius_km)
        
        try:
            return self._generate_ai_analysis(stats, location_info, bounds, radius_km)
        except Exception as e:
            print(f"AI地形分析失败: {e}")
            return self._generate_enhanced_default_analysis(stats, location_info, bounds, radius_km)
    
    def _generate_enhanced_default_analysis(self, stats, location_info, bounds, radius_km):
        """
        生成增强型默认分析（不依赖AI）
        """
        analysis = f"""
{'='*60}
                    地形分析报告
{'='*60}

【基本信息】
中心坐标: {((bounds['min_lat']+bounds['max_lat'])/2):.4f}°N, {((bounds['min_lng']+bounds['max_lng'])/2):.4f}°E
搜索半径: {radius_km} 公里
地理位置: {location_info['region']}
气候类型: {location_info['climate']}

【高程统计】
最低海拔: {stats['min_elev']:.2f} 米
最高海拔: {stats['max_elev']:.2f} 米
平均海拔: {stats['avg_elev']:.2f} 米
中位数海拔: {stats['median_elev']:.2f} 米
海拔标准差: {stats['std_elev']:.2f} 米
海拔差: {stats['elev_range']:.2f} 米

【地形分类】
地形类型: {stats['terrain_type']}
平均坡度: {stats['avg_slope']:.4f}
最大坡度: {stats['max_slope']:.4f}

【地形特征分析】
"""
        
        if stats['avg_elev'] < 0:
            analysis += """
• 该区域为水域（海拔为负值）
• 可能是湖泊、河流或海洋区域
"""
        elif stats['avg_elev'] < 20:
            analysis += f"""
• 该区域为典型的{stats['terrain_type']}
• 平均海拔仅{stats['avg_elev']:.1f}米，地势极低平
• 海拔差仅{stats['elev_range']:.1f}米，地形非常平坦
• 地质背景: {location_info['geological_context']}
"""
            if stats['elev_range'] < 10:
                analysis += "• 属于典型的冲积平原地形，可能位于河流入海口附近\n"
        
        elif stats['avg_elev'] < 100:
            analysis += f"""
• 该区域为{stats['terrain_type']}
• 平均海拔{stats['avg_elev']:.1f}米
• 海拔差{stats['elev_range']:.1f}米，地形较为平坦
• 地质背景: {location_info['geological_context']}
"""
        
        elif stats['avg_elev'] < 500:
            analysis += f"""
• 该区域为{stats['terrain_type']}
• 平均海拔{stats['avg_elev']:.1f}米
• 海拔差{stats['elev_range']:.1f}米
• 地形有一定起伏，属于丘陵地带
"""
        
        elif stats['avg_elev'] < 1000:
            analysis += f"""
• 该区域为{stats['terrain_type']}
• 平均海拔{stats['avg_elev']:.1f}米
• 海拔差{stats['elev_range']:.1f}米
• 属于低山地带，地形起伏较为明显
"""
        
        else:
            analysis += f"""
• 该区域为{stats['terrain_type']}
• 平均海拔{stats['avg_elev']:.1f}米
• 海拔差{stats['elev_range']:.1f}米
• 属于高山/高原地带，地势较高
"""
        
        if stats['elev_range'] < 20:
            relief_desc = "地形极其平坦"
        elif stats['elev_range'] < 50:
            relief_desc = "地形较为平坦"
        elif stats['elev_range'] < 100:
            relief_desc = "地形有轻微起伏"
        elif stats['elev_range'] < 200:
            relief_desc = "地形起伏明显"
        else:
            relief_desc = "地形起伏较大"
        
        analysis += f"""
• 地形起伏程度: {relief_desc}

【地理背景】
典型地形: {location_info['typical_terrain']}
地质概述: {location_info['geological_context']}

{'='*60}
【说明】
此分析基于地形数据自动生成。
配置LLM API密钥可获得更专业的AI智能分析。
当前支持的模型提供商: OpenAI, DeepSeek, 智谱AI, 通义千问, Moonshot, 硅基流动等
{'='*60}
"""
        
        return analysis
    
    def _generate_ai_analysis(self, stats, location_info, bounds, radius_km):
        """
        生成AI增强的地形分析
        """
        center_lat = (bounds['min_lat'] + bounds['max_lat']) / 2
        center_lng = (bounds['min_lng'] + bounds['max_lng']) / 2
        
        prompt = f"""
你是一位专业的地理学家和地形分析专家。请根据以下详细数据，对该地区进行全面的地形分析。

【地理位置】
- 中心坐标: {center_lat:.4f}°N, {center_lng:.4f}°E
- 纬度范围: {bounds['min_lat']:.4f}° 到 {bounds['max_lat']:.4f}°
- 经度范围: {bounds['min_lng']:.4f}° 到 {bounds['max_lng']:.4f}°
- 搜索半径: {radius_km} 公里
- 区域: {location_info['region']}
- 气候: {location_info['climate']}
- 地质背景: {location_info['geological_context']}

【高程统计数据】
- 最低海拔: {stats['min_elev']:.2f} 米
- 最高海拔: {stats['max_elev']:.2f} 米
- 平均海拔: {stats['avg_elev']:.2f} 米
- 中位数海拔: {stats['median_elev']:.2f} 米
- 海拔标准差: {stats['std_elev']:.2f} 米
- 海拔差: {stats['elev_range']:.2f} 米
- 平均坡度: {stats['avg_slope']:.4f}
- 最大坡度: {stats['max_slope']:.4f}
- 地形类型: {stats['terrain_type']}

请提供以下方面的详细分析：

1. 【地形类型判定】
   - 根据海拔数据，判断主要地形类型
   - 分析该地形的典型特征

2. 【地形起伏分析】
   - 分析地形的起伏程度
   - 判断是否存在明显的地势变化
   - 可能的地形结构（如是否有山丘、洼地等）

3. 【地质成因推测】
   - 根据地理位置和地形特征
   - 推测可能的地质形成原因
   - 该区域的地质历史背景

4. 【气候与环境关联】
   - 分析地形与气候的相互影响
   - 可能的水文特征
   - 植被分布推测

5. 【人文地理影响】
   - 地形对人类活动的影响
   - 适合的土地利用类型
   - 可能的农业发展条件

请用中文回答，要求：
- 专业但易懂
- 结构清晰，分点论述
- 结合具体数据进行分析
- 总字数控制在800-1200字
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system", 
                        "content": "你是一位资深的地理学家和地形分析专家，拥有丰富的地形研究经验。你擅长根据地形数据分析区域地理特征、地质成因和环境影响。你的分析需要专业、准确、深入浅出。"
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=1500
            )
            
            ai_analysis = response.choices[0].message.content
            
            full_analysis = f"""
{'='*60}
                    地形分析报告（AI智能分析）
{'='*60}

【LLM配置】
提供商: {self.provider}
模型: {self.model}
API端点: {self.llm_config['base_url']}

【基本信息】
中心坐标: {center_lat:.4f}°N, {center_lng:.4f}°E
搜索半径: {radius_km} 公里
地理位置: {location_info['region']}
气候类型: {location_info['climate']}

【高程统计摘要】
最低: {stats['min_elev']:.1f}m | 最高: {stats['max_elev']:.1f}m | 平均: {stats['avg_elev']:.1f}m
海拔差: {stats['elev_range']:.1f}m | 地形类型: {stats['terrain_type']}

{'='*60}
                    AI分析结果
{'='*60}

{ai_analysis}

{'='*60}
【数据来源说明】
本报告基于地形高程数据生成，AI分析提供专业解读。
配置真实地图API密钥可获得更准确的分析结果。
{'='*60}
"""
            
            return full_analysis
            
        except Exception as e:
            print(f"AI分析请求失败: {e}")
            return self._generate_enhanced_default_analysis(stats, location_info, bounds, radius_km)
    
    def query_geographic_info(self, question, context=None):
        if not self.client:
            return self._default_geographic_query(question, context)
        
        try:
            system_prompt = """你是一位资深的地理学家和地图专家，精通地形学、气候学、地质学和人文地理。

你的专业领域包括：
1. 地形分析与地貌成因
2. 气候与地形的相互影响
3. 地质构造与地形形成
4. 人文地理与土地利用
5. 水资源与水文地理

请用中文回答用户的问题，要求：
- 专业准确，引用相关地理知识
- 深入浅出，易于理解
- 如果问题涉及具体数据，请给出合理的估算或参考值
- 如果不确定，请明确说明，并提供相关的查询建议
"""
            
            if context:
                system_prompt += f"\n\n以下是相关上下文信息（当前分析的地形区域）：\n{context}\n"
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question}
                ],
                temperature=0.7,
                max_tokens=1000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return self._default_geographic_query(question, context)
    
    def _default_geographic_query(self, question, context=None):
        """
        默认地理查询（不依赖AI）
        """
        common_answers = {
            '地形': '地形是指地球表面的形态特征，包括平原、丘陵、山地、高原、盆地等基本类型。',
            '海拔': '海拔是指地面某个地点高出海平面的垂直距离。中国平均海拔约1840米，但东部平原地区海拔多在200米以下。',
            '平原': '平原是海拔较低、地面平坦或起伏较小的地区，海拔一般在200米以下。中国的三大平原是东北平原、华北平原和长江中下游平原。',
            '丘陵': '丘陵是海拔在200-500米之间、相对高度不超过200米的起伏地形。中国东南地区丘陵分布广泛。',
            '山地': '山地是海拔在500米以上、相对高度大于200米的隆起地形。中国是一个多山的国家，山地面积约占全国总面积的1/3。',
            '高原': '高原是海拔较高（一般在1000米以上）、面积较大、顶面起伏较小的地形。中国的青藏高原是世界上海拔最高的高原。',
            '盆地': '盆地是四周高、中间低的地形。中国的四大盆地是塔里木盆地、准噶尔盆地、柴达木盆地和四川盆地。',
            '坡度': '坡度是地面倾斜的程度，通常用百分比或度数表示。坡度对农业、交通和建筑都有重要影响。',
            '冲积平原': '冲积平原是由河流沉积作用形成的平原地形。长江三角洲、珠江三角洲都是典型的冲积平原。',
            '三角洲': '三角洲是河流入海口处形成的三角形沉积地形，通常土壤肥沃，是重要的农业区。',
        }
        
        question_lower = question.lower()
        
        for key, answer in common_answers.items():
            if key in question_lower:
                return f"""
【地理知识解答】

{answer}

【说明】
这是预设的地理知识解答。
配置LLM API密钥可获得更智能、更个性化的回答。

当前支持的模型提供商：
- OpenAI (GPT系列)
- DeepSeek (深度求索)
- 智谱AI (GLM系列)
- 通义千问 (阿里云)
- Moonshot (月之暗面)
- 硅基流动 (SiliconFlow)
- 以及所有兼容OpenAI API格式的服务商

如果您有其他问题，可以询问：
- 地形类型的区别
- 不同地形的形成原因
- 地形与气候的关系
- 地形对人类活动的影响
"""
        
        return f"""
【地理问答】

抱歉，我暂时无法回答这个问题。

配置LLM API密钥后，我可以：
1. 回答各类地理问题
2. 分析地形特征和成因
3. 提供专业的地理知识解答

支持的模型提供商：
- OpenAI (GPT-3.5, GPT-4, GPT-4o)
- DeepSeek (deepseek-chat, deepseek-reasoner)
- 智谱AI (glm-4, glm-3-turbo)
- 通义千问 (qwen-plus, qwen-max)
- Moonshot (moonshot-v1系列)
- 硅基流动 (多种开源模型)
- 以及其他兼容OpenAI API格式的服务商

常见问题示例：
- "这个地区的地形特点是什么？"
- "平原和高原有什么区别？"
- "地形是如何形成的？"
- "地形对气候有什么影响？"
"""
    
    def suggest_map_improvements(self, current_map_features, user_requirements=None):
        if not self.client:
            return self._default_map_suggestions()
        
        try:
            prompt = f"""
请根据以下地图特征，提供专业的改进建议：

当前地图特征：
{json.dumps(current_map_features, ensure_ascii=False, indent=2)}

"""
            
            if user_requirements:
                prompt += f"""
用户特殊需求：
{user_requirements}
"""
            
            prompt += """
请提供以下方面的建议：

1. 【颜色方案优化】
   - 当前颜色是否合适
   - 建议的改进方案
   - 专业地图的配色原则

2. 【数据展示方式】
   - 等高线的密度和样式
   - 晕渲效果的优化
   - 图例和标注的改进

3. 【交互体验】
   - 缩放功能的建议
   - 比例尺和坐标显示
   - 信息查询功能

4. 【整体风格】
   - 与主流地图（百度、高德）的对比
   - 专业地图的设计原则
   - 视觉效果的提升建议

请用中文回答，要求：
- 专业具体，可操作性强
- 结合实际地图设计经验
- 分点论述，结构清晰
"""
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是一位资深的地图设计师和GIS专家，精通专业地图的设计原则和最佳实践。你熟悉百度地图、高德地图、Google Maps等主流地图的设计风格。"
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=1200
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return self._default_map_suggestions()
    
    def _default_map_suggestions(self):
        """
        默认地图改进建议
        """
        return f"""
【地图改进建议】

一、颜色方案优化
1. 建议使用更自然的过渡色
2. 水域和陆地的颜色对比度可以加强
3. 考虑添加渐变色表示海拔变化

二、数据展示方式
1. 等高线间距可以根据地形起伏动态调整
2. 晕渲效果可以增强立体感
3. 建议添加指北针和坐标系

三、交互功能
1. 缩放时保持清晰度
2. 鼠标悬停显示海拔信息
3. 支持图层切换（地形/卫星/标准）

四、专业建议
配置LLM API密钥可获得：
- 详细的专业地图设计建议
- 与主流地图的对比分析
- 个性化的优化方案

当前支持的模型提供商：
- OpenAI, DeepSeek, 智谱AI, 通义千问, Moonshot, 硅基流动等
"""

    def _image_to_base64(self, image):
        """
        将PIL图像转换为base64编码
        """
        if isinstance(image, str):
            with open(image, "rb") as f:
                return base64.b64encode(f.read()).decode('utf-8')
        elif isinstance(image, Image.Image):
            buffered = BytesIO()
            image.save(buffered, format="PNG")
            return base64.b64encode(buffered.getvalue()).decode('utf-8')
        elif isinstance(image, bytes):
            return base64.b64encode(image).decode('utf-8')
        return None

    def analyze_terrain_image(self, image, question=None, context=None):
        """
        多模态地形图像分析
        支持输入图像，让模型分析地形特征
        """
        if not self.client:
            return self._default_image_analysis(question, context)
        
        try:
            base64_image = self._image_to_base64(image)
            if not base64_image:
                return self._default_image_analysis(question, context)
            
            system_prompt = """你是一位资深的地理学家和地形分析专家，精通通过地形图像分析区域地理特征。

你的专业能力包括：
1. 从地形图像中识别地形类型（平原、丘陵、山地、高原、盆地等）
2. 分析地形起伏程度和坡度特征
3. 识别水系、植被分布等地理特征
4. 评估地形对人类活动的影响（如无人机起降、建筑选址等）
5. 结合上下文信息提供专业建议

请用中文回答，要求：
- 专业准确，结合图像特征进行分析
- 深入浅出，易于理解
- 提供具体的建议和评估
"""
            
            user_content = []
            
            if context:
                user_content.append({
                    "type": "text",
                    "text": f"以下是相关上下文信息：\n{context}\n"
                })
            
            user_content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{base64_image}"
                }
            })
            
            if question:
                user_content.append({
                    "type": "text",
                    "text": f"\n请分析这张地形图像并回答以下问题：{question}"
                })
            else:
                user_content.append({
                    "type": "text",
                    "text": "\n请详细分析这张地形图像，包括：地形类型、地形特征、可能的地理区域、地形对人类活动的影响等。"
                })
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ]
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=1500
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"多模态图像分析失败: {e}")
            return self._default_image_analysis(question, context)

    def _default_image_analysis(self, question=None, context=None):
        """
        默认图像分析（不依赖AI）
        """
        base_response = """
【地形图像分析】

配置支持多模态的LLM API密钥后，我可以：
1. 分析地形图像中的地形类型和特征
2. 识别水系、植被分布等地理特征
3. 评估地形对无人机起降、建筑选址等的适用性
4. 结合上下文提供专业的地理建议

支持的多模态模型：
- OpenAI GPT-4o / GPT-4 Turbo
- 智谱AI GLM-4V
- 通义千问 VL系列
- 以及其他支持视觉输入的模型
"""
        
        if question:
            return f"""{base_response}

您的问题：{question}

配置LLM API密钥后，我将为您提供详细的分析回答。
"""
        return base_response

    def analyze_drone_landing_sites(self, elevation_data, bounds, radius_km, terrain_image=None):
        """
        专业分析：无人机起降点评估
        根据地形数据分析适合无人机起降的区域
        """
        stats = self._calculate_terrain_stats(elevation_data)
        
        center_lat = (bounds['min_lat'] + bounds['max_lat']) / 2
        center_lng = (bounds['min_lng'] + bounds['max_lng']) / 2
        
        location_info = self._get_location_info(center_lat, center_lng)
        
        landing_analysis = self._evaluate_landing_suitability(stats, location_info, bounds, radius_km)
        
        if not self.client:
            return landing_analysis
        
        try:
            return self._ai_drone_analysis(stats, location_info, bounds, radius_km, landing_analysis, terrain_image)
        except Exception as e:
            print(f"AI无人机分析失败: {e}")
            return landing_analysis

    def _evaluate_landing_suitability(self, stats, location_info, bounds, radius_km):
        """
        评估无人机起降适用性（规则引擎）
        优化：坡度才是关键因素，海拔本身不是决定性因素
        参考：
        - 多旋翼无人机：坡度<5°通常都可以起降
        - 固定翼无人机：需要更长的平坦跑道
        - 海拔4000米以下中国很多地方都有无人机作业
        """
        avg_slope = stats['avg_slope']
        max_slope = stats['max_slope']
        elev_range = stats['elev_range']
        avg_elev = stats['avg_elev']
        terrain_type = stats['terrain_type']
        
        center_lat = (bounds['min_lat'] + bounds['max_lat']) / 2
        center_lng = (bounds['min_lng'] + bounds['max_lng']) / 2
        
        suitability_score = 100
        issues = []
        recommendations = []
        
        if avg_slope > 2.0:
            suitability_score -= 10
            issues.append(f"平均坡度（{avg_slope:.2f}）对固定翼无人机有一定影响")
        if avg_slope > 5.0:
            suitability_score -= 20
            issues.append(f"平均坡度较大（{avg_slope:.2f}），需要寻找更平坦的起降点")
        
        if max_slope > 10.0:
            suitability_score -= 10
            issues.append(f"局部区域坡度较大（最大{max_slope:.2f}），需注意选择起降位置")
        
        if elev_range > 200:
            suitability_score -= 5
            issues.append(f"区域内海拔差较大（{elev_range:.1f}米），地形起伏明显")
        
        if avg_elev > 4000:
            suitability_score -= 20
            issues.append(f"高海拔地区（{avg_elev:.0f}米），空气稀薄，无人机性能会有所下降")
            recommendations.append("建议使用高海拔专用无人机，注意电池性能下降")
        elif avg_elev > 2500:
            suitability_score -= 10
            issues.append(f"较高海拔地区（{avg_elev:.0f}米），需注意空气密度影响")
            recommendations.append("注意高原地区的电池续航可能减少")
        
        terrain_issues = {
            '水域': ("水域区域，不适合无人机起降", -80),
            '极高山/雪峰': ("极高山/雪峰地区，不适合无人机操作", -80),
            '山地': ("山地地形，建议选择平缓区域", -10),
            '低山': ("低山地形，寻找平坦区域即可", -5),
            '中山': ("中山地区，选择合适位置仍可起降", -8),
            '高山': ("高山地区，需谨慎选择", -15),
        }
        
        if terrain_type in terrain_issues:
            if avg_slope < 3.0:
                penalty = terrain_issues[terrain_type][1] // 2
                issues.append(f"{terrain_type}但地形平缓，可寻找合适起降点")
                suitability_score += penalty
            else:
                issue_text, penalty = terrain_issues[terrain_type]
                suitability_score += penalty
                issues.append(issue_text)
        
        favorable_terrain = ['平原', '三角洲', '台地', '高平原', '高原台地', '缓坡']
        if any(ft in terrain_type for ft in favorable_terrain):
            recommendations.append(f"{terrain_type}地形，通常非常适合无人机起降")
            recommendations.append("选择视野开阔、无障碍物的区域即可")
        
        if '丘陵' in terrain_type:
            recommendations.append("丘陵地区，建议寻找山顶、鞍部或开阔山谷等相对平坦区域")
        elif '山' in terrain_type or '高原' in terrain_type:
            recommendations.append(f"{terrain_type}地区，建议在开阔平缓区域起降")
            recommendations.append("注意山谷风等局地气流影响")
        
        recommendations.extend([
            "起降前进行现场勘察，确认地面平整度（多旋翼坡度<5°即可）",
            "检查周围是否有高压线、高层建筑等障碍物",
            "确认风速和气象条件（风速>10m/s建议不飞行）",
            "遵守当地无人机飞行管理规定，远离机场和人口密集区"
        ])
        
        if suitability_score >= 85:
            suitability_level = "非常适合"
        elif suitability_score >= 60:
            suitability_level = "比较适合"
        elif suitability_score >= 40:
            suitability_level = "一般"
        elif suitability_score >= 20:
            suitability_level = "不太适合"
        else:
            suitability_level = "不适合"
        
        analysis = f"""
{'='*60}
                无人机起降点评估报告
{'='*60}

【基本信息】
中心坐标: {center_lat:.4f}°N, {center_lng:.4f}°E
搜索半径: {radius_km} 公里
地理位置: {location_info['region']}
地形类型: {terrain_type}

【地形统计】
平均海拔: {avg_elev:.1f} 米
海拔范围: {stats['min_elev']:.1f}m ~ {stats['max_elev']:.1f}m
海拔差: {elev_range:.1f} 米
平均坡度: {avg_slope:.4f}
最大坡度: {max_slope:.4f}

【适用性评估】
综合评分: {max(0, min(100, int(suitability_score)))} 分
评估等级: {suitability_level}

【潜在问题】
"""
        
        if issues:
            for i, issue in enumerate(issues, 1):
                analysis += f"{i}. {issue}\n"
        else:
            analysis += "未发现明显问题，地形条件良好。\n"
        
        analysis += f"""
【建议事项】
"""
        for i, rec in enumerate(recommendations, 1):
            analysis += f"{i}. {rec}\n"
        
        stats['suitability_score'] = max(0, min(100, int(suitability_score)))
        
        analysis += f"""
{'='*60}
【说明】
此评估基于地形数据自动生成。
配置LLM API密钥可获得更详细的AI智能分析。
{'='*60}
"""
        
        return analysis

    def _ai_drone_analysis(self, stats, location_info, bounds, radius_km, base_analysis, terrain_image=None):
        """
        AI增强的无人机起降分析
        """
        center_lat = (bounds['min_lat'] + bounds['max_lat']) / 2
        center_lng = (bounds['min_lng'] + bounds['max_lng']) / 2
        
        prompt = f"""
你是一位资深的无人机飞行专家和地形分析顾问。你非常了解中国的实际情况：
- 西安（约400米）、兰州（约1500米）、昆明（约1900米）等城市都有大量无人机作业
- 坡度才是关键因素，海拔本身不是决定性因素
- 多旋翼无人机：坡度<5°通常都可以正常起降
- 固定翼无人机：需要更长的平坦跑道（通常坡度<3°）
- 中国有丰富的在各类地形上进行无人机作业的经验

请根据以下数据，对该地区的无人机起降适用性进行专业、务实的分析。

【地理位置】
- 中心坐标: {center_lat:.4f}°N, {center_lng:.4f}°E
- 纬度范围: {bounds['min_lat']:.4f}° 到 {bounds['max_lat']:.4f}°
- 经度范围: {bounds['min_lng']:.4f}° 到 {bounds['max_lng']:.4f}°
- 搜索半径: {radius_km} 公里
- 区域: {location_info['region']}
- 气候: {location_info['climate']}
- 地质背景: {location_info['geological_context']}

【地形数据】
- 最低海拔: {stats['min_elev']:.2f} 米
- 最高海拔: {stats['max_elev']:.2f} 米
- 平均海拔: {stats['avg_elev']:.2f} 米（4000米以下通常都可以作业）
- 海拔差: {stats['elev_range']:.2f} 米
- 平均坡度: {stats['avg_slope']:.4f}（坡度>5才会显著影响起降）
- 最大坡度: {stats['max_slope']:.4f}
- 地形类型: {stats['terrain_type']}

请提供以下方面的专业分析：

1. 【总体适用性评估】
   - 该地区整体是否适合无人机起降？（注意：坡度<5、海拔<4000米通常都适合）
   - 适合哪些类型的无人机（多旋翼/固定翼/垂直起降）？
   - 给出1-100的适用性评分
   - 主要优势和劣势（结合中国实际案例）

2. 【最佳起降区域分析】
   - 根据地形特征，哪些区域最适合起降？
   - 需要避开哪些区域？
   - 具体的地形特征要求（坡度：多旋翼<5°，固定翼<3°）

3. 【风险因素】
   - 地形相关的飞行风险有哪些？（结合坡度分析，不要笼统）
   - 高海拔影响评估（4000米以下主要考虑电池性能）
   - 可能的气象影响（结合地形）

4. 【操作建议】
   - 起降前的准备工作
   - 飞行中的注意事项
   - 应急预案建议

5. 【法规提示】
   - 无人机飞行的一般法规要求
   - 特殊区域（如靠近机场、人口密集区）的注意事项

请用中文回答，要求：
- 专业但实用，符合中国实际
- 结合具体数据，避免笼统判断
- 提供可操作的建议
- 不要因为"高原"或"低山"标签就否定起降可行性
- 总字数控制在800-1200字
"""
        
        try:
            messages = [
                {
                    "role": "system",
                    "content": "你是一位资深的无人机飞行专家、地形分析师和安全顾问。你精通不同类型无人机的飞行特性、地形对飞行的影响，以及无人机操作的最佳实践和安全规范。你的建议需要专业、实用、可操作。"
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
            
            if terrain_image:
                base64_image = self._image_to_base64(terrain_image)
                if base64_image:
                    messages[1]['content'] = [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{base64_image}"
                            }
                        }
                    ]
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=1500
            )
            
            ai_analysis = response.choices[0].message.content
            
            full_analysis = f"""
{'='*60}
            无人机起降点评估报告（AI智能分析）
{'='*60}

【LLM配置】
提供商: {self.provider}
模型: {self.model}

【基本信息】
中心坐标: {center_lat:.4f}°N, {center_lng:.4f}°E
搜索半径: {radius_km} 公里
地理位置: {location_info['region']}
地形类型: {stats['terrain_type']}

{'='*60}
                    AI分析结果
{'='*60}

{ai_analysis}

{'='*60}
【基础评估摘要】
综合评分: {max(0, min(100, int(stats.get('suitability_score', 50))))} 分
平均海拔: {stats['avg_elev']:.1f}m | 海拔差: {stats['elev_range']:.1f}m
平均坡度: {stats['avg_slope']:.4f}

【数据来源说明】
本报告基于地形高程数据生成，AI分析提供专业解读。
配置多模态模型可获得更准确的图像分析结果。
{'='*60}
"""
            
            return full_analysis
            
        except Exception as e:
            print(f"AI无人机分析请求失败: {e}")
            return base_analysis

    def analyze_construction_suitability(self, elevation_data, bounds, radius_km, construction_type='general'):
        """
        专业分析：建筑选址评估
        """
        stats = self._calculate_terrain_stats(elevation_data)
        
        center_lat = (bounds['min_lat'] + bounds['max_lat']) / 2
        center_lng = (bounds['min_lng'] + bounds['max_lng']) / 2
        
        location_info = self._get_location_info(center_lat, center_lng)
        
        construction_types = {
            'general': '一般建筑',
            'residential': '住宅建筑',
            'commercial': '商业建筑',
            'industrial': '工业建筑',
            'infrastructure': '基础设施',
            'agricultural': '农业设施'
        }
        
        base_analysis = self._evaluate_construction_suitability(
            stats, location_info, bounds, radius_km, 
            construction_types.get(construction_type, '一般建筑')
        )
        
        if not self.client:
            return base_analysis
        
        try:
            return self._ai_construction_analysis(
                stats, location_info, bounds, radius_km, 
                construction_types.get(construction_type, '一般建筑'),
                base_analysis
            )
        except Exception as e:
            print(f"AI建筑选址分析失败: {e}")
            return base_analysis

    def _evaluate_construction_suitability(self, stats, location_info, bounds, radius_km, construction_type):
        """
        评估建筑选址适用性（规则引擎）
        优化：坡度是关键因素，海拔本身不是决定性因素
        参考中国实际情况：
        - 西安（约400米）、兰州（约1500米）、昆明（约1900米）等城市都有大规模建设
        """
        avg_slope = stats['avg_slope']
        elev_range = stats['elev_range']
        avg_elev = stats['avg_elev']
        terrain_type = stats['terrain_type']
        
        suitability_score = 100
        issues = []
        recommendations = []
        
        slope_thresholds = {
            'residential': (1.0, 3.0),
            'commercial': (0.8, 2.5),
            'industrial': (0.8, 2.0),
            'infrastructure': (1.5, 4.0),
            'agricultural': (2.0, 5.0),
            'general': (1.2, 3.5)
        }
        
        low_slope, high_slope = slope_thresholds.get(construction_type, slope_thresholds['general'])
        
        if avg_slope > low_slope:
            suitability_score -= 10
            issues.append(f"平均坡度（{avg_slope:.2f}）可能增加部分建设成本")
        if avg_slope > high_slope:
            suitability_score -= 25
            issues.append(f"平均坡度较大（{avg_slope:.2f}），需要更多场地平整工作")
        
        if elev_range > 100:
            suitability_score -= 5
            issues.append(f"区域内海拔差较大（{elev_range:.1f}米），场地规划需考虑竖向设计")
        elif elev_range > 50:
            suitability_score -= 3
            issues.append(f"区域内有一定海拔起伏（{elev_range:.1f}米）")
        
        if avg_elev > 3000:
            suitability_score -= 15
            issues.append(f"高海拔地区（{avg_elev:.0f}米），需考虑高寒气候和材料适应性")
            recommendations.append("高海拔地区建议使用耐低温材料，注意施工季节安排")
        elif avg_elev > 2000:
            suitability_score -= 8
            issues.append(f"较高海拔地区（{avg_elev:.0f}米），需注意气候影响")
            recommendations.append("建议考虑高原地区的特殊气候条件")
        elif avg_elev > 1000:
            suitability_score -= 3
            recommendations.append("中海拔地区（如兰州、昆明等）已有丰富的建筑经验")
        
        terrain_constraints = {
            '水域': ("水域区域，不适合建筑", -80),
            '极高山/雪峰': ("极高山/雪峰地区，不适合建筑", -80),
            '山地': ("山地地形，需选择平缓区域建设", -15),
            '低山': ("低山地形，建议选择平缓台地", -8),
            '中山': ("中山地区，需评估具体选址", -10),
            '高山': ("高山地区，建设条件受限", -20),
        }
        
        if terrain_type in terrain_constraints:
            if avg_slope < 1.0:
                penalty = terrain_constraints[terrain_type][1] // 2
                issues.append(f"{terrain_type}但地形平缓，可通过合理规划适应建设")
                suitability_score += penalty
            else:
                issue_text, penalty = terrain_constraints[terrain_type]
                suitability_score += penalty
                issues.append(issue_text)
        
        favorable_terrain = ['平原', '三角洲', '台地', '高平原', '高原台地', '缓坡']
        if any(ft in terrain_type for ft in favorable_terrain):
            recommendations.append(f"{terrain_type}地形，通常适合各类建筑")
            recommendations.append("建议进行详细地质勘察以确认地基条件")
        
        recommendations.extend([
            "进行详细的工程地质勘察",
            "评估地基承载力和场地稳定性",
            "考虑防洪标准和排水系统规划",
            "遵守当地城乡规划和建筑规范"
        ])
        
        if suitability_score >= 85:
            suitability_level = "非常适合"
        elif suitability_score >= 70:
            suitability_level = "比较适合"
        elif suitability_score >= 50:
            suitability_level = "一般"
        elif suitability_score >= 30:
            suitability_level = "需要特殊规划"
        else:
            suitability_level = "不适合"
        
        center_lat = (bounds['min_lat'] + bounds['max_lat']) / 2
        center_lng = (bounds['min_lng'] + bounds['max_lng']) / 2
        
        analysis = f"""
{'='*60}
                建筑选址评估报告
{'='*60}

【基本信息】
建筑类型: {construction_type}
中心坐标: {center_lat:.4f}°N, {center_lng:.4f}°E
搜索半径: {radius_km} 公里
地理位置: {location_info['region']}
地形类型: {terrain_type}

【地形统计】
平均海拔: {avg_elev:.1f} 米
海拔范围: {stats['min_elev']:.1f}m ~ {stats['max_elev']:.1f}m
海拔差: {elev_range:.1f} 米
平均坡度: {avg_slope:.4f}

【适用性评估】
综合评分: {max(0, min(100, int(suitability_score)))} 分
评估等级: {suitability_level}

【潜在问题】
"""
        
        if issues:
            for i, issue in enumerate(issues, 1):
                analysis += f"{i}. {issue}\n"
        else:
            analysis += "未发现明显地形限制因素。\n"
        
        analysis += f"""
【建议事项】
"""
        for i, rec in enumerate(recommendations, 1):
            analysis += f"{i}. {rec}\n"
        
        analysis += f"""
{'='*60}
【说明】
此评估基于地形数据自动生成。
配置LLM API密钥可获得更详细的AI智能分析。
{'='*60}
"""
        
        return analysis

    def _ai_construction_analysis(self, stats, location_info, bounds, radius_km, construction_type, base_analysis):
        """
        AI增强的建筑选址分析
        """
        center_lat = (bounds['min_lat'] + bounds['max_lat']) / 2
        center_lng = (bounds['min_lng'] + bounds['max_lng']) / 2
        
        prompt = f"""
你是一位资深的中国城市规划师、土木工程师和建筑选址专家。你非常了解中国的实际情况，比如：
- 西安（约400米，黄土高原台地）是中国历史古都，房地产发展非常活跃
- 兰州（约1500米）、昆明（约1900米）等中高海拔城市都有大规模建设
- 坡度才是关键影响因素，海拔本身不是决定性因素
- 中国有丰富的在各类地形上进行建设的工程经验

请根据以下数据，对该地区的{construction_type}选址进行专业、务实的分析。

【地理位置】
- 中心坐标: {center_lat:.4f}°N, {center_lng:.4f}°E
- 区域: {location_info['region']}
- 气候: {location_info['climate']}
- 地质背景: {location_info['geological_context']}

【地形数据】
- 平均海拔: {stats['avg_elev']:.2f} 米（注意：3000米以下在中国都不算高海拔限制）
- 海拔范围: {stats['min_elev']:.2f}m ~ {stats['max_elev']:.2f}m
- 海拔差: {stats['elev_range']:.2f} 米
- 平均坡度: {stats['avg_slope']:.4f}（坡度>3才会显著增加建设成本）
- 最大坡度: {stats['max_slope']:.4f}
- 地形类型: {stats['terrain_type']}

【建筑类型】{construction_type}

请提供以下方面的专业分析：

1. 【总体适用性评估】
   - 该地区是否适合{construction_type}建设？（注意：坡度<3、海拔<3000米通常都适合）
   - 给出1-100的适用性评分
   - 主要优势和劣势（结合中国实际案例）

2. 【地形影响分析】
   - 坡度对建设成本的影响（坡度<1基本无影响，1-3轻微增加，>3才显著）
   - 海拔高度的影响（3000米以下主要考虑气候，不是工程限制）
   - 地形起伏对场地规划的要求

3. 【工程建议】
   - 地基处理建议（结合中国类似城市的经验）
   - 场地平整方案（坡度较小的情况下可能只需少量平整）
   - 排水系统设计建议

4. 【风险评估】
   - 地质灾害风险（结合区域特征分析，不要笼统说地形不好）
   - 气候相关风险
   - 环境保护要求

5. 【成本估算参考】
   - 地形相关的额外成本估算（坡度<1通常增加<5%，1-3增加5-15%）
   - 与平坦地区相比的成本差异（海拔2000米以下成本差异<10%）

请用中文回答，要求：
- 专业但实用，符合中国实际
- 结合具体数据，避免笼统判断
- 提供可操作的建议
- 不要因为"高原"或"低山"标签就否定建设可行性
- 总字数控制在800-1200字
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是一位资深的城市规划师、土木工程师和建筑选址专家。你精通地形对建筑的影响、地基工程、场地规划和成本估算。你的建议需要专业、实用、可操作。"
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=1500
            )
            
            ai_analysis = response.choices[0].message.content
            
            full_analysis = f"""
{'='*60}
            建筑选址评估报告（AI智能分析）
{'='*60}

【LLM配置】
提供商: {self.provider}
模型: {self.model}

【基本信息】
建筑类型: {construction_type}
中心坐标: {center_lat:.4f}°N, {center_lng:.4f}°E
搜索半径: {radius_km} 公里
地理位置: {location_info['region']}
地形类型: {stats['terrain_type']}

{'='*60}
                    AI分析结果
{'='*60}

{ai_analysis}

{'='*60}
【基础评估摘要】
平均海拔: {stats['avg_elev']:.1f}m | 海拔差: {stats['elev_range']:.1f}m
平均坡度: {stats['avg_slope']:.4f}

【数据来源说明】
本报告基于地形高程数据生成，AI分析提供专业解读。
{'='*60}
"""
            
            return full_analysis
            
        except Exception as e:
            print(f"AI建筑选址分析请求失败: {e}")
            return base_analysis

    def analyze_drone_landing_point(self, elevation_grid, bounds, radius_km, lat, lng, point_info, terrain_image=None):
        """
        定点分析：无人机起降点评估
        分析用户在地图上选择的具体点是否适合无人机起降
        """
        location_info = self._get_location_info(lat, lng)
        
        suitability_score = self._evaluate_drone_point_suitability(point_info)
        
        base_analysis = self._generate_drone_point_base_analysis(
            lat, lng, point_info, location_info, radius_km, suitability_score
        )
        
        if not self.client:
            return base_analysis
        
        try:
            return self._ai_drone_point_analysis(
                lat, lng, point_info, location_info, radius_km, suitability_score,
                base_analysis, terrain_image
            )
        except Exception as e:
            print(f"AI无人机定点分析失败: {e}")
            return base_analysis
    
    def _evaluate_drone_point_suitability(self, point_info):
        """
        评估无人机起降点的适用性（规则引擎）
        """
        elevation = point_info['elevation']
        slope = point_info['slope']
        local_avg_slope = point_info['local_avg_slope']
        local_max_slope = point_info['local_max_slope']
        
        suitability_score = 100
        issues = []
        
        if slope > 2.0:
            suitability_score -= 15
            issues.append(f"该点坡度较大（{slope:.2f}），可能影响起降稳定性")
        if slope > 5.0:
            suitability_score -= 30
            issues.append(f"该点坡度过大（{slope:.2f}），不适合作为起降点")
        
        if local_avg_slope > 3.0:
            suitability_score -= 10
            issues.append(f"周边区域平均坡度较大（{local_avg_slope:.2f}）")
        
        if local_max_slope > 10.0:
            suitability_score -= 15
            issues.append(f"周边存在陡坡（最大{local_max_slope:.2f}），需注意飞行安全")
        
        if elevation > 4000:
            suitability_score -= 25
            issues.append(f"高海拔地区（{elevation:.0f}米），空气稀薄，无人机性能下降")
        elif elevation > 2500:
            suitability_score -= 10
            issues.append(f"较高海拔（{elevation:.0f}米），注意电池续航减少")
        
        return {
            'score': max(0, min(100, int(suitability_score))),
            'issues': issues
        }
    
    def _generate_drone_point_base_analysis(self, lat, lng, point_info, location_info, radius_km, suitability):
        """
        生成无人机定点分析的基础报告
        """
        score = suitability['score']
        issues = suitability['issues']
        
        if score >= 85:
            level = "非常适合"
        elif score >= 60:
            level = "比较适合"
        elif score >= 40:
            level = "一般"
        elif score >= 20:
            level = "不太适合"
        else:
            level = "不适合"
        
        analysis = f"""
{'='*60}
            无人机起降点评估报告（定点分析）
{'='*60}

【选点位置】
纬度: {lat:.6f}°N
经度: {lng:.6f}°E
地理位置: {location_info['region']}

【选点地形数据】
海拔高度: {point_info['elevation']:.1f} 米
该点坡度: {point_info['slope']:.4f}

【周边区域数据】
局部最低海拔: {point_info['local_min_elev']:.1f} 米
局部最高海拔: {point_info['local_max_elev']:.1f} 米
局部平均海拔: {point_info['local_avg_elev']:.1f} 米
局部平均坡度: {point_info['local_avg_slope']:.4f}
局部最大坡度: {point_info['local_max_slope']:.4f}

【适用性评估】
综合评分: {score} 分
评估等级: {level}

【潜在问题】
"""
        
        if issues:
            for i, issue in enumerate(issues, 1):
                analysis += f"{i}. {issue}\n"
        else:
            analysis += "该点地形条件良好，未发现明显问题。\n"
        
        analysis += f"""
【建议事项】
1. 起降前进行现场勘察，确认地面实际平整度
2. 检查周围是否有高压线、高层建筑等障碍物
3. 确认风速和气象条件（风速>10m/s建议不飞行）
4. 遵守当地无人机飞行管理规定，远离机场和人口密集区
5. 注意该点周边地形，评估起降航线的安全性

{'='*60}
【说明】
此评估基于选点的地形数据自动生成。
配置LLM API密钥可获得更详细的AI智能分析。
{'='*60}
"""
        
        return analysis
    
    def _ai_drone_point_analysis(self, lat, lng, point_info, location_info, radius_km, suitability, base_analysis, terrain_image=None):
        """
        AI增强的无人机定点分析
        """
        score = suitability['score']
        issues = suitability['issues']
        
        prompt = f"""
你是一位资深的无人机飞行专家和地形分析师。请根据以下定点数据，对用户选择的具体位置进行无人机起降适用性评估。

【选点位置】
- 坐标: {lat:.6f}°N, {lng:.6f}°E
- 区域: {location_info['region']}
- 气候: {location_info['climate']}
- 地质背景: {location_info['geological_context']}

【选点详细数据】
- 该点海拔: {point_info['elevation']:.1f} 米
- 该点坡度: {point_info['slope']:.4f}（坡度<5通常适合多旋翼起降）

【周边局部区域数据】
- 局部海拔范围: {point_info['local_min_elev']:.1f}m ~ {point_info['local_max_elev']:.1f}m
- 局部平均海拔: {point_info['local_avg_elev']:.1f}m
- 局部平均坡度: {point_info['local_avg_slope']:.4f}
- 局部最大坡度: {point_info['local_max_slope']:.4f}

【基础评估】
- 综合评分: {score} 分（满分100）
- 识别的潜在问题: {issues if issues else '无'}

请提供以下方面的专业分析：

1. 【总体评估】
   - 这个具体位置是否适合作为无人机起降点？
   - 适合哪些类型的无人机（多旋翼/固定翼/垂直起降）？
   - 给出1-100的适用性评分和理由

2. 【地形详细分析】
   - 该点坡度对起降的具体影响
   - 周边地形是否会对飞行安全构成威胁
   - 是否存在视线遮挡或障碍物风险

3. 【海拔影响评估】
   - 当前海拔对无人机性能的具体影响
   - 电池续航可能减少的百分比估算
   - 需要特别注意的操作事项

4. 【操作建议】
   - 起降时的具体注意事项
   - 建议的飞行高度和航线规划
   - 应急预案建议

5. 【替代建议】
   - 如果该点不太适合，建议在周边哪些区域寻找替代点
   - 什么样的地形特征更适合起降

请用中文回答，要求：
- 专业但实用，符合中国实际
- 结合具体数据，避免笼统判断
- 提供可操作的建议
- 总字数控制在800-1200字
"""
        
        try:
            messages = [
                {
                    "role": "system",
                    "content": "你是一位资深的无人机飞行专家、地形分析师和安全顾问。你精通不同类型无人机的飞行特性、地形对飞行的影响，以及无人机操作的最佳实践和安全规范。"
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
            
            if terrain_image:
                base64_image = self._image_to_base64(terrain_image)
                if base64_image:
                    messages[1]['content'] = [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{base64_image}"
                            }
                        }
                    ]
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=1500
            )
            
            ai_analysis = response.choices[0].message.content
            
            full_analysis = f"""
{'='*60}
        无人机起降点评估报告（AI智能分析-定点）
{'='*60}

【LLM配置】
提供商: {self.provider}
模型: {self.model}

【选点位置】
纬度: {lat:.6f}°N
经度: {lng:.6f}°E
地理位置: {location_info['region']}

{'='*60}
                    AI分析结果
{'='*60}

{ai_analysis}

{'='*60}
【基础评估摘要】
综合评分: {score} 分
该点海拔: {point_info['elevation']:.1f}m | 该点坡度: {point_info['slope']:.4f}
局部平均坡度: {point_info['local_avg_slope']:.4f}

【数据来源说明】
本报告基于选点的地形高程数据生成，AI分析提供专业解读。
{'='*60}
"""
            
            return full_analysis
            
        except Exception as e:
            print(f"AI无人机定点分析请求失败: {e}")
            return base_analysis
    
    def analyze_construction_point(self, elevation_grid, bounds, radius_km, lat, lng, point_info, construction_type):
        """
        定点分析：建筑选址评估
        分析用户在地图上选择的具体点是否适合建筑选址
        """
        location_info = self._get_location_info(lat, lng)
        
        suitability_score = self._evaluate_construction_point_suitability(point_info, construction_type)
        
        base_analysis = self._generate_construction_point_base_analysis(
            lat, lng, point_info, location_info, radius_km, construction_type, suitability_score
        )
        
        if not self.client:
            return base_analysis
        
        try:
            return self._ai_construction_point_analysis(
                lat, lng, point_info, location_info, radius_km, construction_type, suitability_score,
                base_analysis
            )
        except Exception as e:
            print(f"AI建筑定点分析失败: {e}")
            return base_analysis
    
    def _evaluate_construction_point_suitability(self, point_info, construction_type):
        """
        评估建筑选址点的适用性（规则引擎）
        """
        elevation = point_info['elevation']
        slope = point_info['slope']
        local_avg_slope = point_info['local_avg_slope']
        local_max_slope = point_info['local_max_slope']
        
        suitability_score = 100
        issues = []
        
        slope_thresholds = {
            'residential': (1.0, 3.0),
            'commercial': (0.8, 2.5),
            'industrial': (0.8, 2.0),
            'infrastructure': (1.5, 4.0),
            'agricultural': (2.0, 5.0),
            'general': (1.2, 3.5)
        }
        
        low_slope, high_slope = slope_thresholds.get(construction_type, slope_thresholds['general'])
        
        if slope > low_slope:
            suitability_score -= 10
            issues.append(f"该点坡度（{slope:.2f}）可能增加建设成本")
        if slope > high_slope:
            suitability_score -= 25
            issues.append(f"该点坡度较大（{slope:.2f}），需要较多场地平整工作")
        
        if local_avg_slope > low_slope + 1.0:
            suitability_score -= 10
            issues.append(f"周边区域平均坡度较大（{local_avg_slope:.2f}），场地规划较复杂")
        
        if local_max_slope > 10.0:
            suitability_score -= 15
            issues.append(f"周边存在陡坡（最大{local_max_slope:.2f}），可能存在地质风险")
        
        if elevation > 3000:
            suitability_score -= 20
            issues.append(f"高海拔地区（{elevation:.0f}米），需考虑高寒气候和材料适应性")
        elif elevation > 2000:
            suitability_score -= 8
            issues.append(f"较高海拔（{elevation:.0f}米），注意气候影响")
        
        return {
            'score': max(0, min(100, int(suitability_score))),
            'issues': issues
        }
    
    def _generate_construction_point_base_analysis(self, lat, lng, point_info, location_info, radius_km, construction_type, suitability):
        """
        生成建筑定点分析的基础报告
        """
        construction_types = {
            'general': '一般建筑',
            'residential': '住宅建筑',
            'commercial': '商业建筑',
            'industrial': '工业建筑',
            'infrastructure': '基础设施',
            'agricultural': '农业设施'
        }
        type_name = construction_types.get(construction_type, '一般建筑')
        
        score = suitability['score']
        issues = suitability['issues']
        
        if score >= 85:
            level = "非常适合"
        elif score >= 70:
            level = "比较适合"
        elif score >= 50:
            level = "一般"
        elif score >= 30:
            level = "需要特殊规划"
        else:
            level = "不适合"
        
        analysis = f"""
{'='*60}
            建筑选址评估报告（定点分析）
{'='*60}

【选点位置】
纬度: {lat:.6f}°N
经度: {lng:.6f}°E
地理位置: {location_info['region']}
建筑类型: {type_name}

【选点地形数据】
海拔高度: {point_info['elevation']:.1f} 米
该点坡度: {point_info['slope']:.4f}

【周边区域数据】
局部最低海拔: {point_info['local_min_elev']:.1f} 米
局部最高海拔: {point_info['local_max_elev']:.1f} 米
局部平均海拔: {point_info['local_avg_elev']:.1f} 米
局部平均坡度: {point_info['local_avg_slope']:.4f}
局部最大坡度: {point_info['local_max_slope']:.4f}

【适用性评估】
综合评分: {score} 分
评估等级: {level}

【潜在问题】
"""
        
        if issues:
            for i, issue in enumerate(issues, 1):
                analysis += f"{i}. {issue}\n"
        else:
            analysis += "该点地形条件良好，未发现明显问题。\n"
        
        analysis += f"""
【建议事项】
1. 进行详细的工程地质勘察，确认地基承载力
2. 评估场地稳定性和可能的地质灾害风险
3. 考虑防洪标准和排水系统规划
4. 进行竖向设计，合理利用地形高差
5. 遵守当地城乡规划和建筑规范
6. 评估周边地形对施工和交通的影响

{'='*60}
【说明】
此评估基于选点的地形数据自动生成。
配置LLM API密钥可获得更详细的AI智能分析。
{'='*60}
"""
        
        return analysis
    
    def _ai_construction_point_analysis(self, lat, lng, point_info, location_info, radius_km, construction_type, suitability, base_analysis):
        """
        AI增强的建筑定点分析
        """
        construction_types = {
            'general': '一般建筑',
            'residential': '住宅建筑',
            'commercial': '商业建筑',
            'industrial': '工业建筑',
            'infrastructure': '基础设施',
            'agricultural': '农业设施'
        }
        type_name = construction_types.get(construction_type, '一般建筑')
        
        score = suitability['score']
        issues = suitability['issues']
        
        prompt = f"""
你是一位资深的城市规划师、土木工程师和建筑选址专家。请根据以下定点数据，对用户选择的具体位置进行{type_name}选址适用性评估。

【选点位置】
- 坐标: {lat:.6f}°N, {lng:.6f}°E
- 区域: {location_info['region']}
- 气候: {location_info['climate']}
- 地质背景: {location_info['geological_context']}

【选点详细数据】
- 该点海拔: {point_info['elevation']:.1f} 米
- 该点坡度: {point_info['slope']:.4f}（坡度<1基本无影响，1-3轻微增加成本，>3才显著）

【周边局部区域数据】
- 局部海拔范围: {point_info['local_min_elev']:.1f}m ~ {point_info['local_max_elev']:.1f}m
- 局部平均海拔: {point_info['local_avg_elev']:.1f}m
- 局部平均坡度: {point_info['local_avg_slope']:.4f}
- 局部最大坡度: {point_info['local_max_slope']:.4f}

【建筑类型】{type_name}

【基础评估】
- 综合评分: {score} 分（满分100）
- 识别的潜在问题: {issues if issues else '无'}

请提供以下方面的专业分析：

1. 【总体评估】
   - 这个具体位置是否适合{type_name}建设？
   - 给出1-100的适用性评分和理由
   - 主要优势和劣势

2. 【地形影响分析】
   - 该点坡度对建设成本的具体影响估算（坡度<1通常增加<5%，1-3增加5-15%）
   - 周边地形对场地规划的要求
   - 竖向设计的建议方案

3. 【海拔影响评估】
   - 当前海拔对建筑设计的具体影响
   - 材料选择建议
   - 施工季节安排建议

4. 【工程建议】
   - 地基处理的建议方案
   - 场地平整的工程量估算
   - 排水系统设计建议

5. 【风险评估】
   - 可能的地质灾害风险（结合区域特征）
   - 气候相关风险
   - 环境保护要求

6. 【成本估算参考】
   - 与平坦地区相比的成本差异百分比
   - 主要额外成本项

请用中文回答，要求：
- 专业但实用，符合中国实际
- 结合具体数据，避免笼统判断
- 提供可操作的建议
- 总字数控制在800-1200字
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是一位资深的城市规划师、土木工程师和建筑选址专家。你精通地形对建筑的影响、地基工程、场地规划和成本估算。"
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=1500
            )
            
            ai_analysis = response.choices[0].message.content
            
            full_analysis = f"""
{'='*60}
        建筑选址评估报告（AI智能分析-定点）
{'='*60}

【LLM配置】
提供商: {self.provider}
模型: {self.model}

【选点位置】
纬度: {lat:.6f}°N
经度: {lng:.6f}°E
地理位置: {location_info['region']}
建筑类型: {type_name}

{'='*60}
                    AI分析结果
{'='*60}

{ai_analysis}

{'='*60}
【基础评估摘要】
综合评分: {score} 分
该点海拔: {point_info['elevation']:.1f}m | 该点坡度: {point_info['slope']:.4f}
局部平均坡度: {point_info['local_avg_slope']:.4f}

【数据来源说明】
本报告基于选点的地形高程数据生成，AI分析提供专业解读。
{'='*60}
"""
            
            return full_analysis
            
        except Exception as e:
            print(f"AI建筑定点分析请求失败: {e}")
            return base_analysis
    
    def generate_context_summary(self, result_data):
        """
        从结果数据生成上下文摘要，用于问答
        """
        if not result_data:
            return ""
        
        center = result_data.get('center', {})
        elevation_stats = result_data.get('elevation_stats', {})
        terrain_analysis = result_data.get('terrain_analysis', '')
        
        summary = f"""
【当前分析区域信息】
- 中心坐标: 纬度 {center.get('lat', 'N/A')}, 经度 {center.get('lng', 'N/A')}
- 搜索半径: {result_data.get('radius', 'N/A')} 公里

【地形统计】
- 最低海拔: {elevation_stats.get('min', 'N/A'):.1f} 米
- 最高海拔: {elevation_stats.get('max', 'N/A'):.1f} 米
- 平均海拔: {elevation_stats.get('mean', 'N/A'):.1f} 米
- 海拔差: {elevation_stats.get('range', 'N/A'):.1f} 米
"""
        
        if terrain_analysis:
            summary += f"""
【地形分析摘要】
{terrain_analysis[:500]}...
"""
        
        return summary
