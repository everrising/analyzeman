import os
from dotenv import load_dotenv

load_dotenv()

LLM_PROVIDERS = {
    'openai': {
        'base_url': 'https://api.openai.com/v1',
        'default_model': 'gpt-3.5-turbo',
        'models': ['gpt-3.5-turbo', 'gpt-4', 'gpt-4-turbo', 'gpt-4o']
    },
    'deepseek': {
        'base_url': 'https://api.deepseek.com/v1',
        'default_model': 'deepseek-chat',
        'models': ['deepseek-chat', 'deepseek-coder', 'deepseek-reasoner']
    },
    'zhipu': {
        'base_url': 'https://open.bigmodel.cn/api/paas/v4',
        'default_model': 'glm-4',
        'models': ['glm-4', 'glm-4-air', 'glm-4-flash', 'glm-3-turbo']
    },
    'qwen': {
        'base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
        'default_model': 'qwen-plus',
        'models': ['qwen-turbo', 'qwen-plus', 'qwen-max', 'qwen-long']
    },
    'moonshot': {
        'base_url': 'https://api.moonshot.cn/v1',
        'default_model': 'moonshot-v1-8k',
        'models': ['moonshot-v1-8k', 'moonshot-v1-32k', 'moonshot-v1-128k']
    },
    'siliconflow': {
        'base_url': 'https://api.siliconflow.cn/v1',
        'default_model': 'deepseek-ai/DeepSeek-V2.5',
        'models': ['deepseek-ai/DeepSeek-V2.5', 'Qwen/Qwen2.5-72B-Instruct', 'meta-llama/Llama-3.1-70B-Instruct']
    },
    'openrouter': {
        'base_url': 'https://openrouter.ai/api/v1',
        'default_model': 'openai/gpt-3.5-turbo',
        'models': []
    },
    'local': {
        'base_url': 'http://localhost:11434/v1',
        'default_model': 'llama3',
        'models': []
    },
    'custom': {
        'base_url': '',
        'default_model': '',
        'models': []
    }
}

class Config:
    GOOGLE_MAPS_API_KEY = os.getenv('GOOGLE_MAPS_API_KEY', '')
    BAIDU_MAPS_API_KEY = os.getenv('BAIDU_MAPS_API_KEY', '')
    
    LLM_API_KEY = os.getenv('LLM_API_KEY', '')
    LLM_PROVIDER = os.getenv('LLM_PROVIDER', 'openai').lower()
    LLM_BASE_URL = os.getenv('LLM_BASE_URL', '')
    LLM_MODEL = os.getenv('LLM_MODEL', '')
    
    @staticmethod
    def get_llm_config():
        provider = Config.LLM_PROVIDER
        provider_config = LLM_PROVIDERS.get(provider, LLM_PROVIDERS['openai'])
        
        base_url = Config.LLM_BASE_URL or provider_config['base_url']
        model = Config.LLM_MODEL or provider_config['default_model']
        api_key = Config.LLM_API_KEY
        
        return {
            'provider': provider,
            'api_key': api_key,
            'base_url': base_url,
            'model': model,
            'available_models': provider_config['models']
        }
    
    @staticmethod
    def is_llm_available():
        return bool(Config.get_llm_config()['api_key'])
    
    DEFAULT_ZOOM = 12
    DEFAULT_MAP_SOURCE = 'google'
    OUTPUT_DIR = 'output'
    TEMP_DIR = 'temp'
    
    TERRAIN_COLORS = {
        'water': (0, 0, 255),
        'forest': (34, 139, 34),
        'grassland': (124, 185, 124),
        'desert': (210, 180, 140),
        'mountain': (139, 69, 19),
        'snow': (255, 250, 250),
        'urban': (128, 128, 128),
    }
    
    ELEVATION_LEVELS = [
        (-9999, 0, 'water'),
        (0, 100, 'coastal'),
        (100, 500, 'lowland'),
        (500, 1000, 'foothills'),
        (1000, 2000, 'mountains'),
        (2000, 4000, 'high_mountains'),
        (4000, 9999, 'snow_peaks'),
    ]
    
    CACHE_ENABLED = os.getenv('CACHE_ENABLED', 'true').lower() == 'true'
    CACHE_MAX_SIZE = int(os.getenv('CACHE_MAX_SIZE', '100'))
    CACHE_TTL = int(os.getenv('CACHE_TTL', '3600'))
