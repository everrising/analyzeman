import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')
    GOOGLE_MAPS_API_KEY = os.getenv('GOOGLE_MAPS_API_KEY', '')
    BAIDU_MAPS_API_KEY = os.getenv('BAIDU_MAPS_API_KEY', '')
    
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
