import torch
from PIL import Image
from mark_utils import WatermarkUtils
# 添加 einops 兼容性处理
try:
    from einops import rearrange, repeat
except ImportError:
    # 兼容旧版本 einops
    try:
        from einops.layers.torch import Rearrange
        def rearrange(x, pattern, **kwargs):
            return Rearrange(pattern, **kwargs)(x)
        def repeat(x, pattern, **kwargs):
            return x.repeat(kwargs.get('repeat', 1))
    except ImportError:
        # 如果 einops 不可用，定义空函数
        def rearrange(x, pattern, **kwargs):
            return x
        def repeat(x, pattern, **kwargs):
            return x

class TextWatermarker:
    """文本水印嵌入与检测类"""
    
    def __init__(self, model_path, model_name="llava", device="cuda"):
        self.device = device
        self.model_name = model_name
        # 初始化参数
        class Params:
            def __init__(self):
                self.model_path = model_path
                self.model_name = model_name
                self.similarity_scheme = "cosine"
        self.params = Params()
        # 初始化工具类
        self.utils = WatermarkUtils(self.params)
        # 初始化模型和处理器
        self.model, self.processor = self.utils.init_model()
        # 初始化 logits 处理器和检测器
        self.logits_processor = self.utils.init_logits_processor(self.model, self.processor)
        self.detector = self.utils.init_detector(self.model, self.processor)
    
    def generate_watermarked_text(self, image, question, seed):
        """生成带水印的文本"""
        # 获取输入
        inputs = self.utils.get_inputs(self.model, self.processor, image, question)
        # 刷新 logits 处理器
        cls_feature = self.utils.get_cls_feature(self.model, self.processor, inputs, image)
        self.logits_processor.refresh_cls(cls_feature)
        # 使用种子作为特征
        self.logits_processor.refresh_msg(seed)
        # 生成带水印的文本
        watermarked_response = self.utils.generate_responses(
            self.model, self.processor, inputs, self.logits_processor
        )
        return watermarked_response
    
    def detect_watermark(self, text, image, seed):
        """检测文本中的水印"""
        # 刷新检测器
        inputs = self.utils.get_inputs(self.model, self.processor, image, "")
        cls_feature = self.utils.get_cls_feature(self.model, self.processor, inputs, image)
        self.detector.refresh_logits_processor(input_embeddings=seed, cls_feature=cls_feature)
        # 检测水印
        is_watermarked, z_score = self.detector.detect_watermark(text, image)
        return is_watermarked, z_score