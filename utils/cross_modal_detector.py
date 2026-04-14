class CrossModalDetector:
    """跨模态水印检测类"""
    
    def __init__(self, image_watermarker, text_watermarker):
        self.image_watermarker = image_watermarker
        self.text_watermarker = text_watermarker
    
    def detect_from_image(self, images):
        """从图像中检测水印"""
        return self.image_watermarker.detect_watermark(images)
    
    def detect_from_text(self, text, image, seed):
        """从文本中检测水印"""
        return self.text_watermarker.detect_watermark(text, image, seed)