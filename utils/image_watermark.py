import torch
from distseal.loader import load_generator, load_decoder, load_detector

class ImageWatermarker:
    """图像水印嵌入与检测类"""
    
    def __init__(self, generator_card, decoder_card, detector_card, device="cuda"):
        self.device = device
        # 加载模型
        self.generator = load_generator(generator_card, device=device)
        self.decoder = load_decoder(decoder_card, device=device)
        self.detector, self.secret_msg = load_detector(detector_card, device=device)
    
    def generate_watermarked_image(self, labels, seed):
        """生成带水印的图像"""
        # 生成潜在表示
        if hasattr(self.generator, 'generate'):
            latent_samples = self.generator.generate(labels)
        else:
            raise NotImplementedError("Generator does not support generate method")
        
        # 解码为图像
        images = self.decoder.decode(latent_samples)
        images = torch.clamp(127.5 * images + 128.0, 0, 255).to(dtype=torch.uint8).cpu()
        return images
    
    def detect_watermark(self, images):
        """检测图像中的水印"""
        # 预处理图像
        images = images.to(self.device) / 255.0
        # 检测水印
        msg_pred = self.detector.detect_watermark(images)
        return msg_pred