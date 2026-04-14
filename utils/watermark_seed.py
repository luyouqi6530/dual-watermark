import torch
import hashlib

class WatermarkSeedGenerator:
    """生成水印种子的类"""
    
    def __init__(self, seed_length=16):
        self.seed_length = seed_length
    
    def generate_seed(self, image_id=None, text_id=None):
        """生成唯一的水印种子"""
        # 组合图像ID和文本ID生成唯一种子
        combined_id = f"{image_id}_{text_id}" if image_id and text_id else str(torch.randint(0, 1000000, (1,)).item())
        # 使用哈希函数生成固定长度的种子
        hash_obj = hashlib.sha256(combined_id.encode())
        seed = torch.tensor([int(hash_obj.hexdigest()[i*2:i*2+2], 16) for i in range(self.seed_length)], dtype=torch.float32)
        return seed.unsqueeze(0)