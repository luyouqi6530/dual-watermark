import os
import argparse
from tqdm import tqdm
import torch
from PIL import Image
import pandas as pd

from utils.watermark_seed import WatermarkSeedGenerator
from utils.image_watermark import ImageWatermarker
from utils.text_watermark import TextWatermarker
from utils.cross_modal_detector import CrossModalDetector

def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json_path", type=str, default="dataset/amber/query_generative.json")
    parser.add_argument("--image_dir", type=str, default="dataset/amber/image")
    parser.add_argument("--model_path", type=str, default="path/to/model")
    parser.add_argument("--image_generator_card", type=str, default="cards/uvit-h_distseal.yaml")
    parser.add_argument("--image_decoder_card", type=str, default="cards/dc-ae-f64c128_base.yaml")
    parser.add_argument("--image_detector_card", type=str, default="cards/detector_dc-ae.yaml")
    parser.add_argument("--model_name", type=str, default="llava")
    parser.add_argument("--range_num", type=int, default=10)
    return parser

def main():
    parser = get_parser()
    args = parser.parse_args()
    
    # 初始化各模块
    seed_generator = WatermarkSeedGenerator()
    image_watermarker = ImageWatermarker(
        args.image_generator_card,
        args.image_decoder_card,
        args.image_detector_card
    )
    text_watermarker = TextWatermarker(args.model_path, args.model_name)
    cross_detector = CrossModalDetector(image_watermarker, text_watermarker)
    
    # 加载数据集
    df = pd.read_json(args.json_path)
    
    # 处理数据
    for i in tqdm(range(min(args.range_num, len(df)))):
        row = df.iloc[i]
        image_id = row['image']
        image_path = os.path.join(args.image_dir, image_id)
        image = Image.open(image_path)
        question = row['query']
        
        # 生成水印种子
        seed = seed_generator.generate_seed(image_id=image_id, text_id=str(i))
        
        # 生成带水印的图像
        # 注意：这里需要根据实际模型调整输入格式
        # 示例中使用 ImageNet 标签，实际应用中可能需要其他输入
        labels = torch.tensor([0]).to("cuda")  # 示例标签
        watermarked_image = image_watermarker.generate_watermarked_image(labels, seed)
        
        # 生成带水印的文本
        watermarked_text = text_watermarker.generate_watermarked_text(image, question, seed)
        
        # 跨模态检测
        # 从图像检测
        image_watermark = cross_detector.detect_from_image(watermarked_image)
        # 从文本检测
        text_watermark, z_score = cross_detector.detect_from_text(watermarked_text, image, seed)
        
        # 输出结果
        print(f"Image: {image_id}")
        print(f"Generated text: {watermarked_text}")
        print(f"Watermark detected from image: {image_watermark}")
        print(f"Watermark detected from text: {text_watermark}, Z-score: {z_score}")
        print("-" * 50)

if __name__ == "__main__":
    main()