# 双模态水印项目：结合 DistSeal 与 VLA-Mark

## 项目简介

本项目结合了 DistSeal 和 VLA-Mark 两个水印框架，实现了同时为图像和文本添加水印的能力，并支持通过单一模态（图像或文本）完成溯源。

## 技术架构

- **水印种子生成模块**：生成唯一的水印种子
- **图像水印嵌入模块**：基于 DistSeal 在图像中嵌入水印
- **文本水印嵌入模块**：基于 VLA-Mark 在文本中嵌入水印
- **跨模态检测模块**：支持从单一模态中检测水印

## 安装依赖

```bash
# 创建虚拟环境
conda create -n dual_watermark python=3.11
conda activate dual_watermark

# 安装依赖
pip install -r requirements.txt

# 安装 DistSeal
cd path/to/distseal
pip install -e .

# 安装 VLA-Mark
cd path/to/VLA-mark
pip install -r requirements.txt
```

## 数据集准备

使用 AMBER 数据集进行测试：

```bash
# 创建数据集目录
mkdir -p dataset/amber/image

# 下载查询文件
curl -o dataset/amber/query_generative.json https://raw.githubusercontent.com/junyangwang0410/AMBER/master/data/query/query_generative.json

# 下载图像（按照 AMBER 数据集说明）
```

## 运行项目

```bash
# 设置环境变量
export PYTHONPATH=$PYTHONPATH:deps

# 运行主脚本
python dual_watermark.py \
    --json_path dataset/amber/query_generative.json \
    --image_dir dataset/amber/image \
    --model_path path/to/model \
    --image_generator_card cards/uvit-h_distseal.yaml \
    --image_decoder_card cards/dc-ae-f64c128_base.yaml \
    --image_detector_card cards/detector_dc-ae.yaml \
    --model_name llava \
    --range_num 10
```

## 项目结构
