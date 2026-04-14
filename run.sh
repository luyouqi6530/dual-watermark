#!/bin/bash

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