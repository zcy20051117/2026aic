# -*- coding: utf-8 -*-
"""
Created on Fri Sep 18 20:14:48 2026

@author: 张晨昱
"""

import os
import json
import numpy as np
from PIL import Image, ImageDraw

# 类别名称 -> 类别ID
LABEL_MAP = {
    "Ignore": 0,
    "Background": 1,
    "Building": 2,
    "Road": 3,
    "Water": 4,
    "Barren": 5,
    "Vegetation": 6,
    "Agricultural": 7,
    "Vehicle": 8,
}

json_dir = r"D:\aic\gptlabel\result"
mask_dir = r"D:\aic\gptlabel\submit"

os.makedirs(mask_dir, exist_ok=True)

for file_name in os.listdir(json_dir):
    if not file_name.endswith(".json"):
        continue

    json_path = os.path.join(json_dir, file_name)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 获取原图大小
    height = data["imageHeight"]
    width = data["imageWidth"]

    # 默认整张图先设为 Background=1
    mask = Image.new("L", (width, height), color=1)
    draw = ImageDraw.Draw(mask)

    for shape in data["shapes"]:
        label = shape["label"]

        if label not in LABEL_MAP:
            print(f"未知类别: {label}, 文件: {file_name}")
            continue

        class_id = LABEL_MAP[label]

        # LabelMe polygon 点
        points = shape["points"]
        points = [(int(x), int(y)) for x, y in points]

        # 填充整个多边形
        draw.polygon(points, fill=class_id)

    output_name = os.path.splitext(file_name)[0] + ".png"
    output_path = os.path.join(mask_dir, output_name)

    mask.save(output_path)

    print(f"已生成: {output_path}")