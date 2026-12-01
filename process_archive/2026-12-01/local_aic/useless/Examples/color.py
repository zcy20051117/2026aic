# -*- coding: utf-8 -*-
"""
Created on Tue Sep  8 18:08:29 2026

@author: 张晨昱
"""

# -*- coding: utf-8 -*-

from PIL import Image
import numpy as np
import os

# =========================
# 路径
# =========================
image_dir = "Examples/images"
mask_dir = "Examples/masks"

color_dir = "Examples/color_masks"
overlay_dir = "Examples/overlay_masks"

os.makedirs(color_dir, exist_ok=True)
os.makedirs(overlay_dir, exist_ok=True)

# =========================
# 颜色表
# =========================
COLOR_MAP = {
    0: (0, 0, 0),          # Ignore
    1: (128, 128, 128),    # Background
    2: (255, 0, 0),        # Building
    3: (255, 255, 255),    # Road
    4: (0, 0, 255),        # Water
    5: (165, 42, 42),      # Barren
    6: (0, 255, 0),        # Vegetation
    7: (255, 255, 0),      # Agricultural
    8: (255, 0, 255),      # Vehicle
}

alpha = 0.45

# =========================
# 遍历所有 mask
# =========================
mask_files = sorted(os.listdir(mask_dir))

for filename in mask_files:

    # 只处理图片文件
    if not filename.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
        continue

    image_path = os.path.join(image_dir, filename)
    mask_path = os.path.join(mask_dir, filename)

    # 如果找不到同名原图
    if not os.path.exists(image_path):
        print(f"跳过：找不到对应原图 {filename}")
        continue

    print(f"\n正在处理: {filename}")

    # =========================
    # 读取原图
    # =========================
    image = np.array(
        Image.open(image_path).convert("RGB")
    )

    # =========================
    # 读取 mask
    # =========================
    mask = np.array(
        Image.open(mask_path)
    )

    if mask.ndim == 3:
        mask = mask[:, :, 0]

    print("类别:", np.unique(mask))

    # 检查尺寸
    if image.shape[:2] != mask.shape[:2]:
        print(
            f"跳过：尺寸不一致 "
            f"image={image.shape[:2]}, "
            f"mask={mask.shape[:2]}"
        )
        continue

    # =========================
    # 生成彩色 mask
    # =========================
    color_mask = np.zeros(
        (mask.shape[0], mask.shape[1], 3),
        dtype=np.uint8
    )

    for class_id, color in COLOR_MAP.items():
        color_mask[mask == class_id] = color

    # =========================
    # 保存彩色 mask
    # =========================
    name, ext = os.path.splitext(filename)

    color_output = os.path.join(
        color_dir,
        f"{name}_color.png"
    )

    Image.fromarray(color_mask).save(color_output)

    # =========================
    # 生成 overlay
    # =========================
    overlay = (
        image.astype(np.float32) * (1 - alpha)
        + color_mask.astype(np.float32) * alpha
    )

    overlay = np.clip(
        overlay,
        0,
        255
    ).astype(np.uint8)

    overlay_output = os.path.join(
        overlay_dir,
        f"{name}_overlay.png"
    )

    Image.fromarray(overlay).save(overlay_output)

    print("彩色 mask:", color_output)
    print("叠加结果:", overlay_output)

print("\n全部处理完成！")