# -*- coding: utf-8 -*-
"""
Created on Sat Sep 19 18:51:54 2026

@author: 张晨昱
"""

# -*- coding: utf-8 -*-
"""
Created on Tue Sep  8 18:08:29 2026

@author: 张晨昱
"""

from PIL import Image, ImageDraw, ImageFont
import numpy as np
import os
from scipy import ndimage

# =========================
# 路径
# =========================
image_dir = r"D:\aic\dataset\train\train\images"
mask_dir = r"D:\aic\dataset\train\train\masks"

color_dir = r"D:\aic\dataset\checktrain\color_masks"
overlay_dir = r"D:\aic\dataset\checktrain\overlay_masks"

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
# 标注参数
# =========================
MIN_REGION_AREA = 20   # 小于这个面积的连通区域不标，避免太密；如果你想全标，可改成 1
TEXT_COLOR = (255, 255, 255)
STROKE_COLOR = (0, 0, 0)
STROKE_WIDTH = 2
FONT_SIZE = 18

def get_font(size=18):
    """
    尝试加载一个常见字体，失败则退回默认字体
    """
    for font_name in ["arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(font_name, size)
        except:
            pass
    return ImageFont.load_default()

font = get_font(FONT_SIZE)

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

    # 转为 PIL，准备写字
    overlay_pil = Image.fromarray(overlay)
    draw = ImageDraw.Draw(overlay_pil)

    # =========================
    # 在每个连通区域中心标类别编号
    # =========================
    for class_id in COLOR_MAP.keys():

        class_mask = (mask == class_id).astype(np.uint8)

        if class_mask.sum() == 0:
            continue

        # 连通域标记
        labeled, num_features = ndimage.label(class_mask)

        if num_features == 0:
            continue

        # 找每个连通域
        objects = ndimage.find_objects(labeled)

        for region_idx, slc in enumerate(objects, start=1):
            if slc is None:
                continue

            region = (labeled[slc] == region_idx)
            area = int(region.sum())

            # 过滤太小的碎片区域，避免文字过密
            if area < MIN_REGION_AREA:
                continue

            # 计算局部中心，再还原到全图坐标
            cy, cx = ndimage.center_of_mass(region)
            cy += slc[0].start
            cx += slc[1].start

            x = int(round(cx))
            y = int(round(cy))

            text = str(class_id)

            # 在中心写类别编号
            draw.text(
                (x, y),
                text,
                font=font,
                fill=TEXT_COLOR,
                stroke_width=STROKE_WIDTH,
                stroke_fill=STROKE_COLOR,
                anchor="mm"   # 以中心对齐
            )

    overlay_output = os.path.join(
        overlay_dir,
        f"{name}_overlay.png"
    )

    overlay_pil.save(overlay_output)

    print("彩色 mask:", color_output)
    print("叠加结果:", overlay_output)

print("\n全部处理完成！")