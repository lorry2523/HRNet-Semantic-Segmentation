import os
import sys
import cv2
import torch
import numpy as np

# ========== 请修改以下路径 ==========
cfg_file = r'F:\Strain_Project\HRNet-Semantic-Segmentation\experiments\cityscapes\train_1650.yaml'
model_file = r'F:\Strain_Project\HRNet-Semantic-Segmentation\output\cityscapes\train_1650\final_state.pth'
test_image = r'F:\data2\images\test\img_0003.png'
output_mask = r'pred_mask.png'
output_overlay = r'pred_overlay.jpg'
# ===================================

# 添加项目路径
sys.path.insert(0, r'F:\Strain_Project\HRNet-Semantic-Segmentation')
sys.path.insert(0, r'F:\Strain_Project\HRNet-Semantic-Segmentation\lib')

from config import config, update_config
import models

# 模拟命令行参数
class Args:
    def __init__(self):
        self.cfg = cfg_file
        self.opts = []

args = Args()

# 加载配置
print("加载配置...")
update_config(config, args)

# 创建模型
print("创建模型...")
model = eval('models.' + config.MODEL.NAME + '.get_seg_model')(config)
model = model.cuda()
model.eval()

# 加载权重（完全复制官方 test.py 中的加载方式）
print("加载模型权重...")
pretrained_dict = torch.load(model_file)
if 'state_dict' in pretrained_dict:
    pretrained_dict = pretrained_dict['state_dict']

# 去除 'model.' 前缀，并只保留当前模型需要的键
model_dict = model.state_dict()
pretrained_dict = {k[6:] if k.startswith('model.') else k: v
                   for k, v in pretrained_dict.items()
                   if (k[6:] if k.startswith('model.') else k) in model_dict}
model_dict.update(pretrained_dict)
model.load_state_dict(model_dict)

# 读取图像
print("读取图像...")
image = cv2.imread(test_image)
if image is None:
    print(f"错误：无法读取图像 {test_image}")
    sys.exit(1)

h, w = image.shape[:2]
print(f"原始尺寸: {w} x {h}")

# 预处理（与官方验证一致）
input_h, input_w = config.TEST.IMAGE_SIZE
image_resized = cv2.resize(image, (input_w, input_h), interpolation=cv2.INTER_LINEAR)

mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])
image_norm = (image_resized / 255.0 - mean) / std

input_tensor = torch.from_numpy(image_norm).permute(2, 0, 1).unsqueeze(0).float().cuda()

# 推理
print("推理中...")
with torch.no_grad():
    output = model(input_tensor)
    pred = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()

# 恢复原始尺寸
pred_resized = cv2.resize(pred.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

# 保存 mask
cv2.imwrite(output_mask, pred_resized * 255)
print(f"Mask 已保存: {output_mask}")

# 保存叠加图（红色前景）
vis = np.zeros((h, w, 3), dtype=np.uint8)
vis[pred_resized == 1] = [0, 0, 255]  # BGR 红色
overlay = cv2.addWeighted(image, 0.6, vis, 0.4, 0)
cv2.imwrite(output_overlay, overlay)
print(f"叠加图已保存: {output_overlay}")

fg_pixels = np.sum(pred_resized == 1)
print(f"前景像素: {fg_pixels} / {h*w} ({fg_pixels/(h*w)*100:.4f}%)")
print("完成！")