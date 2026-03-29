import sys
import os

# 获取项目根目录（tools的父目录）
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# 同时将 lib 目录也添加到路径
lib_path = os.path.join(project_root, 'lib')
sys.path.insert(0, lib_path)

import cv2
import torch
import numpy as np

# 现在可以导入 lib 下的模块
from lib.models import get_seg_model
from lib.config import update_config, config


def test_single_image(model, image_path, output_path):
    """测试单张图像并保存结果"""
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取图像: {image_path}")
        return False

    h, w = image.shape[:2]
    print(f"图像尺寸: {w}x{h}")

    # 预处理（调整到模型输入尺寸）
    input_size = (256, 256)  # 与训练时一致
    image_resized = cv2.resize(image, (input_size[1], input_size[0]))

    # 归一化（与训练时一致）
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image_normalized = (image_resized / 255.0 - mean) / std

    # 转换为 tensor
    input_tensor = torch.from_numpy(image_normalized).permute(2, 0, 1).unsqueeze(0).float().cuda()

    # 预测
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        pred = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()

    # 恢复原始尺寸
    pred_resized = cv2.resize(pred.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

    # 统计前景像素
    fg_pixels = np.sum(pred_resized == 1)
    fg_ratio = fg_pixels / (h * w) * 100
    print(f"预测前景像素: {fg_pixels} ({fg_ratio:.2f}%)")

    # 可视化：背景=黑色，前景=红色
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    vis[pred_resized == 1] = [0, 0, 255]  # 前景为红色（BGR格式）

    # 叠加原图（半透明效果）
    overlay = cv2.addWeighted(image, 0.6, vis, 0.4, 0)

    # 保存结果
    cv2.imwrite(output_path, overlay)
    print(f"结果已保存: {output_path}")

    # 也保存原始预测mask（0和255）
    mask_path = output_path.replace('.jpg', '_mask.png').replace('.png', '_mask.png')
    cv2.imwrite(mask_path, pred_resized * 255)  # 0->0, 1->255
    print(f"Mask已保存: {mask_path}")

    return True


if __name__ == '__main__':
    # ========== 配置路径 ==========
    # 配置文件路径（相对于项目根目录）
    cfg_file = os.path.join(project_root, 'train_1650.yaml')
    model_file = os.path.join(project_root, 'output/cityscapes/train_1650/final_state.pth')
    test_image = "F:/data2/images/test/img_0003.png"
    output_image = os.path.join(project_root, 'result.jpg')
    # ==============================

    print(f"项目根目录: {project_root}")
    print(f"配置文件: {cfg_file}")

    # 检查文件是否存在
    print("\n检查文件...")
    if not os.path.exists(cfg_file):
        print(f"❌ 配置文件不存在: {cfg_file}")
        sys.exit(1)
    else:
        print(f"✅ 配置文件: {cfg_file}")

    if not os.path.exists(model_file):
        print(f"❌ 模型文件不存在: {model_file}")
        # 尝试查找其他可能的模型文件
        model_dir = os.path.join(project_root, 'output/cityscapes/train_1650')
        if os.path.exists(model_dir):
            print(f"   {model_dir} 目录下的文件:")
            for f in os.listdir(model_dir):
                print(f"     - {f}")
        sys.exit(1)
    else:
        print(f"✅ 模型文件: {model_file}")

    if not os.path.exists(test_image):
        print(f"❌ 测试图像不存在: {test_image}")
        sys.exit(1)
    else:
        print(f"✅ 测试图像: {test_image}")

    # 加载配置
    print("\n加载配置...")
    update_config(cfg_file)

    # 创建模型
    print("创建模型...")
    model = get_seg_model(config).cuda()

    # 加载权重
    print(f"加载模型权重...")
    checkpoint = torch.load(model_file)

    # 处理不同的保存格式
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
        print("✅ 加载 state_dict 格式")
    elif 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
        print("✅ 加载 model 格式")
    else:
        model.load_state_dict(checkpoint)
        print("✅ 加载直接权重格式")

    print("模型加载成功！")

    # 测试单张图像
    print(f"\n开始测试: {test_image}")
    success = test_single_image(model, test_image, output_image)

    if success:
        print(f"\n✅ 完成！结果保存在: {output_image}")
    else:
        print("\n❌ 测试失败")