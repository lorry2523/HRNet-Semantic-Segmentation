import os
import cv2
import numpy as np
import torch
from .base_dataset import BaseDataset


class Cityscapes(BaseDataset):
    def __init__(self, root, list_path, num_samples=None, num_classes=2,
                 multi_scale=True, flip=True, ignore_label=-1, base_size=512,
                 crop_size=(256, 256), downsample_rate=1, scale_factor=16,
                 mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):

        super(Cityscapes, self).__init__(
            ignore_label, base_size, crop_size,
            downsample_rate, scale_factor, mean, std, )

        self.root = root
        self.num_classes = num_classes
        self.multi_scale = multi_scale
        self.flip = flip
        self.image_set = 'train' if 'train' in list_path else 'val'
        self.img_dir = os.path.join(self.root, self.image_set, 'images')
        self.mask_dir = os.path.join(self.root, self.image_set, 'masks')

        self.img_list = [os.path.splitext(f)[0] for f in os.listdir(self.img_dir) if
                         f.lower().endswith(('.jpg', '.png'))]
        self.files = self.img_list
        self.num_samples = len(self.files)

        # 计算强力类别权重
        self.class_weights = self._compute_strong_weights()
        print(f"==> [{self.image_set}] 加载成功: {self.num_samples} 张图")
        print(f"类别权重: {self.class_weights}")

    def _compute_strong_weights(self):
        """针对超小前景计算强力权重"""
        class_counts = np.zeros(self.num_classes)

        for name in self.img_list:
            mask_path = os.path.join(self.mask_dir, name + '.png')
            if not os.path.exists(mask_path):
                continue
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue

            mask = mask.astype(np.int64)
            mask[mask > 0] = 1

            for cls in range(self.num_classes):
                class_counts[cls] += np.sum(mask == cls)

        # 计算频率
        total_pixels = np.sum(class_counts)
        class_freq = class_counts / total_pixels

        # 方法1：逆频率加权 + 强力系数
        # 前景权重 = (总像素/前景像素) / 2  # 给予强力权重
        # 背景权重 = 1
        bg_weight = 1.0
        fg_weight = (total_pixels / (class_counts[1] + 1e-10)) / 2  # 除以2避免权重过大

        # 限制最大权重，避免数值不稳定
        fg_weight = min(fg_weight, 100.0)

        weights = torch.tensor([bg_weight, fg_weight], dtype=torch.float)

        print(f"前景像素统计: {class_counts[1]}")
        print(f"背景/前景比例: {class_counts[0] / class_counts[1]:.1f}:1")
        print(f"前景权重: {fg_weight:.2f}")

        return weights

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        name = self.img_list[index]
        img_path = os.path.join(self.img_dir, name + '.jpg')
        if not os.path.exists(img_path):
            img_path = os.path.join(self.img_dir, name + '.png')

        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        label_path = os.path.join(self.mask_dir, name + '.png')
        label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            image = np.zeros((self.crop_size[0], self.crop_size[1], 3), np.uint8)
        if label is None:
            label = np.zeros((image.shape[0], image.shape[1]), np.uint8)

        # 将前景统一转为类别1
        label = label.astype(np.int64)
        label[label > 0] = 1

        # 图像保持原始0-255范围
        image, label = self.gen_sample(image, label, self.multi_scale, self.flip)

        return image.copy(), label.copy(), np.array(image.shape), name