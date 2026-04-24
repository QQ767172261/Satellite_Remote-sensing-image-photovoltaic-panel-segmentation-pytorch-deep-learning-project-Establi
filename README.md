卫星/遥感图像光伏板分割 U2Net算法实现 pytorch深度学习项目
基于U-Net架构（具体为U2Net）的卫星/遥感图像光伏板分割项目
@[toc]
以下文字及代码仅供参考。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f6f8c19fa652484db74cffcc020d5f58.png)


采用的卫星图像光伏板分割数据集，有三个子集，分别是训练集、验证集和测试集，其中训练集包含1419个图像，验证集177个，测试集178个，图像文件格式为bmp

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0b6bcd4c59c0489b9221bc4b32396d1f.png)

1

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fba9dd36da094b219f2a269f03fea868.png)
基于U-Net架构（具体为U2Net）的卫星/遥感图像光伏板分割项目的完整实现流程。

介绍数据集准备、模型训练、评估和推理代码，以及如何构建一个可运行的项目。

---

### **标题：基于U2Net的卫星图像光伏板分割系统**

---

### **1. 项目依赖**

创建一个名为`requirements.txt`的文件，包含所有需要的依赖库：

```txt
torch==1.12.0
torchvision==0.13.0
opencv-python-headless
numpy
matplotlib
scikit-image
tqdm
```

安装依赖：

```bash
pip install -r requirements.txt
```

---

### **2. 数据集准备**

#### 数据集结构示例

同学，我说的是假设，，假设   
假设你的数据集已经按照训练集、验证集和测试集划分，并且每个子集包含图像和对应的掩码（mask）。数据集结构如下：

```
solar_panel_dataset/
├── train/
│   ├── images/
│   │   ├── img1.bmp
│   │   └── ...
│   └── masks/
│       ├── mask1.bmp
│       └── ...
├── val/
│   ├── images/
│   │   ├── img501.bmp
│   │   └── ...
│   └── masks/
│       ├── mask501.bmp
│       └── ...
└── test/
    ├── images/
    │   ├── img601.bmp
    │   └── ...
    └── masks/
        ├── mask601.bmp
        └── ...
```

#### 数据预处理

我们需要定义一个自定义的数据加载器来读取图像和掩码：

```python
import os
import cv2
import numpy as np
from torch.utils.data import Dataset, DataLoader

class SolarPanelDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.images[idx].replace(".bmp", "_mask.bmp"))
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = np.expand_dims(mask, axis=-1)  # Add channel dimension

        if self.transform:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]

        image = image.transpose(2, 0, 1).astype(np.float32) / 255.0  # Normalize to [0, 1]
        mask = mask.astype(np.float32) / 255.0  # Binary mask (0 or 1)
        return image, mask
```

---

### **3. 模型定义**

使用U2Net作为分割模型。以下是简化版的U2Net实现：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class U2Net(nn.Module):
    def __init__(self, in_ch=3, out_ch=1):
        super(U2Net, self).__init__()
        self.stage1 = RSU7(in_ch, 32, 64)
        self.stage2 = RSU6(64, 32, 128)
        self.stage3 = RSU5(128, 64, 256)
        self.stage4 = RSU4(256, 128, 512)
        self.stage5 = RSU4F(512, 256, 512)
        self.stage6 = RSU4F(512, 256, 512)

        self.side1 = nn.Conv2d(64, out_ch, 3, padding=1)
        self.side2 = nn.Conv2d(128, out_ch, 3, padding=1)
        self.side3 = nn.Conv2d(256, out_ch, 3, padding=1)
        self.side4 = nn.Conv2d(512, out_ch, 3, padding=1)
        self.side5 = nn.Conv2d(512, out_ch, 3, padding=1)
        self.side6 = nn.Conv2d(512, out_ch, 3, padding=1)

        self.outconv = nn.Conv2d(6, out_ch, 1)

    def forward(self, x):
        hx = x
        # Stage 1-6
        hx1 = self.stage1(hx)
        hx = F.max_pool2d(hx1, 2)
        hx2 = self.stage2(hx)
        hx = F.max_pool2d(hx2, 2)
        hx3 = self.stage3(hx)
        hx = F.max_pool2d(hx3, 2)
        hx4 = self.stage4(hx)
        hx = F.max_pool2d(hx4, 2)
        hx5 = self.stage5(hx)
        hx = F.max_pool2d(hx5, 2)
        hx6 = self.stage6(hx)

        # Side outputs
        d1 = self.side1(hx1)
        d2 = F.interpolate(self.side2(hx2), scale_factor=2, mode='bilinear', align_corners=True)
        d3 = F.interpolate(self.side3(hx3), scale_factor=4, mode='bilinear', align_corners=True)
        d4 = F.interpolate(self.side4(hx4), scale_factor=8, mode='bilinear', align_corners=True)
        d5 = F.interpolate(self.side5(hx5), scale_factor=16, mode='bilinear', align_corners=True)
        d6 = F.interpolate(self.side6(hx6), scale_factor=32, mode='bilinear', align_corners=True)

        d0 = self.outconv(torch.cat((d1, d2, d3, d4, d5, d6), 1))
        return F.sigmoid(d0), F.sigmoid(d1), F.sigmoid(d2), F.sigmoid(d3), F.sigmoid(d4), F.sigmoid(d5), F.sigmoid(d6)

# RSU blocks (simplified)
class RSU7(nn.Module):
    def __init__(self, in_ch=3, mid_ch=12, out_ch=3):
        super(RSU7, self).__init__()
        self.conv_in = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv_mid = nn.Conv2d(out_ch, mid_ch, 3, padding=1)
        self.conv_out = nn.Conv2d(mid_ch, out_ch, 3, padding=1)

    def forward(self, x):
        hx = x
        hx = self.conv_in(hx)
        hx = self.conv_mid(hx)
        hx = self.conv_out(hx)
        return hx
```

---

### **4. 模型训练**

编写训练脚本：

```python
import torch.optim as optim
from torch.utils.data import DataLoader

def train_model(model, train_loader, val_loader, epochs=50, lr=5e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)[0]
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {train_loss/len(train_loader):.4f}")

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)[0]
                loss = criterion(outputs, masks)
                val_loss += loss.item()
        print(f"Validation Loss: {val_loss/len(val_loader):.4f}")

    torch.save(model.state_dict(), "u2net_solar.pth")
```

---

### **5. 推理代码**

编写推理代码以测试单张图像：

```python
import matplotlib.pyplot as plt

def predict_image(model, image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (256, 256))
    image_tensor = torch.tensor(image.transpose(2, 0, 1)).unsqueeze(0).float() / 255.0
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        output = model(image_tensor)[0].cpu().numpy()[0][0]

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(image)
    plt.subplot(1, 2, 2)
    plt.title("Segmentation Mask")
    plt.imshow(output, cmap="gray")
    plt.show()
```

---

### **6. 运行项目**

1. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```

2. 训练模型：
   ```python
   train_loader = DataLoader(SolarPanelDataset("train/images", "train/masks"), batch_size=4, shuffle=True)
   val_loader = DataLoader(SolarPanelDataset("val/images", "val/masks"), batch_size=4, shuffle=False)
   model = U2Net()
   train_model(model, train_loader, val_loader)
   ```

3. 测试模型：
   ```python
   model = U2Net()
   model.load_state_dict(torch.load("u2net_solar.pth"))
   predict_image(model, "test/images/img601.bmp")
   ```

---

、从数据准备、模型定义、训练到推理的完整实现流程。通过这个流程，你可以有效地使用U2Net模型完成卫星图像中的光伏板分割任务。

仅供参考，我的同学们。
