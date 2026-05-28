# 服装图像分类 / 去噪 / 相似商品检索

一个基于 PyTorch 和 Flask 的服装视觉小项目，包含三项核心能力：

- 服装图像分类
- 图像去噪
- 相似商品检索

项目同时提供训练脚本、测试脚本和一个简单的 Web 演示页面，适合作为课程项目、深度学习练手项目或简历项目原型。

## 项目功能

### 1. 服装图像分类
- 输入服装图片
- 经过 CNN 模型预测商品类别
- 当前代码中定义了 5 个类别：
  - 上衣
  - 鞋
  - 包
  - 下身衣物
  - 手表

相关代码：
- [image_classification/classification_model.py](image_classification/classification_model.py)
- [image_classification/classification_train.py](image_classification/classification_train.py)
- [image_classification/classification_test.py](image_classification/classification_test.py)

### 2. 图像去噪
- 对输入图片在线添加噪声
- 使用卷积自编码器重建干净图像
- 支持测试时可视化噪声图、输出图和目标图

相关代码：
- [image_denoising/denoising_model.py](image_denoising/denoising_model.py)
- [image_denoising/denoising_train.py](image_denoising/denoising_train.py)
- [image_denoising/denoising_test.py](image_denoising/denoising_test.py)

### 3. 相似商品检索
- 使用卷积编码器提取图像特征
- 将编码后的特征展平为 embedding
- 使用 `sklearn.neighbors.NearestNeighbors` 基于余弦距离进行 Top-K 检索

相关代码：
- [image_similarity/similarity_model.py](image_similarity/similarity_model.py)
- [image_similarity/similarity_train.py](image_similarity/similarity_train.py)
- [image_similarity/similarity_test.py](image_similarity/similarity_test.py)
- [image_similarity/similarity_engine.py](image_similarity/similarity_engine.py)

### 4. Web 页面演示
- 上传图片
- 展示去噪结果
- 展示分类结果
- 返回相似商品图片

相关代码：
- [web/web_app.py](web/web_app.py)
- [web/templates/index.html](web/templates/index.html)

## 项目结构

```text
.
├── common
│   ├── dataset/                  # 图片数据
│   ├── fashion-labels.csv        # 分类标签
│   ├── engine.py                 # 通用训练/测试逻辑
│   └── utils.py                  # 工具函数
├── image_classification          # 分类模块
├── image_denoising               # 去噪模块
├── image_similarity              # 相似检索模块
├── test                          # Notebook 与测试资源
├── web                           # Flask + HTML 页面
├── main.py                       # 默认示例入口
└── README.md
```

## 技术栈

- Python
- PyTorch
- torchvision
- scikit-learn
- pandas
- numpy
- Pillow
- matplotlib
- Flask

## 模型与方法

### 分类模型
一个轻量 CNN，主要包含：

- `Conv2d`
- `ReLU`
- `MaxPool2d`
- `Flatten`
- `Linear`

默认输入尺寸：
- `3 x 64 x 64`

默认输出类别数：
- `5`

### 去噪模型
一个卷积自编码器，主要包含：

- Encoder：`Conv2d + ReLU + MaxPool2d`
- Decoder：`ConvTranspose2d + ReLU + Conv2d + Sigmoid`

默认输入尺寸：
- `3 x 68 x 68`

### 相似检索模型
一个卷积编码器 + 解码器结构，其中检索阶段主要使用编码器输出特征：

- 编码器输出形状：`256 x 2 x 2`
- 展平后 embedding 维度：`1024`
- 检索方法：`NearestNeighbors`
- 距离度量：`cosine`
- 默认返回：Top-5

## 数据与配置

当前代码中能直接确认的信息：

- 图像数量：仓库中的 `common/dataset` 目录下约 `24853` 张图片
- 标签文件：`common/fashion-labels.csv`
- 分类类别数：`5`

主要配置文件：

- [image_classification/classification_config.py](image_classification/classification_config.py)
- [image_denoising/denoising_config.py](image_denoising/denoising_config.py)
- [image_similarity/similarity_config.py](image_similarity/similarity_config.py)

默认训练超参数：

- 分类：
  - `epochs = 20`
  - `batch_size = 32`
  - `learning_rate = 1e-3`
- 去噪：
  - `epochs = 30`
  - `batch_size = 32`
  - `learning_rate = 1e-3`
  - `noise_ratio = 0.5`
- 相似检索：
  - `epochs = 30`
  - `batch_size = 32`
  - `learning_rate = 1e-3`

## 运行说明

### 1. 安装依赖

项目里当前没有提供 `requirements.txt`，你可以先手动安装常用依赖：

```bash
pip install torch torchvision scikit-learn pandas numpy pillow matplotlib flask tqdm
```

### 2. 修改数据路径

当前配置文件中部分路径写成了绝对路径，例如：

- `/root/datasets/pro1_dataset`
- `/root/workspace/pro1/common/fashion-labels.csv`

如果你要在本地或 GitHub 克隆后的环境中运行，需要先按你的机器路径修改下面这些文件中的配置：

- `image_classification/classification_config.py`
- `image_denoising/denoising_config.py`
- `image_similarity/similarity_config.py`
- `web/web_app.py`

### 3. 训练模型

分类训练：

```bash
python image_classification/classification_train.py
```

去噪训练：

```bash
python image_denoising/denoising_train.py
```

相似检索训练与 embedding 生成：

```bash
python image_similarity/similarity_train.py
```

### 4. 测试模型

分类测试：

```bash
python image_classification/classification_test.py
```

去噪测试：

```bash
python image_denoising/denoising_test.py
```

相似图片检索测试：

```bash
python image_similarity/similarity_test.py
```

### 5. 启动 Web 页面

```bash
cd web
python web_app.py
```

默认端口：

```text
http://127.0.0.1:9000
```

## 模型输出文件

训练后代码会生成或读取以下文件：

- `classifier.pt`
- `denoiser.pt`
- `encoder.pt`
- `decoder.pt`
- `embeddings.npy`

如果这些文件不存在，测试脚本和 Web 页面通常无法直接运行。

## 当前项目特点

- 有完整的数据读取、训练、验证、测试流程
- 包含分类、去噪、相似检索三个视觉任务
- 支持模型保存与加载
- 提供简单的前后端演示页面

## 当前项目限制

- 暂未提供 `requirements.txt` 或 `pyproject.toml`
- 部分路径为绝对路径，迁移环境前需要手动修改
- 仓库中未附带完整训练产物
- 当前 README 不包含现成准确率、MSE、召回率等实验结果

## 适合写进简历的方向

- 基于 PyTorch 的服装图像分类
- 基于卷积自编码器的图像去噪
- 基于深度特征 embedding 的相似商品检索
- Flask Web 端多模型联调与展示

## 后续可补充

如果你准备把项目长期维护在 GitHub，建议后续补充：

- `requirements.txt`
- 运行截图
- 模型结构图
- 实验结果表格
- 分类准确率 / 去噪 MSE / 检索命中率等指标

