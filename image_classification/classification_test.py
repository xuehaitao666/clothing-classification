import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from IPython.core.pylabtools import figsize
from torch.utils.data import DataLoader
from classification_data import create_dataset
from classification_config import *
from classification_model import Classifier
from classification_engine import test_epoch

# 定义测试函数
def test(model, test_loader, device):
    model.eval()
    model.to(device)

    # 1. 获取测试集的一个批次数据
    data_iter = iter(test_loader)
    images, labels = next(data_iter)

    # 2. 前向传播，推理测试
    with torch.no_grad():
        images = images.to(device)
        outputs= model(images)
        print("输出预测标签形状为：" , outputs.shape)

    # 3. 数据转换
    images = images.permute(0, 2, 3, 1).cpu().numpy()
    preds = outputs.argmax(dim=1).cpu().numpy()

    fig,axes = plt.subplots(1,10,figsize = (25,4),sharex=True,sharey=True)
    for i in range(10):
        axes[i].imshow(images[i])
        axes[i].axis('off')
        print(f"{i+1}-label:{labels[i]}")
        class_pred = classification_names[preds[i]]
        print(f"{i+1}-pred{preds[i]}, 预测分类:{class_pred}")
        print()

    plt.show()

# 测试主流程
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 1. 创建数据集
    train_dataset, test_dataset = create_dataset()
    print(len(train_dataset))
    print(len(test_dataset))
    print("=============1. 数据集创建完成==================")

    # 2. 定义数据集加载器
    test_loader = DataLoader(test_dataset, TEST_BATCH_SIZE)
    print("=============2. 数据加载器创建完成==================")

    # 3. 定义模型，并从文件中加载好训练好的参数
    loaded_classifier = Classifier()
    model_state_dict = torch.load(CLASSIFIER_MODEL_NAME,map_location=device)
    loaded_classifier.load_state_dict(model_state_dict)
    print("=============3. 模型加载完成==================")

    # 4. 测试
    print("=============4. 测试结果如下==================")
    test(loaded_classifier,test_loader,device)

    test_loss, test_acc = test_epoch(loaded_classifier,test_loader,loss = nn.CrossEntropyLoss(),device = device)
    print("测试集平均误差：", test_loss)
    print("测试机准确率：", test_acc)