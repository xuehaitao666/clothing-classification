import torch
from torch import optim,nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from common.engine import train_epoch
from classification_engine import test_epoch

from classification_config import *
from classification_data import create_dataset
from classification_model import Classifier
from common.utils import seed_everything

# 训练主流程
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seed_everything(SEED)

    # 1. 创建数据集
    train_dataset, val_dataset = create_dataset()
    print(len(train_dataset))
    print(len(val_dataset))
    print("=============1. 数据集创建完成==================")

    # 2. 定义数据集加载器
    train_loader = DataLoader(train_dataset, TRAIN_BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, VAL_BATCH_SIZE)
    print("=============2. 数据加载器创建完成==================")

    # 3. 定义模型，损失函数和优化器
    classifier = Classifier()
    classifier.to(device)

    loss = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(classifier.parameters(), lr=LEARNING_RATE)
    print("=============3. 模型创建完成==================")

    # 4. 训练模型
    # 定义最小验证误差，用于判断是否保存模型
    min_val_loss = float("inf")

    for epoch in tqdm(range(EPOCHS)):
        train_loss = train_epoch(classifier,train_loader,loss,optimizer,device)
        print(f"Epoch {epoch+1}/{EPOCHS}, Train Loss: {train_loss}")
        val_loss, val_acc= test_epoch(classifier,val_loader,loss,device)
        print(f"Epoch {epoch+1}/{EPOCHS}, Val Loss: {val_loss}, Val Acc: {val_acc}")

        if(val_loss < min_val_loss):
            print("验证损失减小，保存模型...")
            torch.save(classifier.state_dict(),CLASSIFIER_MODEL_NAME)
            min_val_loss = val_loss
        else:
            print("验证损失没有减小，不保存模型")

    print("=============4. 模型训练完成==================")
    print("最终验证损失为：", min_val_loss)
