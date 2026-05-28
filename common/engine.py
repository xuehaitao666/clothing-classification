__all__ = ['train_epoch', 'test_epoch']
import torch

# 定义一个轮次epoch训练的函数
def train_epoch(model, train_loader, loss, optimizer,device):
    model.train()

    total_loss = 0  # 记录累计训练损失
    for input, target in train_loader:
        input, target = input.to(device), target.to(device)
        output = model(input)
        loss_value = loss(output, target)
        loss_value.backward()
        optimizer.step()
        optimizer.zero_grad()
        # 累加当前轮次损失
        total_loss += loss_value.item()
    # 返回本轮次训练平均损失
    return total_loss / len(train_loader)


# 定义一次测试的函数,返回评价指标（损失值）
def test_epoch(model, test_loader, loss, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for input, target in test_loader:
            input, target = input.to(device), target.to(device)
            output = model(input)
            loss_value = loss(output, target)
            total_loss += loss_value.item()

    # 计算测试的平均损失
    test_loss = total_loss / len(test_loader)
    return test_loss
