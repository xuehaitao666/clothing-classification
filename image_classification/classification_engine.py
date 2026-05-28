__all__ = ['test_epoch']
import torch

# 定义一次测试的函数,返回评价指标（损失值,准确率）
def test_epoch(model, test_loader, loss, device):
    model.eval()
    total_loss = 0      # 累加测试总损失
    correct_num = 0     # 累加预测正确数量
    test_num = 0        # 测试集总样本数
    with torch.no_grad():
        for input, target in test_loader:
            input, target = input.to(device), target.to(device)
            output = model(input)
            loss_value = loss(output, target)
            total_loss += loss_value.item() * input.size(0)     # 按样本数量求加权和
            test_num += input.size(0)
            # 统计本批次预测准确个数
            pred = output.argmax(dim=1)
            correct_num += pred.eq(target).sum().item()
    # 计算测试的平均损失和准确率
    test_loss = total_loss / test_num
    accuracy = correct_num / test_num
    return test_loss, accuracy
