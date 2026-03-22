import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader


class LSTMModel(nn.Module):
    """
    LSTM模型用于时间序列预测
    """
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.2):
        super(LSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        print("测试一下其他的效果")
        print("测试")
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 全连接层
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        # 初始化隐藏状态和细胞状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # LSTM前向传播
        out, _ = self.lstm(x, (h0, c0))
        
        # 取最后一个时间步的输出
        out = out[:, -1, :]
        
        # 全连接层
        out = self.fc(out)
        
        return out


class TimeSeriesDataset(Dataset):
    """
    时间序列数据集
    """
    def __init__(self, data, seq_length):
        self.data = data
        self.seq_length = seq_length

    def __len__(self):
        return len(self.data) - self.seq_length
    
    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_length]
        y = self.data[idx + self.seq_length]
        return torch.FloatTensor(x), torch.FloatTensor([y])


def train_lstm(model, train_loader, num_epochs, learning_rate, device):
    """
    训练LSTM模型
    """
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            # 前向传播
            output = model(data)
            loss = criterion(output, target)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            avg_loss = total_loss / len(train_loader)
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.6f}')


def predict(model, data, seq_length, device):
    """
    使用模型进行预测
    """
    model.eval()
    with torch.no_grad():
        data = torch.FloatTensor(data).unsqueeze(0).to(device)
        output = model(data)
    return output.cpu().numpy()


def main():
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # 生成示例数据（正弦波）
    t = np.linspace(0, 100, 1000)
    data = np.sin(t) + np.random.normal(0, 0.1, len(t))
    
    # 数据归一化
    data_mean = np.mean(data)
    data_std = np.std(data)
    data_normalized = (data - data_mean) / data_std
    
    # 超参数
    seq_length = 50
    input_size = 1
    hidden_size = 64
    num_layers = 2
    output_size = 1
    batch_size = 32
    num_epochs = 100
    learning_rate = 0.001
    
    # 创建数据集和数据加载器
    dataset = TimeSeriesDataset(data_normalized, seq_length)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # 初始化模型
    model = LSTMModel(input_size, hidden_size, num_layers, output_size).to(device)
    print(model)
    
    # 训练模型
    print('\n开始训练...')
    train_lstm(model, train_loader, num_epochs, learning_rate, device)
    
    # 预测示例
    print('\n进行预测...')
    test_seq = data_normalized[:seq_length]
    prediction = predict(model, test_seq, seq_length, device)
    prediction = prediction * data_std + data_mean  # 反归一化
    
    print(f'预测值: {prediction[0][0]:.4f}')
    print(f'实际值: {data[seq_length]:.4f}')
    
    # 保存模型
    torch.save(model.state_dict(), 'lstm_model.pth')
    print('\n模型已保存到 lstm_model.pth')


if __name__ == '__main__':
    main()
