import torch
import torch.nn as nn

class Generator(nn.Module):
    """
    生成器模块
    将解码器输出转换为词汇表上的概率分布
    """
    def __init__(self, embed_dim, output_size):
        """
        初始化生成器
        
        Args:
            embed_dim: 嵌入维度
            output_size: 输出大小（通常是词汇表大小）
        """
        super().__init__()

        # 线性层：将嵌入维度映射到词汇表大小
        self.linear = nn.Linear(embed_dim, output_size)
        # LogSoftmax层：生成对数概率分布
        self.softmax = nn.LogSoftmax(dim=-1)

    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 解码器输出 [batch_size, seq_len, embed_dim]
        
        Returns:
            torch.Tensor: 词汇表上的对数概率分布 [batch_size, seq_len, output_size]
        """
        # 线性变换，将嵌入维度映射到词汇表维度
        x = self.linear(x)

        # 应用LogSoftmax获得对数概率分布
        x = self.softmax(x)

        return x