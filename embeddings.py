import math

import torch
import torch.nn as nn

class Embeddings(nn.Module):
    """
    词嵌入层
    将词汇索引转换为密集向量表示
    """
    def __init__(self, input_size, embed_dim):
        """
        初始化词嵌入层
        
        Args:
            input_size: 词汇表大小
            embed_dim: 嵌入维度
        """
        super().__init__()
        self.embed_dim = embed_dim
        # 创建嵌入层，将input_size个单词映射到embed_dim维向量
        self.embed = nn.Embedding(input_size, embedding_dim=embed_dim)

    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量，包含词汇索引 [batch_size, seq_len]
        
        Returns:
            torch.Tensor: 词嵌入向量 [batch_size, seq_len, embed_dim]
        """
        # 通过嵌入层获取向量表示，并除以sqrt(embed_dim)进行缩放
        # 这种缩放有助于稳定梯度，特别是在位置编码加入之后
        return self.embed(x) / math.sqrt(self.embed_dim)

class PositionalEmbedding(nn.Module):
    """
    位置编码层
    为序列中每个位置生成独特的编码，使模型能够利用序列顺序信息
    """
    def __init__(self, max_length, embed_dim, dropout_p=0.1):
        """
        初始化位置编码层
        
        Args:
            max_length: 序列最大长度
            embed_dim: 嵌入维度
            dropout_p: dropout概率
        """
        super().__init__()
        self.max_length = max_length
        self.embed_dim = embed_dim

        # Dropout层用于防止过拟合
        self.dropout = nn.Dropout(p=dropout_p)

        # 创建位置编码矩阵 [max_length, embed_dim]
        pe = torch.zeros(max_length, embed_dim)   # [60, 512]
        
        # 生成位置信息 [max_length, 1]
        pos = torch.arange(0, max_length).unsqueeze(1) # [60, 1] = [[0],[1],[2], ...[59]]
        # 生成维度索引 0, 2, 4, ..., embed_dim-2 （只取偶数索引）
        tow_i = torch.arange(0, embed_dim, 2) # [256] = 0 2 4 6 8 .. 510  , 一共256个数
        # 计算角度频率参数
        tmp_v = torch.exp((math.log(10000) * -tow_i / self.embed_dim)) # [256]

        # 计算角度值：pos * 角度频率
        fn_v = tmp_v * pos # [256] * [60, 1]

        # 偶数位置使用sin编码
        pe[:, 0::2] = torch.sin(fn_v)
        # 奇数位置使用cos编码
        pe[:, 1::2] = torch.cos(fn_v)

        # 增加batch维度 [1, max_length, embed_dim]
        pe = pe.unsqueeze(0) # [1, 60, 512]

        # 注册为buffer，不会被更新，但会随模型保存和加载
        self.register_buffer('pe', pe)

    def forward(self, x): # 输入形状：[batch_size, seq_len, embed_dim]
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, seq_len, embed_dim]
        
        Returns:
            torch.Tensor: 加入位置编码的张量 [batch_size, seq_len, embed_dim]
        """
        # 截取与输入序列长度相等的位置编码
        p_x = self.pe[:, :x.size(1)] # [1, seq_len, embed_dim]
        # 将位置编码与输入相加，并应用dropout
        res = self.dropout(p_x + x) # [batch_size, seq_len, embed_dim]

        return res

class EmbeddingSequential(nn.Module):
    """
    嵌入序列模块
    组合词嵌入和位置编码
    """
    def __init__(self, input_size, embed_dim, max_length, dropout_p=0.1):
        """
        初始化嵌入序列模块
        
        Args:
            input_size: 词汇表大小
            embed_dim: 嵌入维度
            max_length: 序列最大长度
            dropout_p: dropout概率
        """
        super().__init__()
        # 创建一个序列模块，依次应用词嵌入和位置编码
        self.fn = nn.Sequential(
            Embeddings(input_size, embed_dim),
            PositionalEmbedding(max_length, embed_dim, dropout_p)
        )
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量（词汇索引）[batch_size, seq_len]
        
        Returns:
            torch.Tensor: 词嵌入+位置编码的结果 [batch_size, seq_len, embed_dim]
        """
        return self.fn(x)