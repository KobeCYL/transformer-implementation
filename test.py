import copy

import torch

from day10.homework.common import MultiHeadAttention, get_mask
from day10.homework.decoder_module import DecoderLayer, Decoder
from day10.homework.embeddings import EmbeddingSequential
from day10.homework.encoder_module import EncoderLayer, Encoder
from day10.homework.generator import Generator
from day10.homework.transform import MyTransform

def test_embedding():
    """
    测试嵌入模块的功能
    """
    # 占位符，无实际作用
    pass
    # 创建测试输入数据：2个句子，每个句子4个词
    x = torch.tensor([
        [1,2,3,4],
        [2,4,5,6]
    ])
    embed_dim = 512
    # 创建嵌入序列模块
    embedding = EmbeddingSequential(1000,512, 60)
    # 获取嵌入表示
    embedding_x = embedding(x)
    print('EmbeddingSequential', embedding_x.shape)
    heads = 8
    # 生成源序列掩码
    source_mask = get_mask(size=(heads,x.size(-1),x.size(-1)))
    dropout_p= 0.1
    hidden_size = 2048
    
    # 创建编码器层
    encoder_layer = EncoderLayer(embed_dim=embed_dim, heads=heads, dropout_p=dropout_p, hidden_size=hidden_size)

    # 创建编码器
    encoder = Encoder(embed_dim=embed_dim, layer=encoder_layer, N=6)

    # 编码器前向传播
    encoder_out = encoder(embedding_x, source_mask)

    print('encoder_out', encoder_out.shape)

    # 创建解码器层
    decoder_layer = DecoderLayer(embed_dim=embed_dim,
                                 feed_forward_hidden_size=hidden_size,
                                 heads=heads, dropout_p=dropout_p)

    # 创建解码器
    decoder = Decoder(embed_dim=embed_dim, decoder_layer=decoder_layer, n=6)
    # 创建目标序列数据：2个句子，每个句子6个词
    y = torch.tensor([
        [1,2,3,4,5,6],
        [2,3,4,5,6,7]
    ])

    # 深拷贝嵌入模块处理目标序列
    embed_y = copy.deepcopy(embedding)(y)

    print('embed_y', embed_y)
    # 生成目标序列掩码
    target_mask = get_mask(size=(heads,y.size(-1),y.size(-1)))

    # 解码器前向传播
    decoder_output = decoder(embed_y, encoder_out, encoder_out, target_mask)

    # 创建生成器
    generator = Generator(embed_dim=embed_dim, output_size=2000)

    # 生成预测结果
    pre_y = generator(decoder_output)

    print('pre_y', pre_y)

def test_transform():
    """
    测试完整的Transformer模型
    """
    # 占位符，无实际作用
    pass

    # 创建测试源序列数据
    x = torch.tensor([
        [1, 2, 3, 4],
        [2, 4, 5, 6]
    ])
    embed_dim = 512
    # 创建嵌入序列模块
    embedding = EmbeddingSequential(1000, 512, 60)
    # 获取源序列嵌入表示
    embedding_x = embedding(x)
    print('EmbeddingSequential', embedding_x.shape)
    heads = 8
    # 生成源序列掩码
    source_mask = get_mask(size=(heads, x.size(-1), x.size(-1)))
    dropout_p = 0.1
    hidden_size = 2048

    # 创建目标序列数据
    y = torch.tensor([
        [1, 2, 3, 4, 5, 6],
        [2, 3, 4, 5, 6, 7]
    ])

    # 深拷贝嵌入模块处理目标序列
    embed_y = copy.deepcopy(embedding)(y)

    print('embed_y', embed_y)
    # 生成目标序列掩码
    target_mask = get_mask(size=(heads, y.size(-1), y.size(-1)))
    # 创建Transformer模型
    transformer = MyTransform(heads=heads, embed_dim=embed_dim, feed_hidden_size=hidden_size, dropout_p=dropout_p)

    # Transformer前向传播
    decoder_output = transformer(embedding_x, embed_y, target_mask, source_mask)

    # 创建生成器
    generator = Generator(embed_dim, output_size=2000)

    # 生成预测结果
    pre_v = generator(decoder_output)

    print('pre_v', pre_v)

if __name__ == '__main__':
    # 运行Transformer测试
    test_transform()