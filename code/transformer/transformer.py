import numpy as np
import torch
import torch.nn as nn

# print(torch.__version__)
# print(torch.cuda.is_available())
# print(torch.cuda.get_device_name(0))


def get_len_mask(b: int, max_len: int, feat_lens: torch.Tensor, device: torch.device) -> torch.Tensor:
    
    """
    attn_mask = torch.ones((2, 3, 3), device=device)
    这一句会生成2*3*3 shape的张量,然后元素全是1
    tensor([
        [
            [1., 1., 1.],
            [1., 1., 1.],
            [1., 1., 1.]
        ],

        [
            [1., 1., 1.],
            [1., 1., 1.],
            [1., 1., 1.]
        ]
    ])
    """
    attn_mask = torch.ones((b, max_len, max_len), device=device)
    for i in range(b):
        attn_mask[i, :, :feat_lens[i]] = 0
        """
        切片语法，切片是左闭右开的
        a[1:3]	取下标 1 和 2
        a[:]	取全部元素
        """
    # 转换成布尔类型，0表示false，1表示true
    return attn_mask.to(torch.bool)


def get_subsequent_mask(b: int, max_len: int, device: torch.device) -> torch.Tensor:
    """生成 Decoder 自注意力的因果掩码（上三角矩阵）。
    Returns: shape (b, max_len, max_len)，True 表示未来位置（需屏蔽）
    """
    return torch.triu(torch.ones((b, max_len, max_len), device=device), diagonal=1).to(torch.bool)


def get_enc_dec_mask(
        b: int,
        max_feat_len: int,
        feat_lens: torch.Tensor,
        max_label_len: int,
        device: torch.device,

)->torch.Tensor:
    """生成 Encoder-Decoder Cross-Attention 掩码。
    Returns: shape (b, max_label_len, max_feat_len)，True 表示 Encoder padding 位置
    """
    attn_mask = torch.zeros((b, max_label_len, max_feat_len), device=device)
    for i in range(b):
        attn_mask[i, :, feat_lens[i]:] = 1
    return attn_mask.to(torch.bool)

class MultiHeadAttention(nn.Module):
    # 初始化模型参数
    def __init__(self, d_k, d_v, d_model, num_heads, p=0.):
        # p表示参数的默认值，如果创建对象时没有指定 p，那么默认不使用 Dropout
        """
        Args:
            d_k: 每个注意力头的 Key/Query 维度
            d_v: 每个注意力头的 Value 维度
            d_model: 输入/输出的总维度
            num_heads: 注意力头数
        """
        super(MultiHeadAttention, self).__init__()
        #这一行调用父类 nn.Module 的初始化函数，让 PyTorch 建立管理子模块、参数等内容所需要的内部结构。
        self.d_k = d_k
        self.d_v = d_v
        self.d_model = d_model
        self.num_heads = num_heads
        self.dropout = nn.Dropout(p)
        # Dropout是一种用于缓解过拟合的正则化方法
        # p=0.5，如果训练过程中每个元素有1/2概率被置零，其他元素就要*1/(1-p)


        # 理解一下，layer = nn.Linear(4, 6) Linear表示投影从4到6维
        # nn.Linear 对输入张量的最后一个维度进行线性变换，前面的维度保持不变。
        # nn.Linear 默认还包含一个可训练的偏置向量 bias
        self.W_Q = nn.Linear(d_model, d_k * num_heads)
        self.W_K = nn.Linear(d_model, d_k * num_heads)
        self.W_V = nn.Linear(d_model, d_v * num_heads)
        self.W_out = nn.Linear(d_v * num_heads, d_model)


        # 权重初始化（参考 He initialization 思路）
        # 使用正态分布中的随机数初始化权重矩阵,函数名末尾的 _ 表示直接修改传入的张量。
        nn.init.normal_(self.W_Q.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_k)))
        nn.init.normal_(self.W_K.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_k)))
        nn.init.normal_(self.W_V.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_v)))
        nn.init.normal_(self.W_out.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_v)))

    def forward(self, Q, K, V, attn_mask):
        """
        Args:
            Q: (batch, q_len, d_model)
            K: (batch, k_len, d_model)
            V: (batch, v_len, d_model)  注意 k_len == v_len
            attn_mask: (batch, q_len, k_len) 或 None
        Returns:
            output: (batch, q_len, d_model)
        """

        N = Q.size(0)
        q_len, k_len = Q.size(1), K.size(1)
        d_k, d_v, num_heads = self.d_k, self.d_v, self.num_heads

        
        # Step 1: 线性投影 + 拆分多头      
        # view表示拆分多头，在内存布局兼容时，view() 可以在不复制底层数据的情况下改变张量的形状
        # -1 表示由pytorch自动推导维度的大小
        # transpose表示交换下标为1和2的维度
        # 原来：(batch, token数, 头数量, 每头维度)
        # 现在：(batch, 头数量, token数, 每头维度)
        # 交换维度的原因是，因为后面要让每个头独立执行矩阵乘法，torch.matmul() 可以对最后两个维度执行矩阵乘法，同时将前面的维度作为批量维度处理。
        Q = self.W_Q(Q).view(N, -1, num_heads, d_k).transpose(1, 2)
        K = self.W_K(K).view(N, -1, num_heads, d_k).transpose(1, 2)
        V = self.W_V(V).view(N, -1, num_heads, d_v).transpose(1, 2)


        # Step 2: 广播 Mask 到 head 维度
        if attn_mask is not None:
            # assert 是 Python 中的断言, true表示正常执行
            # unsqueeze(1) 表示在下标为 1 的位置增加一个长度为 1 的维度
            # 括号中的四个数字表示各个维度分别重复多少次。
            assert attn_mask.shape == (N, q_len, k_len)
            attn_mask = attn_mask.unsqueeze(1).repeat(1, num_heads, 1, 1).bool()


        # Step 3: Scaled Dot-Product Attention
        # 注意当transpose传递的是负数下标的时候，表示交换倒数第一个和倒数第二个维度，负数下标不是从0开始的
        scores = torch.matmul(Q, K.transpose(-1, -2) / np.sqrt(d_k))
        if attn_mask is not None:
            scores.masked_fill_(attn_mask, -1e4)
        attns = torch.softmax(scores, dim= -1)
        attns = self.dropout(attns)


        # Step 4: 加权求和 + 合并多头 + 输出投影
        output = torch.matmul(attns, V)
        output = output.transpose(1, 2).contiguous().reshape(N, -1, d_v * num_heads)
        output = self.W_out(output)
        return output

