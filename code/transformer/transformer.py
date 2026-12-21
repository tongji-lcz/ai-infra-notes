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
        # dim= -1表示沿着最后一个维度计算softmax
        attns = torch.softmax(scores, dim= -1)
        attns = self.dropout(attns)


        # Step 4: 加权求和 + 合并多头 + 输出投影
        output = torch.matmul(attns, V)
        output = output.transpose(1, 2).contiguous().reshape(N, -1, d_v * num_heads)
        output = self.W_out(output)
        return output


def pos_sinusoid_embedding(seq_len: int, d_model: int) ->torch.Tensor:
    """生成正弦/余弦位置编码矩阵（不可学习，冻结权重）。
    Returns: (seq_len, d_model)
    """
    embeddings = torch.zeros((seq_len, d_model))
    # arange函数的功能是生成一个等间隔的数值序列，默认步长是1，左闭右开
    # //表示整除运算符，结果向下取整，这里是因为i表示的是维度的索引，所以要去整除2这样就回到了公式中i的定义
    # np.power(m, n)算幂的，第一个参数表示底数，第二个表示指数
    # 注意这里arange生成所有位置的下标，每次循环计算位置编码矩阵的第 i 列
    for i in range(d_model):
        f = torch.sin if i % 2 == 0 else torch.cos
        embeddings[:,i] = f (
            torch.arange(0, seq_len) / np.power(1e4, 2 * (i // 2) / d_model)
        )

    return embeddings.float()


class PoswiseFFN(nn.Module):

    # 复习 继承的是PyTorch中nn.Module是神经网络模块的基类
    def __init__(self, d_model: int, d_ff: int, p: float = 0.):
        """d_ff 通常为 4 * d_model（如 d_model=512 时 d_ff=2048）"""
        super(PoswiseFFN, self).__init__()
        # 下面这一行代码会创建两组可学习参数
        # nn.Linear 在创建时就会自动初始化权重和偏置，网站这里直接使用了 PyTorch 默认的初始化方式
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        # inplace 表示是否在原有张量上直接修改数据
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=p)

    def forward(self, X):
        # X: (N, seq_len, d_model)
        out = self.fc1(X)
        out = self.relu(out)
        out = self.fc2(out)
        return self.dropout(out)


class EncoderLayer(nn.Module):
    def __init__(self, dim: int, n: int, dff: int, dropout_posffn: float, dropout_attn: float):
        assert dim % n ==0
        super(EncoderLayer, self).__init__()
        hdim = dim // n

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.multi_head_attn = MultiHeadAttention(hdim, hdim, dim, n, dropout_attn)
        self.poswise_ffn = PoswiseFFN(dim, dff, p = dropout_posffn)

    def forward(self, enc_in, attn_mask):
        # Self-Attention：Q=K=V=enc_in（对应第 3.3 节双向注意力）
        # 这里同一个变量连续传入了三次，这正是 Self-Attention 的特点，Q、K、V 的输入来源相同
        # 只是把名字叫成Q K V了，实际上就是X
        # 我们之前一直说 Q、K、V 是通过输入乘以权重矩阵得到的，为什么这里函数一开始就传入了 Q、K、V
        # 因为网站为了方便命名，直接将三份投影前的输入也命名为了 Q、K、V。
        # 它们在函数入口处还没有经过这个 Attention 模块的线性投影。

        residual = enc_in
        context = self.multi_head_attn(enc_in, enc_in, enc_in, attn_mask)
        out = self.norm1(residual + context)

        residual = out
        out = self.poswise_ffn(out)
        out = self.norm2(residual + out)
        return out


class Encoder(nn.Module):
    def __init__(self, dropout_emb, dropout_posffn, dropout_attn,
                 num_layers, enc_dim, num_heads, dff, tgt_len):
        super(Encoder, self).__init__()
        self.tgt_len = tgt_len
        # 固定的正弦位置编码（freeze=True 不参与梯度更新）
        # 将提前生成的位置编码矩阵转换成一个 PyTorch Embedding 模块,freeze=True 表示这个权重矩阵不参与训练更新
        # 只需要传入位置索引，就可以查找对应的位置编码
        # PE = self.pos_emb(positions) positions = torch.tensor([0, 1, 2])
        # 千万注意这里是按照行来去匹配的，0 1 2 分别指的是位置 0 1 2的token在位置编码矩阵中的行
        self.pos_emb = nn.Embedding.from_pretrained(
            pos_sinusoid_embedding(tgt_len, enc_dim), freeze=True
        )
        # dropout_emb	输入向量与位置编码相加之后
        self.emb_dropout = nn.Dropout(dropout_emb)

        # 列表推导式 + 模块管理机制
        # 这里的核心问题是为什么[]已经是列表推导式了，我们还需要nn.ModuleList
        # 因为 PyTorch 需要知道当前神经网络中到底包含哪些子模块
        # 使用 nn.ModuleList，就可以让 PyTorch 正确注册和管理每一个子模块
        self.layers = nn.ModuleList(
            [
                EncoderLayer(enc_dim, num_heads, dff, dropout_posffn, dropout_attn)
                for _ in range(num_layers)
                # _ 是一个普通的 Python 变量名，如果我们只需要循环六次，并不关心当前循环是第几次，就可以使用 _
            ]
        )

    def forward(self, X, X_lens, mask=None):
        # X: (batch, seq_len, d_model)
        seq_len = X.size(1)
        out = X + self.pos_emb(torch.arange(seq_len, device=X.device))
        out = self.emb_dropout(out)
        # 为什么我们每一层都使用相同的mask呢
        # 因为虽然每层输出的特征数值发生了变化，但是 token 的位置和有效长度没有变化
        for layer in self.layers:
            out = layer(out, mask)
        return out


class DecoderLayer(nn.Module):
    # DecoderLayer 比 EncoderLayer 多了一个交叉注意力模块和一组残差连接、LayerNorm
    # 这是因为在cross attention之后同样有一次残差和归一化
    def __init__(self, dim: int, n: int, dff: int, dropout_posffn: float, dropout_attn: float):
        assert dim % n ==0
        super(DecoderLayer, self).__init__()
        # //表示整除，向下取整
        hdim = dim // n

        # 这里千万注意哈，层归一化同样是有两个可训练参数的
        # 同时要注意区分初始化的过程和前向函数的过程，这两个入参是完全不一样的
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.poswise_ffn = PoswiseFFN(dim, dff, p=dropout_posffn)
        self.dec_attn = MultiHeadAttention(hdim, hdim, dim, n, dropout_attn)  # Masked Self-Attn
        self.enc_dec_attn = MultiHeadAttention(hdim, hdim, dim, n, dropout_attn)  # Cross-Attn

    def forward(self, dec_in, enc_out, dec_mask, dec_enc_mask):
        """
        dec_in:       (batch, dec_len, d_model)  Decoder 当前层输入
        enc_out:      (batch, enc_len, d_model)  Encoder 最终输出
        dec_mask:     Causal Mask (batch, dec_len, dec_len)
        dec_enc_mask: Cross-Attn Mask (batch, dec_len, enc_len)
        """

        # 1. Masked Self-Attention（对应第 4.2 节）
        residual = dec_in
        context = self.dec_attn(dec_in, dec_in, dec_in, dec_mask)
        dec_out = self.norm1(residual + context)

        # 2. Cross-Attention（对应第 4.3 节）：Q 来自 Decoder，K/V 来自 Encoder
        residual = dec_out
        # 可以直观理解为，Decoder 带着自己当前的需求（Q），去 Encoder 提供的信息中进行匹配（K），然后提取需要的信息（V）。
        context = self.enc_dec_attn(dec_out, enc_out, enc_out, dec_enc_mask)
        dec_out = self.norm2(residual + context)

        # 3. 前馈网络 + 残差连接 + LayerNorm
        residual = dec_out
        out = self.poswise_ffn(dec_out)
        dec_out = self.norm3(residual + out)
        return dec_out


class Decoder(nn.Module):
    def __init__(self, dropout_emb, dropout_posffn, dropout_attn,
                 num_layers, dec_dim, num_heads, dff, tgt_len, tgt_vocab_size):
        super(Decoder, self).__init__()
        # Word Embedding：将 token ID 映射为 d_model 维向量
        self.tgt_emb = nn.Embedding(tgt_vocab_size, dec_dim)
        self.dropout_emb = nn.Dropout(p=dropout_emb)
        # 固定正弦位置编码
        self.pos_emb = nn.Embedding.from_pretrained(
            pos_sinusoid_embedding(tgt_len, dec_dim), freeze=True
        )
        self.layers = nn.ModuleList(
            [
                DecoderLayer(dec_dim, num_heads, dff, dropout_posffn, dropout_attn)
                for _ in range(num_layers)
            ]
        )

    def forward(self, labels, enc_out, dec_mask, dec_enc_mask):
        # 这里的label表示token ID 序列， labels: (batch, dec_len) token ID 序列
        tgt_emb = self.tgt_emb(labels)

        """
        labels.size(1)
        # 4
        positions = torch.arange(4)
        # tensor([0, 1, 2, 3])
        pos_emb = self.pos_emb(positions)
        # shape (4, 512)
        """
        pos_emb = self.pos_emb(torch.arange(labels.size(1), device=labels.device))
        # pos_emb有自动广播机制，广播到了Batch维度
        dec_out = self.dropout_emb(tgt_emb + pos_emb)
        for layer in self.layers:
            dec_out = layer(dec_out, enc_out, dec_mask, dec_enc_mask)
        return dec_out


class Transformer(nn.Module):
    def __init__(self, frontend: nn.Module, encoder: Encoder,
                decoder: Decoder, dec_out_dim: int, vocab: int):
        super(Transformer, self).__init__()
        """
        frontend:    输入特征变换（如从 fbank_dim → d_model 的线性层）
        dec_out_dim: Decoder 输出维度（= d_model）
        vocab:       目标词表大小
        """
        self.frontend = frontend
        self.encoder = encoder
        self.decoder = decoder
        self.linear = nn.Linear(dec_out_dim, vocab) # LM Head

    def forward(self, X: torch.Tensor, X_lens: torch.Tensor, labels: torch.Tensor):
        """
        X:      (batch, enc_len, fbank_dim)  输入特征序列
        X_lens: (batch,)                      每个样本的实际输入长度
        labels: (batch, dec_len)              目标 token ID 序列
        Returns: logits (batch, dec_len, vocab_size)
        """
        # .long() 将张量转换为 torch.int64 类型，因为序列长度和 Token ID 都使用整数表示
        X_lens, labels = X_lens.long(), labels.long()
        b, device = X.size(0), X.device

        # Frontend + Encoder（对应第 3 节 Encoder 结构）
        out = self.frontend(X)
        max_feat_len = out.size(1)
        # enc_mask.shape = (16, 100, 100)
        enc_mask = get_len_mask(b, max_feat_len, X_lens, device)
        enc_out = self.encoder(out, X_lens, enc_mask)

        # Decoder（对应第 4 节 Decoder 结构）
        max_label_len = labels.size(1)
        dec_mask = get_subsequent_mask(b, max_label_len, device)
        dec_enc_mask = get_enc_dec_mask(b, max_feat_len, X_lens, max_label_len, device)
        dec_out = self.decoder(labels, enc_out, dec_mask, dec_enc_mask)

        # LM Head
        return self.linear(dec_out)


if __name__ == "__main__":
    batch_size    = 16
    max_feat_len  = 100    # Encoder 输入序列最大长度
    max_label_len = 50     # Decoder 目标序列最大长度
    fbank_dim     = 80     # 输入特征维度（如 80 维 Fbank）
    hidden_dim    = 512    # d_model
    vocab_size    = 26     # 词表大小

    # 随机生成测试数据
    fbank_feature = torch.randn(batch_size, max_feat_len, fbank_dim)
    feat_lens = torch.randint(1, max_feat_len, (batch_size, ))
    labels = torch.randint(0, vocab_size, (batch_size, max_label_len))

    feature_extractor = nn.Linear(fbank_dim, hidden_dim)
    encoder = Encoder(
        dropout_emb=0.1, dropout_posffn=0.1, dropout_attn=0.,
        num_layers=6, enc_dim=hidden_dim, num_heads=8, dff=2048, tgt_len=2048,
    )
    decoder = Decoder(
        dropout_emb=0.1, dropout_posffn=0.1, dropout_attn=0.,
        num_layers=6, dec_dim=hidden_dim, num_heads=8, dff=2048,
        tgt_len=2048, tgt_vocab_size=vocab_size,
    )

    model = Transformer(feature_extractor, encoder, decoder, hidden_dim, vocab_size)

    logits = model(fbank_feature, feat_lens, labels)
    print(f"logits shape: {logits.shape}")
    # 输出：logits shape: torch.Size([16, 50, 26])
