# 手搓 Transformer 心得

## 目录

- **[1. 为什么 `attention()` 可以自动调用 `forward()`？](#sec-1)**
    - [1.1 类和对象的区别](#sec-1-1)
    - [1.2 Python 中有一个特殊方法 `__call__()`](#sec-1-2)
    - [1.3 PyTorch 的 `nn.Module` 已经实现了 `__call__()`](#sec-1-3)
- **[2. `self.W_Q(Q)` 为什么可以这样写？`W_Q` 到底是什么类型？](#sec-2)**
    - [2.1 类的属性可以存放另一个类的对象](#sec-2-1)
    - [2.2 `nn.Linear` 本身也继承了 `nn.Module`](#sec-2-2)
    - [2.3 `W_Q` 和 `W_Q.weight` 有什么区别？](#sec-2-3)
    - [2.4 整个 MultiHeadAttention 对象的内部结构](#sec-2-4)
- **[3. 多头注意力的计算流程图](#sec-3)**
- **[4. 张量的 `masked_fill_()` 方法](#sec-4)**
    - [4.1 举个简单的例子](#sec-4-1)
    - [4.2 为什么有一个下划线？](#sec-4-2)
    - [4.3 回顾一下这一节不同函数的归属](#sec-4-3)
- **[5. `stride()`、内存连续性和 `contiguous()`](#sec-5)**
    - [5.1 回顾 `stride()` 的含义](#sec-5-1)
    - [5.2 为什么转置之后内存就不连续了？](#sec-5-2)
    - [5.3 `contiguous()` 做了什么？](#sec-5-3)
    - [5.4 回到多头注意力，为什么这里需要 `contiguous()`？](#sec-5-4)
    - [5.5 如果不执行 `contiguous()` 会怎样？](#sec-5-5)
- **[6. 理解 `view()`、`reshape()` 和 `contiguous()`](#sec-6)**
    - [6.1 为什么 `view` 和 `reshape` 都可以拆分和合并多头？](#sec-6-1)
    - [6.2 为什么 `contiguous()` 会产生 512 MiB 的数据读写量？](#sec-6-2)
- **[7. 位置编码](#sec-7)**
    - [7.1 `self.pos_emb` 是一张查找表](#sec-7-1)
    - [7.2 传入 `tensor([0, 1, 2])` 时发生了什么？](#sec-7-2)
    - [7.3 回到我们原来的 512 维](#sec-7-3)
    - [7.4 `nn.Embedding` 的通用形状变化规律](#sec-7-4)
- **[8. 前馈神经网络 FFN](#sec-8)**
    - [8.1 复习前馈网络 FFN](#sec-8-1)
    - [8.2 完整的 FFN 计算实例](#sec-8-2)
    - [8.3 逐行讲解 `PoswiseFFN` 的代码](#sec-8-3)
    - [8.4 为什么 FFN 可以同时处理所有 token？](#sec-8-4)
    - [8.5 FFN 小结与各层输出形状](#sec-8-5)
- **[9. EncoderLayer 和 Encoder](#sec-9)**
    - [9.1 EncoderLayer 和 Encoder 的区别](#sec-9-1)
    - [9.2 举一个完整的 Encoder 计算实例](#sec-9-2)
    - [9.3 逐行讲解 EncoderLayer 的代码](#sec-9-3)
    - [9.4 逐行讲解完整 Encoder 的代码](#sec-9-4)
    - [9.5 一个完整 Encoder 究竟有多少参数？](#sec-9-5)
    - [9.6 Encoder 小结与数据流示意图](#sec-9-6)
- **[10. 偏置向量的广播与参数量计算](#sec-10)**
    - [10.1 一个偏置向量如何加到两个 token 上？](#sec-10-1)
    - [10.2 `nn.Linear` 的参数量怎么算？](#sec-10-2)
    - [10.3 多头注意力和 FFN 中的偏置](#sec-10-3)
- **[11. DecoderLayer 和 Decoder](#sec-11)**
    - [11.1 复习 DecoderLayer 和 Decoder](#sec-11-1)
    - [11.2 用翻译实例理解 Decoder](#sec-11-2)
    - [11.3 逐行讲解 DecoderLayer 的代码](#sec-11-3)
    - [11.4 逐行讲解完整 Decoder 的代码](#sec-11-4)
    - [11.5 三种注意力机制的对比](#sec-11-5)
- **[12. Transformer 的组装与前向验证](#sec-12)**
    - [12.1 组装完整的 Transformer](#sec-12-1)
    - [12.2 Transformer 的前向传播](#sec-12-2)
    - [12.3 前向验证](#sec-12-3)
    - [12.4 如何理解最终输出的 `(16, 50, 26)`？](#sec-12-4)
    - [12.5 实际运行验证结果](#sec-12-5)

<a id="sec-1"></a>

## 1. 为什么 `attention()` 可以自动调用 `forward()`？

这个问题特别好，我们先暂时抛开 PyTorch，复习一下 Python 面向对象编程。

<a id="sec-1-1"></a>

### 1.1 类和对象的区别

假设我们定义一个类。

```python
class Student:

    def __init__(self, name):
        self.name = name

    def study(self):
        print(self.name, "正在学习")
```

然后创建一个对象：

```python
student = Student("小明")
```

此时：

- `Student` 是类。
- `student` 是这个类创建出来的实例对象。

我们可以调用它的方法：

```python
student.study()
```

输出：

```text
小明 正在学习
```

但是如果我们直接写：

```python
student()
```

就会报错。

```text
TypeError: 'Student' object is not callable
```

因为目前这个对象没有定义被直接调用时应该执行什么操作。

<a id="sec-1-2"></a>

### 1.2 Python 中有一个特殊方法 `__call__()`

我们给刚才的类增加一个方法。

```python
class Student:

    def __init__(self, name):
        self.name = name

    def study(self):
        print(self.name, "正在学习")

    def __call__(self):
        self.study()
```

现在再执行：

```python
student = Student("小明")

student()
```

就会输出：

```text
小明 正在学习
```

这是因为 Python 在执行：

```python
student()
```

时，会通过 `__call__()` 方法执行对应的逻辑。

定义了这种调用行为的对象叫作**可调用对象（Callable Object）**。

<a id="sec-1-3"></a>

### 1.3 PyTorch 的 `nn.Module` 已经实现了 `__call__()`

还记得我们的类定义吗？

```python
class MultiHeadAttention(nn.Module):
```

我们的类继承了 `nn.Module`。

而 PyTorch 在 `nn.Module` 内部已经实现了调用机制。

为了方便理解，可以将它的核心逻辑简化成：

```python
class Module:

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
```

这里是简化后的原理演示，实际源码还会处理 Hook、编译等逻辑。

现在我们创建对象：

```python
attention = MultiHeadAttention(
    d_k=2,
    d_v=2,
    d_model=4,
    num_heads=2
)
```

然后调用：

```python
output = attention(Q, K, V, attn_mask)
```

整个流程就是：

```text
attention(Q, K, V, attn_mask)
              ↓
    继承自 nn.Module 的 __call__
              ↓
       PyTorch 内部调用逻辑
              ↓
   MultiHeadAttention.forward()
              ↓
          返回 output
```

所以你可以自己定义 `forward()` 的计算逻辑，而调用过程由父类负责。

实际开发中推荐使用：

```python
output = attention(Q, K, V, attn_mask)
```

直接调用 `attention.forward(...)` 虽然也可以执行前向计算，但会绕过模块调用机制中的部分功能，例如注册的 Hook。

<a id="sec-2"></a>

## 2. `self.W_Q(Q)` 为什么可以这样写？`W_Q` 到底是什么类型？

这个问题和第二个问题实际上是同一个原理。

我们回顾一下初始化代码。

```python
self.W_Q = nn.Linear(4, 4)
```

这一行实际上创建了一个 `nn.Linear` 类的实例对象，然后将它保存在当前 `MultiHeadAttention` 对象的属性 `W_Q` 中。

<a id="sec-2-1"></a>

### 2.1 类的属性可以存放另一个类的对象

我们用一个简单的 Python 例子理解。

```python
class Engine:

    def start(self):
        print("发动机启动")


class Car:

    def __init__(self):
        self.engine = Engine()

    def run(self):
        self.engine.start()
```

执行：

```python
car = Car()

car.run()
```

输出：

```text
发动机启动
```

这里的：

```python
self.engine = Engine()
```

表示对象的属性 `engine` 保存了一个 `Engine` 实例。

同理：

```python
self.W_Q = nn.Linear(4, 4)
```

表示 `self.W_Q` 保存了一个线性层对象。

<a id="sec-2-2"></a>

### 2.2 `nn.Linear` 本身也继承了 `nn.Module`

简化后的原理如下。

```python
class Linear(nn.Module):

    def __init__(self, in_features, out_features):
        super().__init__()

        # 创建权重和偏置
        ...

    def forward(self, x):
        return x @ self.weight.T + self.bias
```

因此 `nn.Linear` 同样继承了 `__call__()`，也可以像函数一样直接调用。

```python
self.W_Q(Q)
```

整个执行过程为：

```text
self.W_Q(Q)
     ↓
nn.Module.__call__()
     ↓
nn.Linear.forward(Q)
     ↓
Q @ weight.T + bias
     ↓
返回投影后的 Q
```

PyTorch 实际使用底层实现执行线性运算，上面展示的是等价数学逻辑。

<a id="sec-2-3"></a>

### 2.3 `W_Q` 和 `W_Q.weight` 有什么区别？

这是你这里最需要区分的地方。

假设：

```python
self.W_Q = nn.Linear(4, 4)
```

那么：

| 表达式            | 类型           | 含义                   |
| ----------------- | -------------- | ---------------------- |
| `self.W_Q`        | `nn.Linear`    | 一个完整的线性层对象   |
| `self.W_Q.weight` | `nn.Parameter` | 内部的可训练权重矩阵   |
| `self.W_Q.bias`   | `nn.Parameter` | 内部的可训练偏置向量   |
| `self.W_Q(Q)`     | `torch.Tensor` | 执行线性变换得到的结果 |

我在你的 PyTorch 环境中实际验证了这些类型。

你可以自己尝试：

```python
layer = nn.Linear(4, 4)

print(type(layer))
print(type(layer.weight))
print(type(layer.bias))

print(layer.weight.shape)
print(layer.bias.shape)
```

输出类似：

```text
<class 'torch.nn.modules.linear.Linear'>
<class 'torch.nn.parameter.Parameter'>
<class 'torch.nn.parameter.Parameter'>

torch.Size([4, 4])
torch.Size([4])
```

所以，我们之前为了方便理解，经常把 `self.W_Q` 直接称为权重矩阵，更严谨地说，**代码中的 `self.W_Q` 是线性层对象，真正的权重矩阵是 `self.W_Q.weight`。**

<a id="sec-2-4"></a>

### 2.4 整个 MultiHeadAttention 对象的内部结构

```text
attention（MultiHeadAttention 对象）
│
├── self.d_model = 4
├── self.d_k = 2
├── self.d_v = 2
├── self.num_heads = 2
│
├── self.W_Q（Linear 对象）
│   ├── weight (4,4)
│   └── bias   (4,)
│
├── self.W_K（Linear 对象）
│   ├── weight (4,4)
│   └── bias   (4,)
│
├── self.W_V（Linear 对象）
│   ├── weight (4,4)
│   └── bias   (4,)
│
├── self.W_out（Linear 对象）
│   ├── weight (4,4)
│   └── bias   (4,)
│
└── self.dropout（Dropout 对象）
```

这里也能理解为什么 PyTorch 将这些层称为子模块了。

<a id="sec-3"></a>

## 3. 多头注意力的计算流程图

```text
Q (2,4,4)        K (2,3,4)        V (2,3,4)
    ↓                ↓                ↓
   W_Q              W_K              W_V
    ↓                ↓                ↓
 (2,4,4)          (2,3,4)          (2,3,4)
    ↓                ↓                ↓
   view             view             view
    ↓                ↓                ↓
 (2,4,2,2)        (2,3,2,2)        (2,3,2,2)
    ↓                ↓                ↓
 transpose        transpose        transpose
    ↓                ↓                ↓
 (2,2,4,2)        (2,2,3,2)        (2,2,3,2)
    │                │                │
    └──── QKᵀ ───────┘                │
           ↓                          │
      (2,2,4,3)                       │
           ↓                          │
        除以 √dk                      │
           ↓                          │
       Mask + Softmax                 │
           ↓                          │
         Dropout                      │
           ↓                          │
      (2,2,4,3)                       │
           │                          │
           └──────── 乘 V ────────────┘
                      ↓
                 (2,2,4,2)
                      ↓
                  transpose
                      ↓
                 (2,4,2,2)
                      ↓
                  contiguous
                      ↓
                   reshape
                      ↓
                  (2,4,4)
                      ↓
                    W_out
                      ↓
                  (2,4,4)
```

最后，你可以观察到一个非常重要的规律：

**无论是 Self-Attention 还是 Cross-Attention，最终输出的序列长度都由 Q 决定，输出的隐藏维度由 `d_model` 决定。**

<a id="sec-4"></a>

## 4. 张量的 `masked_fill_()` 方法

`masked_fill_()` 是 **`torch.Tensor` 张量对象自带的方法**。

我们看这行代码：

```python
scores.masked_fill_(attn_mask, -1e4)
```

谁在调用这个方法？

```python
scores
```

而 `scores` 是前面矩阵乘法产生的张量。

```python
scores = torch.matmul(Q, K_T)
```

因此：

```python
type(scores)

# torch.Tensor
```

<a id="sec-4-1"></a>

### 4.1 举个简单的例子

```python
scores = torch.tensor([
    [1., 2., 3.],
    [4., 5., 6.]
])

mask = torch.tensor([
    [False, False, True],
    [False, True, True]
])
```

执行：

```python
scores.masked_fill_(mask, -10000)
```

结果：

```text
tensor([
    [1., 2., -10000.],
    [4., -10000., -10000.]
])
```

<a id="sec-4-2"></a>

### 4.2 为什么有一个下划线？

PyTorch 中很多带有末尾下划线的方法表示原地操作（In-place Operation）。

```python
scores.masked_fill_(mask, -10000)
```

直接修改 scores 中的数据。

而：

```python
new_scores = scores.masked_fill(mask, -10000)
```

返回一个新的张量，原来的 scores 保持不变。

<a id="sec-4-3"></a>

### 4.3 回顾一下这一节不同函数的归属

| 代码                    | 所属对象或模块                |
| ----------------------- | ----------------------------- |
| `torch.ones()`          | torch 模块                    |
| `torch.matmul()`        | torch 模块                    |
| `torch.softmax()`       | torch 模块                    |
| `Q.size()`              | Tensor 对象                   |
| `Q.view()`              | Tensor 对象                   |
| `Q.transpose()`         | Tensor 对象                   |
| `scores.masked_fill_()` | Tensor 对象                   |
| `output.contiguous()`   | Tensor 对象                   |
| `self.W_Q()`            | Linear 对象的调用             |
| `self.dropout()`        | Dropout 对象的调用            |
| `attention()`           | MultiHeadAttention 对象的调用 |

你可以逐渐养成一个习惯，看到 `xxx.yyy()`，先判断 `xxx` 是什么类型的对象，再理解它为什么拥有 `yyy` 这个方法。

<a id="sec-5"></a>

## 5. `stride()`、内存连续性和 `contiguous()`

这个问题我们从最基础的 stride 开始重新讲一遍。

<a id="sec-5-1"></a>

### 5.1 回顾 `stride()` 的含义

假设我们创建一个张量：

```python
A = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
```

它的形状是：

```python
A.shape

# (2, 3)
```

虽然我们在数学上认为它是一个二维矩阵，但是它的元素在底层内存中是线性排列的。

```text
内存偏移量    0    1    2    3    4    5
             ↓    ↓    ↓    ↓    ↓    ↓
内存数据     [1]  [2]  [3]  [4]  [5]  [6]
```

现在查询：

```python
A.stride()

# (3, 1)
```

这两个数字是什么意思？

- `3` 表示第一个维度的下标增加 1，需要在内存中移动 3 个元素。
- `1` 表示第二个维度的下标增加 1，需要在内存中移动 1 个元素。

例如：

```python
A[0, 0]  # 1
A[1, 0]  # 4
```

从 1 到 4，在内存中移动了 3 个元素。

```python
A[0, 0]  # 1
A[0, 1]  # 2
```

从 1 到 2，在内存中移动了 1 个元素。

因此，忽略存储起始偏移时，访问 `A[i,j]` 所对应的内存偏移量为：

$$
offset=i\times3+j\times1
$$

例如：

$$
A[1,2]\Rightarrow1\times3+2\times1=5
$$

偏移量 5 对应的元素就是 6。

**stride 描述的是如何根据张量下标找到底层存储中的元素。它的单位是元素个数。**

------

<a id="sec-5-2"></a>

### 5.2 为什么转置之后内存就不连续了？

执行：

```python
B = A.transpose(0, 1)
```

得到：

```text
tensor([
    [1, 4],
    [2, 5],
    [3, 6]
])
```

此时：

```python
B.shape     # (3, 2)
B.stride()  # (1, 3)
```

请注意，底层内存中的数据排列并没有改变。

```text
内存偏移量    0    1    2    3    4    5
             ↓    ↓    ↓    ↓    ↓    ↓
内存数据     [1]  [2]  [3]  [4]  [5]  [6]
```

但是现在我们按 B 的逻辑顺序逐行读取。

```text
第一行：1 → 4
第二行：2 → 5
第三行：3 → 6
```

对应的内存访问顺序为：

```text
0 → 3 → 1 → 4 → 2 → 5
```

以前逐行读取 A 时，偏移量是：

```text
0 → 1 → 2 → 3 → 4 → 5
```

这就是之前我们说的，转置之后沿着一行读取元素，可能需要在内存中跳着读。

```python
A.is_contiguous()  # True
B.is_contiguous()  # False
```

这里的连续性指的是 PyTorch 默认内存格式下，按照张量的逻辑顺序读取时，元素是否连续排列。

------

<a id="sec-5-3"></a>

### 5.3 `contiguous()` 做了什么？

现在执行：

```python
C = B.contiguous()
```

PyTorch 发现 B 的内存布局不连续，就会创建一份新的连续数据。

原来的底层存储：

```text
[1, 2, 3, 4, 5, 6]
```

新的底层存储：

```text
[1, 4, 2, 5, 3, 6]
```

此时再看 C：

```text
tensor([
    [1, 4],
    [2, 5],
    [3, 6]
])
```

数学上的矩阵完全没有改变。

变化的是底层存储顺序。

| 张量 | Shape   | Stride  | 底层存储        | 是否连续 |
| ---- | ------- | ------- | --------------- | -------- |
| A    | `(2,3)` | `(3,1)` | `[1,2,3,4,5,6]` | ✅        |
| B    | `(3,2)` | `(1,3)` | `[1,2,3,4,5,6]` | ❌        |
| C    | `(3,2)` | `(2,1)` | `[1,4,2,5,3,6]` | ✅        |

这就是 `contiguous()` 的作用。如果原本已经连续，它会直接返回原张量，无需额外复制。

[PyTorch Tensor Views 官方文档](https://docs.pytorch.org/docs/main/tensor_view.html)

------

<a id="sec-5-4"></a>

### 5.4 回到多头注意力，为什么这里需要 `contiguous()`？

我们现在终于可以解释网站中的这三步了。

```python
output = output.transpose(1, 2)

output = output.contiguous()

output = output.reshape(N, -1, d_v * num_heads)
```

假设刚刚完成：

```python
output = torch.matmul(attns, V)
```

此时：

```text
output.shape = (2, 2, 4, 2)
```

我们暂时只观察第一个样本，并且用连续的数字模拟每一个特征值。

#### 5.4.1 观察原始数据

```text
              头0

BOS          [0, 1]
cat          [2, 3]
chases       [4, 5]
dog          [6, 7]


              头1

BOS          [8, 9]
cat          [10, 11]
chases       [12, 13]
dog          [14, 15]
```

底层内存的排列顺序为：

```text
头0的所有token                   头1的所有token
┌───────────────────┐           ┌───────────────────────┐
[0,1,2,3,4,5,6,7,                8,9,10,11,12,13,14,15]
```

当前：

```text
shape  = (2, 2, 4, 2)
stride = (16, 8, 2, 1)
```

#### 5.4.2 执行 `transpose(1, 2)`

我们希望将同一个 token 的两个头合并。

交换维度之后，逻辑上变成：

```text
             头0        头1

BOS         [0,1]      [8,9]
cat         [2,3]      [10,11]
chases      [4,5]      [12,13]
dog         [6,7]      [14,15]
```

此时：

```text
shape  = (2, 4, 2, 2)
stride = (16, 2, 8, 1)
```

虽然逻辑上同一个 token 的两个头已经放在一起了，但是物理内存仍然是：

```text
[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]
```

假设现在要合并 BOS 的两个头，需要访问：

```text
头0：[0, 1]  → 内存偏移量 0、1
头1：[8, 9]  → 内存偏移量 8、9
```

它们在内存中相隔了一段距离。

#### 5.4.3 执行 `contiguous()`

```python
output = output.contiguous()
```

这一步会重新排列数据。

```text
原始内存：

[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]

重新排列后：

[0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15]
 └─────┘  └───────┘  └────────┘  └────────┘
   BOS       cat        chases       dog
```

现在同一个 token 对应的两个头，在物理内存中也连续了。

```text
shape  = (2, 4, 2, 2)
stride = (16, 4, 2, 1)
```

#### 5.4.4 执行 `reshape()`

```python
output = output.reshape(2, 4, 4)
```

将最后两个维度合并。

得到：

```text
[
    [0, 1, 8, 9],
    [2, 3, 10, 11],
    [4, 5, 12, 13],
    [6, 7, 14, 15]
]
```

至此，成功完成多头拼接。

<a id="sec-5-5"></a>

### 5.5 如果不执行 `contiguous()` 会怎样？

这里还有一个很重要的知识点，`view()` 和 `reshape()` 的区别。

假设：

```python
output = output.transpose(1, 2)
```

此时张量处于非连续状态。

如果直接执行：

```python
output = output.view(2, 4, 4)
```

在我们这个例子中会报错。

```text
RuntimeError: view size is not compatible
with input tensor's size and stride
```

因为当前的内存布局无法在保持数据逻辑顺序的前提下，直接合并最后两个维度。

但是执行：

```python
output = output.reshape(2, 4, 4)
```

却可以正常运行。

这是因为 `reshape()` 在无法直接创建视图时，可以自动复制数据。

因此对于网站中的这段代码，下面三种写法都能得到正确结果。

```python
# 写法一
output = output.transpose(1, 2).contiguous().view(2, 4, 4)

# 写法二
output = output.transpose(1, 2).contiguous().reshape(2, 4, 4)

# 写法三
output = output.transpose(1, 2).reshape(2, 4, 4)
```

我在你的环境中实际验证过这三种写法。

对于这个例子，第三种写法虽然省略了显式的 `contiguous()`，但仍然需要在底层进行数据复制。

<a id="sec-6"></a>

## 6. 理解 `view()`、`reshape()` 和 `contiguous()`

你对 `Q` 拆分多头的整个过程理解得完全正确。不过这里有两个容易混淆的概念，我们分别来看。

<a id="sec-6-1"></a>

### 6.1 为什么 `view` 和 `reshape` 都可以拆分和合并多头？

首先，你需要重新认识一下这两个函数。

**`view()` 和 `reshape()` 都是用来改变张量形状的函数，它们都可以拆分多头，也都可以合并多头。**

具体是拆分还是合并，取决于你传入的目标形状。

#### 6.1.1 拆分多头

回顾一下我们之前的代码。

```python
Q = self.W_Q(Q).view(N, -1, num_heads, d_k).transpose(1, 2)
```

假设线性投影后的形状为 `(2, 4, 4)`。

我们可以把这行代码拆开来写。

```python
Q = self.W_Q(Q)          # (2, 4, 4)

Q = Q.view(2, 4, 2, 2)   # (2, 4, 2, 2)

Q = Q.transpose(1, 2)    # (2, 2, 4, 2)
```

其中 `view()` 完成了这样的操作。

假设第一个 token 的向量为：

```text
[1, 2, 3, 4]
```

经过 `view()` 后：

```python
[
    [1, 2],  # 第一个头
    [3, 4]   # 第二个头
]
```

那么我们能不能用 `reshape()` 完成同样的操作呢？

当然可以。

```python
Q = self.W_Q(Q).reshape(N, -1, num_heads, d_k).transpose(1, 2)
```

计算结果完全一样。

#### 6.1.2 合并多头

经过 Attention 计算后，我们得到了：

```python
output = torch.matmul(attns, V)
```

此时形状为 `(2, 2, 4, 2)`。

接下来需要将两个头的结果拼接起来。

```python
output = output.transpose(1, 2)  # (2, 4, 2, 2)

output = output.contiguous()     # (2, 4, 2, 2)

output = output.view(2, 4, 4)    # (2, 4, 4)
```

假设第一个 token 的两个头计算结果分别为：

```python
[
    [1, 2],  # 第一个头
    [3, 4]   # 第二个头
]
```

经过 `view()` 后：

```text
[1, 2, 3, 4]
```

同样，这里也可以换成：

```python
output = output.reshape(2, 4, 4)
```

所以整个过程中，`view()` 和 `reshape()` 都可以完成下面的操作。

```text
             (2, 4, 4)
                 ↕
           view / reshape
                 ↕
           (2, 4, 2, 2)
```

往下是拆分，往上是合并。

#### 6.1.3 那么 `view` 和 `reshape` 到底有什么区别？

区别在于**当现有内存布局无法直接支持目标形状时，是否允许复制数据。**

| 对比项                     | view() | reshape()          |
| -------------------------- | ------ | ------------------ |
| 改变张量形状               | 可以   | 可以               |
| 拆分多头                   | 可以   | 可以               |
| 合并多头                   | 可以   | 可以               |
| 复制底层数据               | 不允许 | 必要时允许         |
| 当前内存布局不支持目标形状 | 报错   | 自动复制并调整布局 |

所以之前提到的三种写法都成立。

```python
# 写法一
output = output.transpose(1, 2).contiguous().view(2, 4, 4)

# 写法二
output = output.transpose(1, 2).contiguous().reshape(2, 4, 4)

# 写法三
output = output.transpose(1, 2).reshape(2, 4, 4)
```

我用你 WSL 虚拟环境中的 PyTorch 实际验证了一下，在这个例子中：

| 写法   | 数据复制次数 | 谁负责复制 |
| ------ | ------------ | ---------- |
| 写法一 | 1            | contiguous |
| 写法二 | 1            | contiguous |
| 写法三 | 1            | reshape    |

而下面这种写法会报错。

```python
output = output.transpose(1, 2).view(2, 4, 4)
```

因为此时转置后的内存布局无法直接完成最后两个维度的合并。

你现阶段可以这样记忆：

- `view()`：我要改变形状，并且必须复用原来的底层数据。
- `reshape()`：我要改变形状，必要时可以复制数据。
- `transpose()`：我要交换两个维度。
- `contiguous()`：我要让数据按照当前维度的逻辑顺序连续存储。

<a id="sec-6-2"></a>

### 6.2 为什么 `contiguous()` 会产生 512 MiB 的数据读写量？

这里的关键在于理解，**将不连续的张量变成连续的张量，具体是怎么实现的。**

#### 6.2.1 回顾一下转置前的内存布局

假设经过 Attention 计算之后：

```text
output.shape = (2, 2, 4, 2)
```

为了方便观察，我们只看第一个样本。

```python
[
    # 第一个头
    [
        [0, 1],    # token 0
        [2, 3],    # token 1
        [4, 5],    # token 2
        [6, 7]     # token 3
    ],

    # 第二个头
    [
        [8, 9],    # token 0
        [10, 11],  # token 1
        [12, 13],  # token 2
        [14, 15]   # token 3
    ]
]
```

假设此时内存连续，实际的存储顺序为：

```text
内存位置  0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15
存储数据  0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15
          └───── 第一个头 ─────┘  └────── 第二个头 ──────┘
```

#### 6.2.2 执行 `transpose()`

```python
output = output.transpose(1, 2)
```

形状变成 `(2, 4, 2, 2)`。

逻辑上，第一个样本现在长这样：

```python
[
    [[0, 1], [8, 9]],      # token 0
    [[2, 3], [10, 11]],    # token 1
    [[4, 5], [12, 13]],    # token 2
    [[6, 7], [14, 15]]     # token 3
]
```

但是，**此时底层内存中的数据一个都没有移动。**

```text
实际存储顺序
0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15
```

假如现在要读取 token 0 的全部特征，就需要依次访问：

```text
内存位置 0 → 1 → 8 → 9
```

这就是之前我们讲过的跳跃式读取。

#### 6.2.3 执行 `contiguous()`

```python
output = output.contiguous()
```

为了让同一个 token 的所有特征在内存中连续存储，PyTorch 需要分配一块新的内存，并按照当前逻辑顺序复制数据。

```text
旧内存（按照 head 排列）

0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15

                    ↓ 读取
                    ↓ 重新排列
                    ↓ 写入

新内存（按照 token 排列）

0  1  8  9 | 2  3  10 11 | 4  5  12 13 | 6  7  14 15
└─token 0─┘ └──token 1──┘ └──token 2──┘ └──token 3──┘
```

例如数字 `8`，原本存储在旧内存的位置 `8`，现在需要存储到新内存的位置 `2`。

GPU 需要执行两个动作：

1. 从旧内存的位置 `8` 读取数据。
2. 将数据写入新内存的位置 `2`。

其他元素也要完成相应的复制操作。

此时再执行：

```python
output = output.view(2, 4, 4)
```

就可以直接完成多头合并，无需再次复制数据。

#### 6.2.4 512 MiB 是怎么算出来的？

回到之前举的大模型例子。

假设：

| 参数       | 数值 |
| ---------- | ---- |
| batch_size | 16   |
| num_heads  | 32   |
| seq_len    | 2048 |
| d_v        | 128  |
| 数据类型   | FP16 |

张量形状为：

```text
(16, 32, 2048, 128)
```

总元素数量为：

$$
16\times32\times2048\times128 =134217728
$$

FP16 每个元素占用 2 字节，因此整个张量占用：

$$
134217728\times2 =268435456\text{ Bytes} =256\text{ MiB}
$$

当执行一次需要复制数据的 `contiguous()` 时：

| 操作                 | 数据量      |
| -------------------- | ----------- |
| 从旧显存读取全部数据 | 256 MiB     |
| 向新显存写入全部数据 | 256 MiB     |
| **总读写量**         | **512 MiB** |

注意区分两个概念。

- **额外显存占用**为 256 MiB，用于存放新的张量。
- **数据读写量**为 512 MiB，因为每个元素都需要读取一次、写入一次。

这里的 512 MiB 是理论逻辑读写量，实际 GPU 显存总线流量还会受到缓存等因素影响。如果张量本身已经连续，调用 `contiguous()` 就不需要这次复制。

#### 6.2.5 这和 AI Infra 有什么关系？

你会发现，执行 `contiguous()` 的过程中，我们没有做矩阵乘法，没有做 Softmax，甚至没有改变任何元素的数值，却产生了 512 MiB 的数据读写量。

这也是为什么 AI Infra 中非常重视内存布局。

假如我们能够让 Attention 算子在计算完成时，直接按照下面的布局写入显存：

```text
(batch_size, seq_len, num_heads, d_v)
```

那么后续就可以直接执行：

```python
output = output.view(batch_size, seq_len, d_model)
```

从而省去一次额外的数据搬运。

**这就是 AI Infra 中常见的一类优化思路，通过设计合适的内存布局，减少不必要的数据搬运，即使数学计算量完全没有减少，也有可能提高模型运行速度。**

<a id="sec-7"></a>

## 7. 位置编码

这里你需要回忆一下，**`self.pos_emb` 究竟是一个什么东西。**

<a id="sec-7-1"></a>

### 7.1 `self.pos_emb` 是一张查找表

回顾一下之前的初始化代码。

```python
self.pos_emb = nn.Embedding.from_pretrained(
    pos_sinusoid_embedding(512, 512),
    freeze=True
)
```

执行完这段代码之后，`self.pos_emb` 内部就已经存储了一个 `(512, 512)` 的位置编码矩阵。

```python
self.pos_emb.weight.shape  # (512, 512)
```

为了方便理解，我们把它缩小成 `(5, 4)`，即支持 5 个位置，每个位置用 4 个数字表示。

| 位置索引 | 特征0   | 特征1   | 特征2  | 特征3  |
| -------- | ------- | ------- | ------ | ------ |
| 0        | 0.0000  | 1.0000  | 0.0000 | 1.0000 |
| 1        | 0.8415  | 0.5403  | 0.0100 | 1.0000 |
| 2        | 0.9093  | -0.4161 | 0.0200 | 0.9998 |
| 3        | 0.1411  | -0.9900 | 0.0300 | 0.9996 |
| 4        | -0.7568 | -0.6536 | 0.0400 | 0.9992 |

这张表已经提前计算好了。

<a id="sec-7-2"></a>

### 7.2 传入 `tensor([0, 1, 2])` 时发生了什么？

```python
positions = torch.tensor([0, 1, 2])

PE = self.pos_emb(positions)
```

这里传入的张量中的每一个数字都代表一个**行索引**。

```text
输入索引                  查表结果

   0  ───────→  [0.0000,  1.0000, 0.0000, 1.0000]

   1  ───────→  [0.8415,  0.5403, 0.0100, 1.0000]

   2  ───────→  [0.9093, -0.4161, 0.0200, 0.9998]
```

最终得到：

```text
PE = tensor([
    [0.0000,  1.0000, 0.0000, 1.0000],
    [0.8415,  0.5403, 0.0100, 1.0000],
    [0.9093, -0.4161, 0.0200, 0.9998]
])
```

所以形状变化为：

```python
positions.shape  # (3,)
PE.shape         # (3, 4)
```

实际上，这里的操作可以等价理解为：

```python
PE = self.pos_emb.weight[positions]
```

也就是从已有矩阵中取出指定的三行。

<a id="sec-7-3"></a>

### 7.3 回到我们原来的 512 维

由于原来的查找表中，每个位置都对应一个 512 维的向量。

```text
tensor([0, 1, 2])
        ↓  ↓  ↓
        │  │  └──→ 512 个数字
        │  └─────→ 512 个数字
        └────────→ 512 个数字
```

所以自然得到一个 `(3, 512)` 的矩阵。

<a id="sec-7-4"></a>

### 7.4 `nn.Embedding` 的通用形状变化规律

你可以记住一个非常简单的规律。

**`nn.Embedding` 会保留输入张量的所有维度，并在最后追加一个 Embedding 维度。**

假设：

```python
embedding = nn.Embedding(10000, 512)
```

那么：

| 输入内容                         | 输入 shape | 输出 shape    |
| -------------------------------- | ---------- | ------------- |
| `tensor(2)`                      | `()`       | `(512,)`      |
| `tensor([2])`                    | `(1,)`     | `(1, 512)`    |
| `tensor([0, 1, 2])`              | `(3,)`     | `(3, 512)`    |
| `tensor([[0, 1, 2], [3, 4, 5]])` | `(2, 3)`   | `(2, 3, 512)` |

这也和我们之前学过的 **Token Embedding 完全是同一种查表机制**。

- Token Embedding 根据 token ID 查找对应的词向量。
- Position Embedding 根据位置 ID 查找对应的位置向量。

区别是前者的向量通常通过训练得到，当前使用的正弦位置编码则通过数学公式提前计算得到。

<a id="sec-8"></a>

## 8. 前馈神经网络 FFN

我们现在来到 [9.4 Position-wise FFN](https://caomaolufei.github.io/AIInfraGuide/guides/模块一-前置知识/transformer/32-transformer全貌及代码实现/#94-position-wise-ffn)。

这一小节的代码比之前的多头注意力简单很多，但是 FFN 在 Transformer 中非常重要，甚至在很多大模型中，FFN 占据了整个模型大部分的参数量。

我们分四个部分来学习。

1. 复习 FFN 的作用和数学公式。
2. 举一个完整的计算实例。
3. 逐行讲解 9.4 小节的代码。
4. 理解 FFN 为什么能够同时处理所有 token。

<a id="sec-8-1"></a>

### 8.1 复习前馈网络 FFN

#### 8.1.1 FFN 在 Transformer 中的作用

FFN 的全称是 Feed-Forward Network，前馈神经网络。

先回顾一下原始 Transformer 中一个 Encoder Layer 的结构。

```text
输入 X
   ↓
Multi-Head Attention
   ↓
残差连接 + LayerNorm
   ↓
FFN                       ← 我们现在学习的部分
   ↓
残差连接 + LayerNorm
   ↓
输出 Y
```

我们之前学习多头注意力的时候，经常使用「猫追狗」这个例子。

经过 Attention 之后，每个 token 都可以获取其他 token 的信息。

```text
猫 ← 获取猫、追、狗的信息
追 ← 获取猫、追、狗的信息
狗 ← 获取猫、追、狗的信息
```

那么获取完其他 token 的信息之后，还需要对这些信息进行进一步的加工和处理。

这个工作就交给了 FFN。

你可以暂时这样理解两者的分工。

| 模块      | 主要作用                              |
| --------- | ------------------------------------- |
| Attention | 不同 token 之间的信息交互             |
| FFN       | 每个 token 内部的特征加工和非线性变换 |

假设经过 Attention 和第一次残差连接、LayerNorm 之后，得到三个 token 的向量。

```python
[
    [0.1, 0.3, 0.5, 0.7],  # 猫
    [0.2, 0.4, 0.6, 0.8],  # 追
    [0.3, 0.5, 0.7, 0.9]   # 狗
]
```

FFN 会分别处理这三个向量。

```text
猫的向量 ──→ FFN ──→ 新的猫向量

追的向量 ──→ FFN ──→ 新的追向量

狗的向量 ──→ FFN ──→ 新的狗向量
```

这里有两个非常重要的特点。

- **每个 token 独立进行计算。**
- **所有 token 共享同一套 FFN 权重参数。**

这也是网站将其称为 **Position-wise FFN（逐位置前馈网络）** 的原因。

#### 8.1.2 FFN 的数学公式

原始 Transformer 中的 FFN 使用下面的公式。

$$
\boxed{ FFN(X)=ReLU(XW_1+b_1)W_2+b_2 }
$$

把它拆开来看，实际上只有三个主要步骤。

##### 第一步，线性升维

$$
H_1=XW_1+b_1
$$

将每个 token 的特征维度从 `d_model` 扩大到 `d_ff`。

##### 第二步，非线性激活

$$
H_2=ReLU(H_1)
$$

ReLU 的数学公式为：

$$
ReLU(x)=\max(0,x)
$$

例如：

```text
输入 = [-3, 2, -1, 5, 0]

输出 = [0, 2, 0, 5, 0]
```

负数变成 0，正数保持不变。

##### 第三步，线性降维

$$
Y=H_2W_2+b_2
$$

将特征维度从 `d_ff` 恢复到 `d_model`。

整个计算过程为：

```text
输入向量
   ↓
Linear 1       升维
   ↓
ReLU           非线性激活
   ↓
Linear 2       降维
   ↓
输出向量
```

#### 8.1.3 什么是 `d_model` 和 `d_ff`？

假设使用原始 Transformer 的经典配置。

```python
d_model = 512
d_ff = 2048
```

那么每个 token 的特征维度变化过程为：

```text
        512 维
           ↓
       Linear 1
           ↓
       2048 维
           ↓
         ReLU
           ↓
       2048 维
           ↓
       Linear 2
           ↓
        512 维
```

其中：

- `d_model` 是 Transformer 的隐藏维度。
- `d_ff` 是 FFN 内部的中间隐藏维度。

原始 Transformer 通常使用：

$$
d_{ff}=4\times d_{model}
$$

这个 4 倍是模型设计时选择的超参数，并没有数学规定必须是 4 倍。

#### 8.1.4 为什么要先升维，再降维？

升维可以让网络获得更多的中间特征，用于学习更加丰富的特征组合。

例如，假设一个 token 只有两个特征。

$$
x=[a,b]
$$

经过升维之后，我们可以得到四个特征。

$$
H=[a,b,a-b,b-a]
$$

接下来经过激活函数，再将这些中间特征重新组合，就能够构造出一些更加复杂的函数。

而最后恢复到 `d_model`，是为了方便后续的残差连接和下一层 Transformer 的计算。

例如：

```text
X.shape       = (2, 3, 512)
FFN(X).shape  = (2, 3, 512)
```

这样才能直接执行：

```python
Y = X + FFN(X)
```

#### 8.1.5 为什么中间必须加入激活函数？

这个问题其实我们在第二章数学基础的仿射变换中学习过。

假设去掉 ReLU。

$$
Y=(XW_1+b_1)W_2+b_2
$$

展开得到：

$$
Y=XW_1W_2+b_1W_2+b_2
$$

令：

$$
W=W_1W_2
$$

$$
b=b_1W_2+b_2
$$

那么：

$$
Y=XW+b
$$

你会发现，连续执行两次线性层，最终仍然可以合并成一次仿射变换。

即使中间从 512 维扩大到了 2048 维，也没有获得这种非线性表达能力。

因此需要引入 ReLU 等非线性激活函数，让网络能够学习更加复杂的关系。

<a id="sec-8-2"></a>

### 8.2 完整的 FFN 计算实例

我们还是使用「猫追狗」这三个 token。

为了方便手算，这次将隐藏维度设置得小一点。

```python
batch_size = 1
seq_len = 3
d_model = 2
d_ff = 4
```

假设前面的 Attention 等操作完成之后，得到输入矩阵：

$$
X=
\begin{bmatrix}
2 & 1 \\
1 & 3 \\
2 & 2
\end{bmatrix}
$$

对应：

```python
X = [
    [2, 1],  # 猫
    [1, 3],  # 追
    [2, 2]   # 狗
]
```

为了方便演示，下面人为指定两组权重矩阵，偏置全部设置为 0，暂时关闭 Dropout。

实际模型中的权重会通过训练学习得到。

#### 8.2.1 第一步，线性升维

假设第一个权重矩阵为：

$$
W_1=
\begin{bmatrix}
1 & 0 & 1 & -1 \\
0 & 1 & -1 & 1
\end{bmatrix}
$$

形状为 `(2, 4)`。

执行：

$$
H_1=XW_1
$$

首先单独观察「猫」这个 token。

$$
[2,1]
\begin{bmatrix}
1 & 0 & 1 & -1 \\
0 & 1 & -1 & 1
\end{bmatrix}
$$

分别计算四个特征。

$$
h_1=2\times1+1\times0=2
$$

$$
h_2=2\times0+1\times1=1
$$

$$
h_3=2\times1+1\times(-1)=1
$$

$$
h_4=2\times(-1)+1\times1=-1
$$

因此得到：

```text
猫 = [2, 1, 1, -1]
```

同样计算其他两个 token。

最终得到：

$$
H_1=
\begin{bmatrix}
2 & 1 & 1 & -1 \\
1 & 3 & -2 & 2 \\
2 & 2 & 0 & 0
\end{bmatrix}
$$

```python
H1 = [
    [2, 1,  1, -1],  # 猫
    [1, 3, -2,  2],  # 追
    [2, 2,  0,  0]   # 狗
]
```

形状变化为：

```text
(3, 2) × (2, 4) = (3, 4)
```

完成升维。

#### 8.2.2 第二步，经过 ReLU 激活函数

执行：

$$
H_2=ReLU(H_1)
$$

将所有负数变成 0。

```python
# 激活之前
[
    [2, 1,  1, -1],
    [1, 3, -2,  2],
    [2, 2,  0,  0]
]

# 激活之后
[
    [2, 1, 1, 0],
    [1, 3, 0, 2],
    [2, 2, 0, 0]
]
```

得到：

$$
H_2=
\begin{bmatrix}
2 & 1 & 1 & 0 \\
1 & 3 & 0 & 2 \\
2 & 2 & 0 & 0
\end{bmatrix}
$$

形状仍然为 `(3, 4)`。

#### 8.2.3 第三步，线性降维

假设第二个权重矩阵为：

$$
W_2=
\begin{bmatrix}
1 & 0 \\
1 & 0 \\
0 & 1 \\
0 & 1
\end{bmatrix}
$$

形状为 `(4, 2)`。

执行：

$$
Y=H_2W_2
$$

依然单独观察「猫」这个 token。

$$
[2,1,1,0]
\begin{bmatrix}
1 & 0 \\
1 & 0 \\
0 & 1 \\
0 & 1
\end{bmatrix}
$$

第一个输出特征：

$$
2\times1+1\times1+1\times0+0\times0=3
$$

第二个输出特征：

$$
2\times0+1\times0+1\times1+0\times1=1
$$

得到：

```text
猫 = [3, 1]
```

同样计算所有 token。

最终得到：

$$
Y=
\begin{bmatrix}
3 & 1 \\
4 & 2 \\
4 & 0
\end{bmatrix}
$$

整个过程汇总如下。

| token | 原始输入 | 第一次线性变换 | ReLU        | 第二次线性变换 |
| ----- | -------- | -------------- | ----------- | -------------- |
| 猫    | `[2,1]`  | `[2,1,1,-1]`   | `[2,1,1,0]` | `[3,1]`        |
| 追    | `[1,3]`  | `[1,3,-2,2]`   | `[1,3,0,2]` | `[4,2]`        |
| 狗    | `[2,2]`  | `[2,2,0,0]`    | `[2,2,0,0]` | `[4,0]`        |

#### 8.2.4 这个 FFN 到底学习到了什么？

这里我们再深入一点，你就能够理解 FFN 的意义了。

观察刚才人为设计的权重矩阵。

假设输入为：

$$
X=[a,b]
$$

经过第一层线性变换：

$$
H_1=[a,b,a-b,b-a]
$$

经过 ReLU：

$$
H_2=[ \max(0,a), \max(0,b), \max(0,a-b), \max(0,b-a) ]
$$

经过第二层线性变换：

$$
Y=[ \max(0,a)+\max(0,b), \max(0,a-b)+\max(0,b-a) ]
$$

而我们知道：

$$
\max(0,a-b)+\max(0,b-a)=|a-b|
$$

所以，对于刚才这些非负数输入，最终 FFN 实现的功能就是：

$$
\boxed{Y=[a+b,\ |a-b|]}
$$

验证一下。

| 输入    | 两数之和 | 两数之差的绝对值 | 输出    |
| ------- | -------- | ---------------- | ------- |
| `[2,1]` | 3        | 1                | `[3,1]` |
| `[1,3]` | 4        | 2                | `[4,2]` |
| `[2,2]` | 4        | 0                | `[4,0]` |

这就是一个非常直观的非线性特征加工实例。

原始输入中只有两个数字，经过 FFN 之后，我们获得了两个新的特征，其中一个甚至是两个数字之差的绝对值。

**单独一个线性层无法对任意输入实现绝对值这样的非线性函数。**

真实大模型中的 FFN 会通过训练，自动学习大量更加复杂的特征组合。

<a id="sec-8-3"></a>

### 8.3 逐行讲解 `PoswiseFFN` 的代码

现在我们回到 [网站 9.4 小节](https://caomaolufei.github.io/AIInfraGuide/guides/模块一-前置知识/transformer/32-transformer全貌及代码实现/#94-position-wise-ffn) 的实现。

```python
class PoswiseFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, p: float = 0.):
        super(PoswiseFFN, self).__init__()

        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=p)

    def forward(self, X):
        out = self.fc1(X)
        out = self.relu(out)
        out = self.fc2(out)
        return self.dropout(out)
```

其实你会发现，刚才我们手算的整个过程，在 PyTorch 中只需要几行代码就可以实现。

#### 8.3.1 定义 FFN 类

```python
class PoswiseFFN(nn.Module):
```

定义一个名为 `PoswiseFFN` 的类，继承 PyTorch 的 `nn.Module`。

- `Poswise` 是 Position-wise 的缩写，表示逐位置处理。
- `FFN` 表示前馈神经网络。
- `nn.Module` 是 PyTorch 中神经网络模块的基类。

和之前写的 `MultiHeadAttention` 一样。

继承 `nn.Module` 之后，就可以使用 PyTorch 提供的参数管理、子模块管理、设备迁移等功能。

例如：

```python
ffn = PoswiseFFN(512, 2048)

ffn.parameters()
ffn.to("cuda")
ffn.train()
ffn.eval()
```

#### 8.3.2 定义初始化函数

```python
def __init__(self, d_model: int, d_ff: int, p: float = 0.):
```

创建一个 FFN 对象时，会自动调用这个初始化函数。

| 参数    | 含义                 | 示例 |
| ------- | -------------------- | ---- |
| self    | 当前实例对象         | —    |
| d_model | 输入和输出的特征维度 | 512  |
| d_ff    | FFN 中间层的特征维度 | 2048 |
| p       | Dropout 的置零概率   | 0.1  |

其中：

```python
p: float = 0.
```

等价于：

```python
p: float = 0.0
```

表示默认关闭 Dropout。

例如创建一个对象：

```python
ffn = PoswiseFFN(
    d_model=512,
    d_ff=2048,
    p=0.1
)
```

#### 8.3.3 调用父类初始化函数

```python
super(PoswiseFFN, self).__init__()
```

这一行和之前 MultiHeadAttention 中的初始化逻辑完全一样。

调用父类 `nn.Module` 的初始化函数，让 PyTorch 建立管理模型参数和子模块所需的内部结构。

也可以使用更加简洁的写法：

```python
super().__init__()
```

#### 8.3.4 创建第一个全连接层

```python
self.fc1 = nn.Linear(d_model, d_ff)
```

这里的 `fc` 是 Fully Connected 的缩写，表示全连接层。

假设：

```python
self.fc1 = nn.Linear(512, 2048)
```

表示将输入的最后一个特征维度从 512 变换到 2048。

对应刚才的数学公式：

$$
H_1=XW_1+b_1
$$

这一行代码会创建两组可学习参数。

```python
self.fc1.weight.shape  # (2048, 512)
self.fc1.bias.shape    # (2048,)
```

这里有一个需要特别注意的地方。

我们刚才手算时使用的权重矩阵是：

```text
W1.shape = (512, 2048)
```

为什么 PyTorch 创建的权重矩阵是 `(2048, 512)` 呢？

因为 [PyTorch 的 nn.Linear](https://docs.pytorch.org/docs/main/generated/torch.nn.Linear.html) 实际上使用的是下面这个公式。

$$
Y=XA^T+b
$$

PyTorch 按照 `(out_features, in_features)` 的形式存储权重，在计算时使用其转置。

所以实际计算过程为：

```text
X                 (3, 512)
fc1.weight        (2048, 512)
fc1.weight.T      (512, 2048)

矩阵乘法
(3, 512) × (512, 2048)

输出              (3, 2048)
```

这一步的转置由 `nn.Linear` 内部负责，我们自己写代码时不需要额外调用 `.transpose()`。

#### 8.3.5 创建第二个全连接层

```python
self.fc2 = nn.Linear(d_ff, d_model)
```

假设：

```python
self.fc2 = nn.Linear(2048, 512)
```

这一步负责将特征维度从 2048 恢复到 512。

对应数学公式：

$$
Y=H_2W_2+b_2
$$

同样创建两组可学习参数。

```python
self.fc2.weight.shape  # (512, 2048)
self.fc2.bias.shape    # (512,)
```

所以整个 FFN 中包含四组可学习参数。

| 参数       | 形状          | 参数量        |
| ---------- | ------------- | ------------- |
| fc1.weight | `(2048, 512)` | 1,048,576     |
| fc1.bias   | `(2048,)`     | 2,048         |
| fc2.weight | `(512, 2048)` | 1,048,576     |
| fc2.bias   | `(512,)`      | 512           |
| **总计**   |               | **2,099,712** |

仅仅一个 FFN 就包含大约 210 万个可学习参数。

另外，你可能注意到这里没有像之前多头注意力一样手动执行：

```python
nn.init.normal_(...)
```

因为 `nn.Linear` 在创建时就会自动初始化权重和偏置，网站这里直接使用了 PyTorch 默认的初始化方式。

#### 8.3.6 创建 ReLU 激活函数

```python
self.relu = nn.ReLU(inplace=True)
```

创建一个 ReLU 激活函数模块。

例如：

```python
relu = nn.ReLU()

X = torch.tensor([-2., 3., -1., 5.])

Y = relu(X)
```

得到：

```text
tensor([0., 3., 0., 5.])
```

##### 什么是 `inplace=True`？

`inplace` 表示是否在原有张量上直接修改数据。

这个概念和我们之前学习的 `masked_fill_()` 有些类似。

**当 inplace=False 时：**

```python
X = torch.tensor([-2., 3., -1., 5.])

relu = nn.ReLU(inplace=False)

Y = relu(X)
```

计算之后：

```text
X = [-2., 3., -1., 5.]
Y = [ 0., 3.,  0., 5.]
```

原始 X 保持不变，产生一个新的结果张量。

**当 inplace=True 时：**

```python
X = torch.tensor([-2., 3., -1., 5.])

relu = nn.ReLU(inplace=True)

Y = relu(X)
```

计算之后：

```text
X = [0., 3., 0., 5.]
Y = [0., 3., 0., 5.]
```

此时 X 和 Y 共享同一块底层数据。

这样可以减少额外的内存分配。

不过需要注意，如果原始数据还需要参与后续计算或反向传播，随意使用原地操作可能导致错误，因此不能在所有情况下都使用 `inplace=True`。

#### 8.3.7 创建 Dropout 模块

```python
self.dropout = nn.Dropout(p=p)
```

这个模块之前在多头注意力中也出现过。

它主要用于缓解训练过程中的过拟合。

假设：

```python
p = 0.5
```

输入为：

```python
X = [1., 2., 3., 4.]
```

训练时可能得到：

```text
Y = [2., 0., 6., 0.]
```

每个元素有 50% 的概率被置零，保留的元素乘以：

$$
\frac{1}{1-p}=2
$$

这样可以保持输出的期望不变。

当模型进入推理模式时：

```python
ffn.eval()
```

Dropout 就会直接返回输入值。

在我们刚才的手算例子中，设置的是 `p=0`，所以 Dropout 不产生影响。

------

到这里，`__init__()` 初始化函数就全部讲完了。

需要注意，**以上代码主要负责创建各个神经网络模块和初始化参数，真正的数据计算发生在下面的 forward() 中。**

#### 8.3.8 定义前向传播函数

```python
def forward(self, X):
```

假设创建 FFN 对象并调用它。

```python
ffn = PoswiseFFN(512, 2048)

Y = ffn(X)
```

和之前学习的 MultiHeadAttention 一样，PyTorch 会通过 `nn.Module` 的调用机制执行 `forward()` 函数。

假设输入为：

```text
X.shape = (2, 3, 512)
```

表示：

```text
2    → batch 中有两句话
3    → 每句话有三个 token
512  → 每个 token 有 512 个特征
```

#### 8.3.9 执行第一次线性变换

```python
out = self.fc1(X)
```

相当于执行：

$$
out=XW_1+b_1
$$

形状变化：

```text
(2, 3, 512)
     ↓
Linear(512, 2048)
     ↓
(2, 3, 2048)
```

每个 token 都从 512 维扩大到了 2048 维。

#### 8.3.10 执行 ReLU 激活函数

```python
out = self.relu(out)
```

将张量中的所有负数置零。

形状保持不变。

```text
(2, 3, 2048)
      ↓
    ReLU
      ↓
(2, 3, 2048)
```

#### 8.3.11 执行第二次线性变换

```python
out = self.fc2(out)
```

对应：

$$
out=outW_2+b_2
$$

形状变化：

```text
(2, 3, 2048)
      ↓
Linear(2048, 512)
      ↓
(2, 3, 512)
```

恢复到原始隐藏维度。

#### 8.3.12 执行 Dropout 并返回结果

```python
return self.dropout(out)
```

训练过程中按照设置的概率随机将部分元素置零。

最终输出形状为：

```text
(2, 3, 512)
```

至此，整个 FFN 的前向传播就完成了。

<a id="sec-8-4"></a>

### 8.4 为什么 FFN 可以同时处理所有 token？

网站 9.4 中还有一句非常值得理解的话。

> 用 `nn.Linear` 实现，直接作用于最后一维，无需转置。

为什么可以这样做呢？

回顾一下我们的输入：

```text
X.shape = (2, 3, 512)
```

实际上总共有：

$$
2\times3=6
$$

个 token。

我们可以从数学上将其理解为一个 `(6, 512)` 的二维矩阵。

```text
第1句话 token0    ── 512个数字
第1句话 token1    ── 512个数字
第1句话 token2    ── 512个数字
第2句话 token0    ── 512个数字
第2句话 token1    ── 512个数字
第2句话 token2    ── 512个数字
```

这 6 个 token 共享同一个权重矩阵。

因此可以一次性执行矩阵乘法。

$$
\underbrace{(6,512)}_{X} \times \underbrace{(512,2048)}_{W_1} = \underbrace{(6,2048)}_{H}
$$

再按照原来的 batch 和序列维度组织结果。

```text
(2, 3, 512)
      ↓
   逻辑上展开
      ↓
(6, 512)
      ↓
   矩阵乘法
      ↓
(6, 2048)
      ↓
   恢复形状
      ↓
(2, 3, 2048)
```

PyTorch 的 `nn.Linear` 已经支持这种多维输入，因此无需我们自己编写循环或者调用 `view()`。

这也是为什么我们只需要写：

```python
out = self.fc1(X)
```

就可以完成所有 token 的计算。

**从 AI Infra 的角度来看，这一点也很重要。**

虽然 FFN 在数学上独立处理每个 token，但是在硬件执行时，可以将大量 token 的计算组织成一次大型 GEMM，从而充分利用 GPU 的并行计算能力。

这就和我们第二章数学基础中学习的 GEMM 联系起来了。

<a id="sec-8-5"></a>

### 8.5 FFN 小结与各层输出形状

最后将整个 FFN 的代码与数学公式对应起来。

| 代码                | 数学操作      | 输出形状       |
| ------------------- | ------------- | -------------- |
| 输入 X              | X             | `(2, 3, 512)`  |
| `self.fc1(X)`       | H₁ = XW₁ + b₁ | `(2, 3, 2048)` |
| `self.relu(out)`    | H₂ = ReLU(H₁) | `(2, 3, 2048)` |
| `self.fc2(out)`     | Y = H₂W₂ + b₂ | `(2, 3, 512)`  |
| `self.dropout(out)` | Dropout(Y)    | `(2, 3, 512)`  |

我已经使用你的 WSL PyTorch 虚拟环境验证了上面的手算实例，输出结果完全一致，没有改动你的代码。

你现在可以接着 `pos_sinusoid_embedding()` 后面，手写这个 `PoswiseFFN` 类了。

写完这一小节之后，我们就已经拥有了构建原始 Transformer 的几个核心组件。

- ✅ 9.1 三种 Mask
- ✅ 9.2 Multi-Head Attention
- ✅ 9.3 正弦位置编码
- ✅ 9.4 前馈网络 FFN

接下来的 **9.5 EncoderLayer 与 Encoder**，就是把我们之前亲手编写的这些零散组件真正组装起来了。

<a id="sec-9"></a>

## 9. EncoderLayer 和 Encoder

我们现在来到 [9.5 EncoderLayer 与 Encoder](https://caomaolufei.github.io/AIInfraGuide/guides/模块一-前置知识/transformer/32-transformer全貌及代码实现/#95-encoderlayer-与-encoder)。

这一节非常有意思，因为我们之前手写的各个组件终于要组装起来了。

回顾一下之前完成的工作。

| 小节    | 实现的组件                | 功能                           |
| ------- | ------------------------- | ------------------------------ |
| 9.1     | get_len_mask 等           | 生成注意力掩码                 |
| 9.2     | MultiHeadAttention        | 多头注意力                     |
| 9.3     | pos_sinusoid_embedding    | 生成正弦位置编码               |
| 9.4     | PoswiseFFN                | 前馈神经网络                   |
| **9.5** | **EncoderLayer、Encoder** | **将上述组件组装成完整编码器** |

我们分四个部分来学习。

1. 复习 EncoderLayer 和 Encoder 的区别。
2. 举一个完整的计算实例。
3. 逐行讲解 EncoderLayer 的代码。
4. 逐行讲解 Encoder 的代码。

<a id="sec-9-1"></a>

### 9.1 EncoderLayer 和 Encoder 的区别

#### 9.1.1 什么是 EncoderLayer？

EncoderLayer 表示**单个编码器层**。

在原始 Transformer 中，一个 EncoderLayer 主要由以下几个部分组成。

```text
                  输入 X
                    │
          ┌─────────┴─────────┐
          │                   │
          ↓                   │
 Multi-Head Self-Attention    │
          │                   │
          ↓                   │
          + ←─────────────────┘  残差连接
          │
       LayerNorm
          │
          ├───────────────────┐
          │                   │
          ↓                   │
         FFN                  │
          │                   │
          ↓                   │
          + ←─────────────────┘  残差连接
          │
       LayerNorm
          │
          ↓
        输出 Y
```

对应的数学公式为：

$$
H=LayerNorm_1(X+Attention(X,X,X))
$$

$$
Y=LayerNorm_2(H+FFN(H))
$$

之前学习 Transformer 的时候，我们介绍过 Pre-Norm 和 Post-Norm。

这里采用的是原始 Transformer 的 **Post-Norm 结构**，即先执行子层计算和残差相加，再进行 LayerNorm。

一个 EncoderLayer 内部包含：

- 一个多头自注意力模块。
- 一个 FFN 模块。
- 两次残差连接。
- 两个 LayerNorm 模块。

#### 9.1.2 什么是 Encoder？

Encoder 表示完整的编码器。

它负责给输入添加位置编码，然后让数据依次经过多个 EncoderLayer。

原始 Transformer 的经典配置使用 6 个 EncoderLayer。

```text
输入向量 X
    ↓
加上正弦位置编码
    ↓
Dropout
    ↓
┌──────────────────────┐
│    EncoderLayer 1    │
│    Attention + FFN   │
└──────────────────────┘
    ↓
┌──────────────────────┐
│    EncoderLayer 2    │
│    Attention + FFN   │
└──────────────────────┘
    ↓
┌──────────────────────┐
│    EncoderLayer 3    │
│    Attention + FFN   │
└──────────────────────┘
    ↓
┌──────────────────────┐
│    EncoderLayer 4    │
│    Attention + FFN   │
└──────────────────────┘
    ↓
┌──────────────────────┐
│    EncoderLayer 5    │
│    Attention + FFN   │
└──────────────────────┘
    ↓
┌──────────────────────┐
│    EncoderLayer 6    │
│    Attention + FFN   │
└──────────────────────┘
    ↓
Encoder 最终输出
    ↓
提供给 Decoder 的 Cross-Attention
```

所以二者的关系可以简单表示为：

$$
\boxed{Encoder=\text{位置编码}+Dropout+N\text{个}EncoderLayer}
$$

这里按照网站 9.5 的实现描述，输入特征的初始映射由 Encoder 外部完成。

#### 9.1.3 为什么需要堆叠多个 EncoderLayer？

继续使用之前的例子。

```text
猫 追 狗
```

假设第一个 EncoderLayer 中，「猫」通过 Attention 获取了「追」和「狗」的信息。

经过这一层 FFN 的加工之后，「猫」得到一个新的向量。

到了第二个 EncoderLayer，「猫」又可以和经过第一层加工后的「追」「狗」进行信息交互。

从数学上看：

$$
X_1=EncoderLayer_1(X_0)
$$

$$
X_2=EncoderLayer_2(X_1)
$$

$$
X_3=EncoderLayer_3(X_2)
$$

随着层数增加，模型可以对已经融合上下文的信息进行多次非线性加工，学习更加复杂的特征关系。

这里有一个非常重要的知识点。

**每个 EncoderLayer 的网络结构可以完全相同，但是它们通常拥有各自独立的权重参数。**

例如：

```text
EncoderLayer 1
    W_Q1、W_K1、W_V1、W_out1
    W_FFN1、W_FFN2
    LayerNorm 参数
             ↓
EncoderLayer 2
    W_Q2、W_K2、W_V2、W_out2
    自己的 FFN 参数
    自己的 LayerNorm 参数
```

这和前面学习的 FFN 参数共享问题需要区分开。

| 场景                                                       | 是否共享权重 |
| ---------------------------------------------------------- | ------------ |
| 同一个 EncoderLayer 中不同 token 使用的 FFN                | 共享         |
| 同一个 EncoderLayer 中不同 token 使用的 Q 投影矩阵         | 共享         |
| 第一个 EncoderLayer 和第二个 EncoderLayer 的 FFN           | 独立         |
| 第一个 EncoderLayer 和第二个 EncoderLayer 的注意力投影矩阵 | 独立         |

<a id="sec-9-2"></a>

### 9.2 举一个完整的 Encoder 计算实例

这次我使用了你自己手写的 MultiHeadAttention 和长度掩码，在你的 WSL PyTorch 环境中搭建了一个临时的两层 Encoder，实际运行了一遍。

为了方便观察，我们设置下面这些参数。

```python
batch_size = 2
seq_len = 3
d_model = 4
num_heads = 2
d_ff = 8
num_layers = 2
```

每个注意力头的维度为：

$$
d_k=d_v=\frac{4}{2}=2
$$

暂时关闭所有 Dropout。

#### 9.2.1 第一步，准备输入

假设我们有两句话。

```text
第一句话：猫 追 狗
第二句话：狗 跑 PAD
```

第二句话只有两个 token，所以需要补齐一个 PAD。

假设已经得到了输入特征向量。

```python
X = torch.tensor([
    [
        [0.1, 0.2, 0.3, 0.4],  # 猫
        [0.2, 0.4, 0.1, 0.3],  # 追
        [0.5, 0.6, 0.7, 0.8]   # 狗
    ],
    [
        [0.5, 0.6, 0.7, 0.8],  # 狗
        [0.5, 0.3, 0.2, 0.1],  # 跑
        [0.0, 0.0, 0.0, 0.0]   # PAD
    ]
])
```

形状为：

```text
X.shape = (2, 3, 4)
```

同时记录每句话的真实长度。

```python
X_lens = torch.tensor([3, 2])
```

#### 9.2.2 第二步，生成注意力掩码

调用我们之前 9.1 小节手写的函数。

```python
mask = get_len_mask(
    b=2,
    max_len=3,
    feat_lens=X_lens,
    device=X.device
)
```

得到：

```text
tensor([
    [
        [False, False, False],
        [False, False, False],
        [False, False, False]
    ],
    [
        [False, False, True],
        [False, False, True],
        [False, False, True]
    ]
])
```

形状为 `(2, 3, 3)`。

第二句话的最后一个 token 是 PAD，因此所有 Query 都不能关注最后一个 Key。

记住这里 Encoder 执行的是双向自注意力，所以不需要 Decoder 中用来屏蔽未来位置的因果掩码。

#### 9.2.3 第三步，加上正弦位置编码

调用 9.3 小节中的位置编码函数，得到：

```python
PE = [
    [0.00000,  1.00000, 0.00000, 1.00000],
    [0.84147,  0.54030, 0.01000, 0.99995],
    [0.90930, -0.41615, 0.02000, 0.99980]
]
```

执行：

```python
out = X + PE
```

通过广播机制：

```text
X.shape       (2, 3, 4)
PE.shape         (3, 4)
                  ↓
out.shape     (2, 3, 4)
```

为了方便观察，接下来我们只跟踪第一句话中的「追」这个 token。

```python
# 原始向量
[0.2, 0.4, 0.1, 0.3]

# 位置编码
[0.84147, 0.54030, 0.01000, 0.99995]

# 相加之后
[1.04147, 0.94030, 0.11000, 1.29995]
```

#### 9.2.4 第四步，进入第一个 EncoderLayer

下面是我实际运行得到的结果，模型权重使用随机初始化，固定了随机种子 42，尚未训练。

##### ① 执行多头自注意力

```python
context = self.multi_head_attn(
    enc_in, enc_in, enc_in, attn_mask
)
```

「追」这个 token 经过多头自注意力计算后得到：

```python
context = [-1.90861, 1.75220, -0.85915, 0.84936]
```

##### ② 第一次残差连接

将原始输入与注意力结果逐元素相加。

```python
residual = [ 1.04147, 0.94030,  0.11000, 1.29995]

context  = [-1.90861, 1.75220, -0.85915, 0.84936]
```

得到：

```text
[-0.86714, 2.69250, -0.74915, 2.14931]
```

##### ③ 第一次 LayerNorm

```python
out = self.norm1(residual + context)
```

得到：

```text
[-1.02894, 1.15966, -0.95640, 0.82568]
```

##### ④ 经过 FFN

```python
out = self.poswise_ffn(out)
```

经过升维、ReLU、降维之后得到：

```text
[0.07115, -0.10273, 0.03350, -0.24714]
```

##### ⑤ 第二次残差连接

将第一次 LayerNorm 的输出与 FFN 的输出相加。

```text
[-1.02894,  1.15966, -0.95640,  0.82568]
                     +
[ 0.07115, -0.10273,  0.03350, -0.24714]
```

得到：

```text
[-0.95779, 1.05693, -0.92289, 0.57854]
```

##### ⑥ 第二次 LayerNorm

```python
out = self.norm2(residual + out)
```

得到：

```text
[-1.00138, 1.24907, -0.96240, 0.71471]
```

至此，第一个 EncoderLayer 的计算完成。

#### 9.2.5 第五步，进入第二个 EncoderLayer

直接将第一个 EncoderLayer 的完整输出作为第二个 EncoderLayer 的输入。

重复执行：

```text
多头自注意力
      ↓
残差连接
      ↓
LayerNorm
      ↓
FFN
      ↓
残差连接
      ↓
LayerNorm
```

最终，「追」这个 token 的向量变成：

```text
[0.03861, 1.18090, -1.57421, 0.35471]
```

整个过程汇总如下。

| 计算阶段            | 「追」对应的向量                 |
| ------------------- | -------------------------------- |
| 原始输入            | `[0.200, 0.400, 0.100, 0.300]`   |
| 加入位置编码        | `[1.041, 0.940, 0.110, 1.300]`   |
| EncoderLayer 1 输出 | `[-1.001, 1.249, -0.962, 0.715]` |
| EncoderLayer 2 输出 | `[0.039, 1.181, -1.574, 0.355]`  |

注意下面两个特点。

**第一，位置编码只在进入第一个 EncoderLayer 之前添加一次。**

**第二，每个 EncoderLayer 的输入和输出形状完全相同，但是其中的数值发生了变化。**

------

<a id="sec-9-3"></a>

### 9.3 逐行讲解 EncoderLayer 的代码

我们先看网站中第一个类的实现。

```python
class EncoderLayer(nn.Module):

    def __init__(self, dim: int, n: int, dff: int,
                 dropout_posffn: float, dropout_attn: float):

        assert dim % n == 0
        super(EncoderLayer, self).__init__()

        hdim = dim // n

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.multi_head_attn = MultiHeadAttention(
            hdim, hdim, dim, n, dropout_attn
        )

        self.poswise_ffn = PoswiseFFN(
            dim, dff, p=dropout_posffn
        )

    def forward(self, enc_in, attn_mask):

        residual = enc_in
        context = self.multi_head_attn(
            enc_in, enc_in, enc_in, attn_mask
        )
        out = self.norm1(residual + context)

        residual = out
        out = self.poswise_ffn(out)
        out = self.norm2(residual + out)

        return out
```

#### 9.3.1 定义 EncoderLayer 类

```python
class EncoderLayer(nn.Module):
```

定义一个编码器层，继承 `nn.Module`。

这一点和之前的 MultiHeadAttention、PoswiseFFN 完全一样。

这里值得注意的是，之前我们自己定义的 `MultiHeadAttention` 和 `PoswiseFFN`，现在也可以像 `nn.Linear` 一样作为另一个神经网络模块的组成部分。

这就是 PyTorch 中常见的模块嵌套。

```text
EncoderLayer
    ├── MultiHeadAttention
    │       ├── W_Q
    │       ├── W_K
    │       ├── W_V
    │       ├── W_out
    │       └── Dropout
    │
    ├── LayerNorm 1
    │
    ├── PoswiseFFN
    │       ├── Linear 1
    │       ├── ReLU
    │       ├── Linear 2
    │       └── Dropout
    │
    └── LayerNorm 2
```

#### 9.3.2 初始化函数

```python
def __init__(self, dim: int, n: int, dff: int,
             dropout_posffn: float, dropout_attn: float):
```

网站这里的变量命名和之前稍微有些不同。

| 当前变量       | 之前的变量 | 含义                      | 示例 |
| -------------- | ---------- | ------------------------- | ---- |
| dim            | d_model    | 隐藏维度                  | 512  |
| n              | num_heads  | 注意力头数                | 8    |
| dff            | d_ff       | FFN 中间维度              | 2048 |
| dropout_posffn | p          | FFN 的 Dropout 概率       | 0.1  |
| dropout_attn   | p          | Attention 的 Dropout 概率 | 0.1  |

例如创建一个编码器层。

```python
layer = EncoderLayer(
    dim=512,
    n=8,
    dff=2048,
    dropout_posffn=0.1,
    dropout_attn=0.1
)
```

#### 9.3.3 检查隐藏维度能否被头数整除

```python
assert dim % n == 0
```

`%` 表示取余数。

`assert` 表示断言，检查条件是否成立。

例如：

```python
512 % 8 == 0  # True
```

说明可以将 512 个特征均匀拆分成 8 个头。

如果设置：

```python
dim = 512
n = 7
```

那么：

```python
512 % 7 == 0  # False
```

程序就会抛出 `AssertionError`。

因为当前这种多头注意力实现要求所有头具有相同的特征维度。

#### 9.3.4 调用父类初始化函数

```python
super(EncoderLayer, self).__init__()
```

调用 `nn.Module` 的初始化函数，让 PyTorch 建立管理子模块和参数所需要的内部结构。

也可以简写为：

```python
super().__init__()
```

#### 9.3.5 计算每个头的维度

```python
hdim = dim // n
```

`//` 表示整除。

假设：

```python
dim = 512
n = 8
```

那么：

```text
hdim = 512 // 8
     = 64
```

在网站的这个实现中：

$$
d_k=d_v=hdim=64
$$

对应之前讲解的拆分多头过程。

```text
(2, 3, 512)
      ↓ view
(2, 3, 8, 64)
      ↓ transpose
(2, 8, 3, 64)
```

#### 9.3.6 创建两个 LayerNorm

```python
self.norm1 = nn.LayerNorm(dim)
self.norm2 = nn.LayerNorm(dim)
```

假设：

```python
dim = 512
```

那么就创建了两个 LayerNorm 模块。

```python
self.norm1 = nn.LayerNorm(512)
self.norm2 = nn.LayerNorm(512)
```

其中：

- `norm1` 用于 Attention 残差相加之后。
- `norm2` 用于 FFN 残差相加之后。

##### 复习一下 LayerNorm

假设输入为：

```text
X.shape = (2, 3, 512)
```

LayerNorm 会对每个 token 自己的 512 个特征分别计算均值和方差。

公式为：

$$
\mu=\frac{1}{d}\sum_{i=1}^{d}x_i
$$

$$
\sigma^2=\frac{1}{d}\sum_{i=1}^{d}(x_i-\mu)^2
$$

$$
y_i=\gamma_i \frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}} +\beta_i
$$

之前我们也讨论过，LayerNorm 包含两组可学习参数。

- γ 用于缩放。
- β 用于平移。

所以执行：

```python
self.norm1 = nn.LayerNorm(512)
```

会创建：

```python
self.norm1.weight.shape  # (512,) 对应 γ（gamma）
self.norm1.bias.shape    # (512,) 对应 β（beta）
```

`norm2` 同样会创建自己独立的两组参数。[PyTorch LayerNorm 文档](https://docs.pytorch.org/docs/main/generated/torch.nn.LayerNorm.html)

因此两个 LayerNorm 一共拥有：

$$
2\times(512+512)=2048
$$

个可学习参数。

#### 9.3.7 创建多头注意力模块

```python
self.multi_head_attn = MultiHeadAttention(
    hdim, hdim, dim, n, dropout_attn
)
```

这里终于用到了你之前手写的类。

回顾一下你在 `transformer.py` 里面定义的初始化函数。

```python
def __init__(self, d_k, d_v, d_model, num_heads, p=0.):
```

两者一一对应。

| 传入参数     | 接收参数  | 示例值 |
| ------------ | --------- | ------ |
| hdim         | d_k       | 64     |
| hdim         | d_v       | 64     |
| dim          | d_model   | 512    |
| n            | num_heads | 8      |
| dropout_attn | p         | 0.1    |

所以这一行实际上等价于：

```python
self.multi_head_attn = MultiHeadAttention(
    d_k=64,
    d_v=64,
    d_model=512,
    num_heads=8,
    p=0.1
)
```

在执行这一行的时候，就会进入你之前手写的 `MultiHeadAttention.__init__()`，创建并初始化：

```python
self.W_Q
self.W_K
self.W_V
self.W_out
self.dropout
```

此时还没有进行 Attention 的前向计算。

#### 9.3.8 创建 FFN 模块

```python
self.poswise_ffn = PoswiseFFN(
    dim, dff, p=dropout_posffn
)
```

这里使用的是我们上一小节学习的 FFN 类。

相当于：

```python
self.poswise_ffn = PoswiseFFN(
    d_model=512,
    d_ff=2048,
    p=0.1
)
```

内部会创建：

```python
self.fc1 = nn.Linear(512, 2048)
self.fc2 = nn.Linear(2048, 512)
self.relu = nn.ReLU(inplace=True)
self.dropout = nn.Dropout(p=0.1)
```

至此，一个完整的 EncoderLayer 所需要的神经网络模块全部初始化完成。

------

#### 9.3.9 定义前向传播函数

```python
def forward(self, enc_in, attn_mask):
```

这个函数接收两个输入。

| 参数      | 含义                   | 形状示例      |
| --------- | ---------------------- | ------------- |
| enc_in    | 当前编码器层的输入向量 | `(2, 3, 512)` |
| attn_mask | Encoder 的注意力掩码   | `(2, 3, 3)`   |

对于第一个 EncoderLayer，`enc_in` 是已经添加了位置编码的输入。

对于第二个 EncoderLayer，`enc_in` 是第一个 EncoderLayer 的输出。

以此类推。

#### 9.3.10 保存第一次残差连接需要使用的输入

```python
residual = enc_in
```

`residual` 表示残差。

这里为什么需要先保存输入呢？

因为后续 Attention 计算完成之后，需要执行：

$$
X+Attention(X)
$$

因此需要保留原始输入 X。

```text
enc_in ────────────────┐
   │                   │
   ↓                   │
Attention              │ residual
   │                   │
   ↓                   │
context                │
   │                   │
   └──────── + ────────┘
             ↓
          LayerNorm
```

##### 这里会发生数据复制吗？

```python
residual = enc_in
```

不会。

这是一个普通的 Python 对象赋值，两个变量指向同一个张量对象。

```text
enc_in   ──────┐
               ├──→ 同一个 Tensor
residual ──────┘
```

如果执行：

```python
residual = enc_in.clone()
```

才会创建一份新的张量数据。

你之前手写的注意力模块没有原地修改 `enc_in` 的数据，因此这里直接保存引用就可以了。

#### 9.3.11 执行多头自注意力

```python
context = self.multi_head_attn(
    enc_in, enc_in, enc_in, attn_mask
)
```

这里可能是你第一次看到同一个变量连续传入三次。

为什么呢？

回顾一下你自己写的 MultiHeadAttention 的前向函数。

```python
def forward(self, Q, K, V, attn_mask):
```

因此参数对应关系为：

```python
Q = enc_in
K = enc_in
V = enc_in
attn_mask = attn_mask
```

这正是 Self-Attention 的特点，Q、K、V 的输入来源相同。

但是要注意，进入多头注意力内部之后，还需要分别经过不同的线性投影。

```python
Q = self.W_Q(Q)
K = self.W_K(K)
V = self.W_V(V)
```

因此：

$$
Q=XW_Q+b_Q
$$

$$
K=XW_K+b_K
$$

$$
V=XW_V+b_V
$$

由于三组投影参数不同，最终计算得到的 Q、K、V 通常也不同。

整个过程我们已经在 9.2 中学习过了。

```text
                enc_in
                   │
        ┌──────────┼──────────┐
        ↓          ↓          ↓
       W_Q        W_K        W_V
        ↓          ↓          ↓
        Q          K          V
        │          │          │
        └────┬─────┘          │
             ↓                │
          QKᵀ/√d_k            │
             ↓                │
            Mask              │
             ↓                │
          Softmax             │
             │                │
             └────── × ───────┘
                     ↓
                  合并多头
                     ↓
                    W_out
                     ↓
                   context
```

最后得到：

```text
context.shape = (2, 3, 512)
```

这里的 `context` 就是我们之前 MultiHeadAttention 中最后返回的 `output`。

#### 9.3.12 第一次残差连接和 LayerNorm

```python
out = self.norm1(residual + context)
```

拆开之后相当于：

```python
out = residual + context
out = self.norm1(out)
```

形状变化为：

```text
residual      (2, 3, 512)
context       (2, 3, 512)
                   ↓ 逐元素相加
out           (2, 3, 512)
                   ↓ LayerNorm
out           (2, 3, 512)
```

对应数学公式：

$$
H=LayerNorm_1(X+Attention(X))
$$

至此，EncoderLayer 的前半部分计算完成。

#### 9.3.13 保存第二次残差连接需要使用的输入

```python
residual = out
```

这里又出现了一次 `residual`。

注意，两次保存的数据不同。

```python
# 第一次
residual = enc_in
```

保存的是整个 EncoderLayer 的原始输入。

```python
# 第二次
residual = out
```

保存的是经过 Attention、第一次残差连接和 LayerNorm 之后的结果。

数学上对应：

$$
residual=H
$$

因为接下来要执行：

$$
H+FFN(H)
$$

#### 9.3.14 执行 FFN

```python
out = self.poswise_ffn(out)
```

调用上一小节实现的 FFN 的 `forward()` 函数。

内部依次执行：

```python
out = self.fc1(X)
out = self.relu(out)
out = self.fc2(out)
out = self.dropout(out)
```

形状变化：

```text
(2, 3, 512)
      ↓ Linear
(2, 3, 2048)
      ↓ ReLU
(2, 3, 2048)
      ↓ Linear
(2, 3, 512)
      ↓ Dropout
(2, 3, 512)
```

#### 9.3.15 第二次残差连接和 LayerNorm

```python
out = self.norm2(residual + out)
```

对应数学公式：

$$
Y=LayerNorm_2(H+FFN(H))
$$

最终形状依然为：

```text
(2, 3, 512)
```

#### 9.3.16 返回当前编码器层的结果

```python
return out
```

至此，一个 EncoderLayer 的完整前向传播完成了。

你可以将整个 `forward()` 简化理解为下面两条数学公式。

$$
\boxed{H=LN_1(X+MHA(X,X,X))}
$$

$$
\boxed{Y=LN_2(H+FFN(H))}
$$

------

<a id="sec-9-4"></a>

### 9.4 逐行讲解完整 Encoder 的代码

刚才我们实现了单个 EncoderLayer。

接下来需要将多个 EncoderLayer 组装起来。

```python
class Encoder(nn.Module):

    def __init__(self, dropout_emb, dropout_posffn, dropout_attn,
                 num_layers, enc_dim, num_heads, dff, tgt_len):

        super(Encoder, self).__init__()

        self.tgt_len = tgt_len

        self.pos_emb = nn.Embedding.from_pretrained(
            pos_sinusoid_embedding(tgt_len, enc_dim),
            freeze=True
        )

        self.emb_dropout = nn.Dropout(dropout_emb)

        self.layers = nn.ModuleList([
            EncoderLayer(
                enc_dim, num_heads, dff,
                dropout_posffn, dropout_attn
            )
            for _ in range(num_layers)
        ])

    def forward(self, X, X_lens, mask=None):

        seq_len = X.size(1)

        out = X + self.pos_emb(
            torch.arange(seq_len, device=X.device)
        )

        out = self.emb_dropout(out)

        for layer in self.layers:
            out = layer(out, mask)

        return out
```

#### 9.4.1 初始化 Encoder

```python
class Encoder(nn.Module):
```

定义完整编码器类。

```python
def __init__(self, dropout_emb, dropout_posffn, dropout_attn,
             num_layers, enc_dim, num_heads, dff, tgt_len):
```

这里的参数比较多，我们逐个看一下。

| 参数           | 含义                            | 示例 |
| -------------- | ------------------------------- | ---- |
| dropout_emb    | 添加位置编码之后的 Dropout 概率 | 0.1  |
| dropout_posffn | FFN 的 Dropout 概率             | 0.1  |
| dropout_attn   | Attention 的 Dropout 概率       | 0.1  |
| num_layers     | EncoderLayer 的数量             | 6    |
| enc_dim        | Encoder 隐藏维度，即 d_model    | 512  |
| num_heads      | 每层的注意力头数                | 8    |
| dff            | FFN 中间隐藏维度                | 2048 |
| tgt_len        | 位置编码表支持的最大序列长度    | 2048 |

例如：

```python
encoder = Encoder(
    dropout_emb=0.1,
    dropout_posffn=0.1,
    dropout_attn=0.1,
    num_layers=6,
    enc_dim=512,
    num_heads=8,
    dff=2048,
    tgt_len=2048
)
```

#### 9.4.2 调用父类初始化函数并保存属性

```python
super(Encoder, self).__init__()

self.tgt_len = tgt_len
```

第一行初始化父类。

第二行将传入的最大位置编码长度保存为对象的成员变量。

例如：

```python
encoder.tgt_len  # 2048
```

注意，网站这里的 `tgt_len` 变量名可能有点容易引起误解。

在这个 Encoder 的实现中，它实际决定位置编码表的行数，可以理解为 `max_seq_len`。

假设当前只输入了三个 token，实际序列长度依然是 3。

#### 9.4.3 创建固定的正弦位置编码表

```python
self.pos_emb = nn.Embedding.from_pretrained(
    pos_sinusoid_embedding(tgt_len, enc_dim),
    freeze=True
)
```

这个就是我们在 9.3 小节刚刚讨论过的内容。

我们将它拆开来看。

##### 第一步，生成位置编码矩阵

```python
PE = pos_sinusoid_embedding(2048, 512)
```

得到：

```text
PE.shape = (2048, 512)
```

表示提前为 2048 个位置分别生成 512 维的位置编码向量。

##### 第二步，创建位置编码查找表

```python
self.pos_emb = nn.Embedding.from_pretrained(
    PE,
    freeze=True
)
```

将提前生成的位置编码矩阵转换成一个 PyTorch Embedding 模块。

`freeze=True` 表示这个权重矩阵不参与训练更新。[PyTorch Embedding 文档](https://docs.pytorch.org/docs/main/generated/torch.nn.Embedding.html)

之后只需要传入位置索引，就可以查找对应的位置编码。

```python
positions = torch.tensor([0, 1, 2])

PE = self.pos_emb(positions)
```

得到：

```text
PE.shape = (3, 512)
```

这正好对应你之前问我的那个问题。

#### 9.4.4 创建 Embedding Dropout

```python
self.emb_dropout = nn.Dropout(dropout_emb)
```

这个 Dropout 用于输入特征和位置编码相加之后。

至此，教程的 Encoder 中一共有三种不同位置的 Dropout。

| Dropout        | 作用位置                   |
| -------------- | -------------------------- |
| dropout_emb    | 输入向量与位置编码相加之后 |
| dropout_attn   | Attention 的 Softmax 之后  |
| dropout_posffn | FFN 的第二次线性变换之后   |

#### 9.4.5 创建多个 EncoderLayer

```python
self.layers = nn.ModuleList([
    EncoderLayer(
        enc_dim, num_heads, dff,
        dropout_posffn, dropout_attn
    )
    for _ in range(num_layers)
])
```

我认为这是整个 9.5 小节中最需要你关注的一段代码，因为这里同时涉及 Python 列表推导式和 PyTorch 的模块管理机制。

我们拆开来看。

##### ① 什么是列表推导式？

先看一个简单的 Python 例子。

```python
numbers = [i for i in range(5)]
```

等价于：

```python
numbers = []

for i in range(5):
    numbers.append(i)
```

最终得到：

```text
[0, 1, 2, 3, 4]
```

再回到网站中的代码。

```python
[
    EncoderLayer(...)
    for _ in range(num_layers)
]
```

假设：

```python
num_layers = 6
```

那么它相当于：

```python
layers = []

for _ in range(6):

    layer = EncoderLayer(
        512, 8, 2048, 0.1, 0.1
    )

    layers.append(layer)
```

也就是创建六个独立的 EncoderLayer 实例。

##### ② 这里的下划线 `_` 是什么意思？

```python
for _ in range(6):
```

`_` 是一个普通的 Python 变量名。

按照 Python 编程习惯，如果我们只需要循环六次，并不关心当前循环是第几次，就可以使用 `_`。

下面两种写法在这里具有相同的效果。

```python
for i in range(6):
    layer = EncoderLayer(...)
for _ in range(6):
    layer = EncoderLayer(...)
```

##### ③ 为什么使用 `nn.ModuleList`？

我们已经知道 Python 本身有列表。

```python
layers = []
```

为什么还需要 `nn.ModuleList()`？

因为 PyTorch 需要知道当前神经网络中到底包含哪些子模块。

假设我们使用普通列表保存模块。

```python
self.layers = [
    EncoderLayer(...),
    EncoderLayer(...),
    EncoderLayer(...)
]
```

这些对象虽然可以正常调用，但仅通过普通 Python 列表存储时，PyTorch 不会自动将列表内部的模块注册到父模块中。

因此可能出现：

```python
encoder.parameters()
```

无法获取这些层的参数。

```python
encoder.to("cuda")
```

无法自动将这些层的参数移动到 GPU。

```python
encoder.state_dict()
```

无法自动保存这些层的权重。

而使用 [nn.ModuleList](https://docs.pytorch.org/docs/main/generated/torch.nn.ModuleList.html)，就可以让 PyTorch 正确注册和管理每一个子模块。

它同时也支持普通列表的访问方式。

```python
self.layers[0]  # 第一个 EncoderLayer
self.layers[1]  # 第二个 EncoderLayer
self.layers[2]  # 第三个 EncoderLayer
```

##### ④ 六个 EncoderLayer 的权重是否相同？

这里还有一个非常容易犯的错误。

网站中的写法：

```python
self.layers = nn.ModuleList([
    EncoderLayer(...)
    for _ in range(6)
])
```

每次循环都会创建一个新的 EncoderLayer 对象，因此六层拥有独立的权重参数。

但是如果你写成：

```python
layer = EncoderLayer(...)

self.layers = nn.ModuleList(
    [layer] * 6
)
```

就会变成：

```text
layers[0] ──┐
layers[1] ──┤
layers[2] ──┤
layers[3] ──┼──→ 同一个 EncoderLayer 对象
layers[4] ──┤
layers[5] ──┘
```

六层会共享同一套权重。

因此，这两个写法在模型结构上有本质区别。

------

#### 9.4.6 定义 Encoder 的前向传播函数

```python
def forward(self, X, X_lens, mask=None):
```

这里接收三个参数。

| 参数   | 含义               | 示例          |
| ------ | ------------------ | ------------- |
| X      | 输入特征张量       | `(2, 3, 512)` |
| X_lens | 每条序列的真实长度 | `[3, 2]`      |
| mask   | 注意力掩码         | `(2, 3, 3)`   |

这里有两个需要注意的地方。

**第一，X 已经是特征向量了。**

网站这个 Encoder 类内部没有定义 Token Embedding。

后面 9.7 和 9.8 的实例实际上使用输入特征经过一个线性层映射到 512 维，再交给 Encoder。

如果我们处理文本，也可以先在外部进行 Token Embedding，再传入 Encoder。

**第二，网站这里的 `X_lens` 参数实际上没有在 forward 函数内部使用。**

你可以仔细看一下后面的代码，整个函数都没有引用它。

网站在 9.7 组装完整 Transformer 的时候，会提前在外部根据 `X_lens` 创建 mask，再将 mask 传入 Encoder。

这个细节非常重要。

#### 9.4.7 获取当前序列长度

```python
seq_len = X.size(1)
```

假设：

```text
X.shape = (2, 3, 512)
```

那么：

```python
X.size(0)  # 2
X.size(1)  # 3
X.size(2)  # 512
```

因此：

```python
seq_len = 3
```

这里获得的是当前 batch 补齐之后的序列长度。

注意区分下面三个变量。

```python
tgt_len = 2048         # 位置编码表容量

seq_len = 3            # 当前输入的序列长度

X_lens = [3, 2]        # 每句话的真实长度
```

#### 9.4.8 给输入添加位置编码

```python
out = X + self.pos_emb(
    torch.arange(seq_len, device=X.device)
)
```

这一句可以拆成三步。

##### 第一步，生成位置编号

```python
positions = torch.arange(
    seq_len,
    device=X.device
)
```

得到：

```text
tensor([0, 1, 2])
```

`device=X.device` 表示让创建的位置索引张量与 X 位于同一个设备。

例如：

```text
X.device = cuda:0
```

那么 positions 也会创建在 `cuda:0` 上。

##### 第二步，查找位置编码

```python
PE = self.pos_emb(positions)
```

得到：

```text
PE.shape = (3, 512)
```

##### 第三步，利用广播机制相加

```python
out = X + PE
```

```text
X.shape       (2, 3, 512)

PE.shape         (3, 512)
                    ↓ 广播
              (2, 3, 512)
                    ↓ 相加
out.shape     (2, 3, 512)
```

至此，输入特征已经包含位置信息。

#### 9.4.9 执行 Dropout

```python
out = self.emb_dropout(out)
```

对添加位置编码之后的输入执行 Dropout。

形状不发生变化。

```text
out.shape = (2, 3, 512)
```

#### 9.4.10 依次执行所有 EncoderLayer

```python
for layer in self.layers:
    out = layer(out, mask)
```

这是完整 Encoder 中最核心的两行代码。

假设我们之前创建了六个 EncoderLayer。

那么展开之后相当于：

```python
out = self.layers[0](out, mask)

out = self.layers[1](out, mask)

out = self.layers[2](out, mask)

out = self.layers[3](out, mask)

out = self.layers[4](out, mask)

out = self.layers[5](out, mask)
```

或者我们将每次计算的输出保存为不同的变量，更方便理解。

```python
X0 = X + PE

X1 = self.layers[0](X0, mask)

X2 = self.layers[1](X1, mask)

X3 = self.layers[2](X2, mask)

X4 = self.layers[3](X3, mask)

X5 = self.layers[4](X4, mask)

X6 = self.layers[5](X5, mask)
```

这里暂时省略了输入 Dropout。

每一层的输出都会成为下一层的输入。

并且每一次：

```python
out = layer(out, mask)
```

都会调用刚才实现的 `EncoderLayer.forward()`，完整执行一次：

```python
residual = enc_in

context = self.multi_head_attn(
    enc_in, enc_in, enc_in, attn_mask
)

out = self.norm1(residual + context)

residual = out

out = self.poswise_ffn(out)

out = self.norm2(residual + out)
```

##### 为什么每层都使用同一个 mask？

因为虽然每层输出的特征数值发生了变化，但是 token 的位置和有效长度没有变化。

假设原始输入是：

```text
猫 追 狗
狗 跑 PAD
```

经过第一个 EncoderLayer 之后，第二句话中的第三个位置仍然对应 PAD。

所以每一层都需要屏蔽这个位置作为 Key 的贡献。

我也实际验证了一下这个行为。将 PAD 位置的输入向量修改为其他数值，观察第二句话中前两个有效 token 的最终输出变化。

| 实验                          | 有效 token 输出的最大绝对变化 |
| ----------------------------- | ----------------------------- |
| 正确传入 mask                 | 0                             |
| 只传入 X_lens，使用 mask=None | 1.7598                        |

这个结果来自前面的小模型实验。

此外，Padding Mask 屏蔽的是对应的 Key 位置，所以 PAD 自己作为 Query 时仍然可能产生非零输出。

#### 9.4.11 返回 Encoder 的最终输出

```python
return out
```

返回最后一个 EncoderLayer 的计算结果。

```text
enc_out.shape = (2, 3, 512)
```

这里的每一个 token 向量都已经经过六层注意力交互和六层 FFN 的特征加工。

后续这些向量会提供给 Decoder 的 Cross-Attention，作为生成 K 和 V 的输入。

------

<a id="sec-9-5"></a>

### 9.5 一个完整 Encoder 究竟有多少参数？

我们顺便再复习一下之前学习的模型参数量计算。

假设：

```python
d_model = 512
num_heads = 8
d_ff = 2048
num_layers = 6
```

#### 9.5.1 单个 EncoderLayer 的参数量

##### Multi-Head Attention

包含四个线性层。

$$
4\times(512\times512+512) =1,050,624
$$

##### FFN

包含两个线性层。

$$
512\times2048+2048 +2048\times512+512 =2,099,712
$$

##### 两个 LayerNorm

$$
2\times(512+512)=2,048
$$

总计：

| 模块                  | 可学习参数量  |
| --------------------- | ------------- |
| Multi-Head Attention  | 1,050,624     |
| FFN                   | 2,099,712     |
| LayerNorm × 2         | 2,048         |
| **单个 EncoderLayer** | **3,152,384** |

#### 9.5.2 六个 EncoderLayer 的参数量

$$
6\times3,152,384=18,914,304
$$

也就是说，这个 Encoder 拥有大约 **1891 万个可学习参数**。

此外还存在一个固定的位置编码表。

$$
2048\times512=1,048,576
$$

由于设置了 `freeze=True`，这些位置编码数值占用存储空间，但不计入可学习参数量。

------

<a id="sec-9-6"></a>

### 9.6 Encoder 小结与数据流示意图

最后将整个 Encoder 的数据流串起来。

```text
输入 X                         (2, 3, 512)
    ↓
添加正弦位置编码               (2, 3, 512)
    ↓
Embedding Dropout              (2, 3, 512)
    ↓
┌────────────────────────────────────────┐
│              EncoderLayer              │
│                                        │
│  Q、K、V 投影           (2, 3, 512)    │
│          ↓                             │
│  拆分多头               (2, 8, 3, 64)  │
│          ↓                             │
│  Attention Scores       (2, 8, 3, 3)   │
│          ↓                             │
│  Mask + Softmax                        │
│          ↓                             │
│  加权求和 V             (2, 8, 3, 64)  │
│          ↓                             │
│  合并多头 + W_out       (2, 3, 512)    │
│          ↓                             │
│  残差连接 + LayerNorm   (2, 3, 512)    │
│          ↓                             │
│  FFN 升维               (2, 3, 2048)   │
│          ↓                             │
│  ReLU                   (2, 3, 2048)   │
│          ↓                             │
│  FFN 降维               (2, 3, 512)    │
│          ↓                             │
│  残差连接 + LayerNorm   (2, 3, 512)    │
│                                        │
└────────────────────────────────────────┘
    ↓
上述 EncoderLayer 依次执行 6 层
    ↓
最终输出 enc_out               (2, 3, 512)
    ↓
交给 Decoder 的 Cross-Attention
```

这一小节我建议你重点掌握以下四个知识点。

1. **EncoderLayer 是单个编码器层，Encoder 负责管理和串联多个 EncoderLayer。**
2. **每个 EncoderLayer 包含一次多头自注意力、一次 FFN、两次残差连接和两次 LayerNorm。**
3. **位置编码只添加一次，注意力掩码则需要在每一层使用。**
4. **`nn.ModuleList` 负责注册和管理多个独立模块，`for` 循环负责依次执行这些模块。**

另外，我检查了你当前磁盘上保存的 `transformer.py`，目前代码还停留在 `MultiHeadAttention` 类的末尾。如果你已经在 VS Code 中敲完了 9.3 和 9.4，记得按一下 `Ctrl + S` 保存，再继续手写这两个类。我没有修改你的源代码。

<a id="sec-10"></a>

## 10. 偏置向量的广播与参数量计算

<a id="sec-10-1"></a>

### 10.1 一个偏置向量如何加到两个 token 上？

假设输入 `X.shape = (2, 3)`，每行代表一个 token。用 `W_Q = nn.Linear(3, 3)` 做投影时，公式里的 `W_Q` 对应形状为 `(3, 3)` 的 `W_Q.weight`，`b_Q` 对应形状为 `(3,)` 的 `W_Q.bias`。

$$
Q = XW_Q^T + b_Q
$$

假设矩阵乘法得到下面左侧的结果，偏置向量为 `[1, 2, 3]`。相加时，PyTorch 将同一个偏置向量广播到两行。

$$
\begin{bmatrix}
10 & 20 & 30 \\
40 & 50 & 60
\end{bmatrix}
+
\begin{bmatrix}
1 & 2 & 3 \\
1 & 2 & 3
\end{bmatrix}
=
\begin{bmatrix}
11 & 22 & 33 \\
41 & 52 & 63
\end{bmatrix}
$$

**每个输出特征对应一个偏置，所有 token 共享这组偏置。** 上面两行偏置完全相同，实际只存储 3 个可学习参数。广播无需额外复制一行。

<a id="sec-10-2"></a>

### 10.2 `nn.Linear` 的参数量怎么算？

`nn.Linear(in_features, out_features)` 默认启用偏置。设输入维度为 `d_in`，输出维度为 `d_out`。

$$
\text{参数量} =
\underbrace{d_{\mathrm{in}}\times d_{\mathrm{out}}}_{\text{权重}}
+
\underbrace{d_{\mathrm{out}}}_{\text{偏置}}
$$

`nn.Linear(3, 3)` 有 9 个权重和 3 个偏置，共 12 个参数。设置 `bias=False` 时只计算权重，这个例子就有 9 个参数。增加 batch 大小或序列长度不会增加这个线性层的参数量。

<a id="sec-10-3"></a>

### 10.3 多头注意力和 FFN 中的偏置

沿用前面 EncoderLayer 的配置，`d_model = 512`，`d_ff = 2048`，四个注意力投影的输出维度都是 512。

| 模块 | 权重数 | 偏置数 | 参数总数 |
| --- | ---: | ---: | ---: |
| 多头注意力的 Q、K、V 和输出投影 | 4 × 512 × 512 | 4 × 512 | 1,050,624 |
| FFN 升维层 `fc1` | 512 × 2048 | 2048 | 1,050,624 |
| FFN 降维层 `fc2` | 2048 × 512 | 512 | 1,049,088 |
| **FFN 合计** | **2 × 512 × 2048** | **2048 + 512** | **2,099,712** |

注意力中的 4 代表四个线性投影。Q、K、V 各自的 512 维会拆成 8 个 64 维的头，计算参数量时无需再乘一次头数。FFN 的 `ReLU` 和 `Dropout` 都没有可学习参数。

<a id="sec-11"></a>

## 11. DecoderLayer 和 Decoder

[教程 9.6 DecoderLayer 与 Decoder](https://caomaolufei.github.io/AIInfraGuide/guides/模块一-前置知识/transformer/32-transformer全貌及代码实现/#96-decoderlayer-与-decoder) 和上一小节 9.5 的代码结构非常相似，重点理解**交叉注意力 Cross-Attention 和两种 Mask**。

<a id="sec-11-1"></a>

### 11.1 复习 DecoderLayer 和 Decoder

先对比一下 EncoderLayer 和 DecoderLayer。

```text
     EncoderLayer                  DecoderLayer
          │                             │
          ↓                             ↓
    Self-Attention            Masked Self-Attention
          ↓                             ↓
    Add & LayerNorm              Add & LayerNorm
          │                             ↓
          │                       Cross-Attention ← Encoder 输出
          │                             ↓
          │                      Add & LayerNorm
          ↓                             ↓
         FFN                           FFN
          ↓                             ↓
    Add & LayerNorm              Add & LayerNorm
          ↓                             ↓
        输出                           输出
```

DecoderLayer 比 EncoderLayer 多了一个交叉注意力模块和一组残差连接、LayerNorm。

| 模块            | EncoderLayer | DecoderLayer |
| --------------- | ------------ | ------------ |
| Self-Attention  | 双向         | 因果掩码     |
| Cross-Attention | 无           | 有           |
| FFN             | 1 个         | 1 个         |
| LayerNorm       | 2 个         | 3 个         |
| 残差连接        | 2 次         | 3 次         |

而完整的 Decoder 负责词嵌入、位置编码和多个 DecoderLayer 的串联。

<a id="sec-11-2"></a>

### 11.2 用翻译实例理解 Decoder

假设我们要完成下面的翻译任务。

```text
中文输入    猫 追 狗
英文输出    cat chases dog
```

在训练阶段，我们可以这样准备数据。

```text
Encoder 输入     猫      追       狗

Decoder 输入    <BOS>   cat     chases    dog
预测目标         cat    chases   dog      <EOS>
```

`<BOS>` 表示序列开始，`<EOS>` 表示序列结束。

假设：

```python
batch_size = 1
enc_len = 3
dec_len = 4
d_model = 4
num_heads = 2
```

#### 11.2.1 掩码自注意力（Masked Self-Attention）

Decoder 首先在英文序列内部执行自注意力。

```text
             BOS    cat   chases   dog
BOS           ✓      ×      ×       ×
cat           ✓      ✓      ×       ×
chases        ✓      ✓      ✓       ×
dog           ✓      ✓      ✓       ✓
```

例如在 `cat` 这个位置预测 `chases` 时，只能看到 `<BOS>` 和 `cat`，防止提前看到正确答案。

对应的因果掩码形状为：

```text
dec_mask.shape = (1, 4, 4)
```

#### 11.2.2 交叉注意力（Cross-Attention）

接下来，Decoder 需要获取中文原文的信息。

```text
              猫     追     狗
BOS           ✓      ✓      ✓
cat           ✓      ✓      ✓
chases        ✓      ✓      ✓
dog           ✓      ✓      ✓
```

这里所有英文位置都可以关注完整的中文输入。

例如，在 `cat` 这个位置，模型可以通过交叉注意力关注中文中的「追」，帮助预测下一个英文 token。

此时：

```text
Q 来自 Decoder      (1, 4, 4)
K 来自 Encoder      (1, 3, 4)
V 来自 Encoder      (1, 3, 4)
```

拆分多头之后：

```text
Q                   (1, 2, 4, 2)
K                   (1, 2, 3, 2)

Q @ K.transpose     (1, 2, 4, 3)
```

所以交叉注意力掩码的形状为：

```text
dec_enc_mask.shape = (1, 4, 3)
```

这个掩码只需要屏蔽 Encoder 输入中的 PAD，当前例子没有 PAD，因此全部为 False。

#### 11.2.3 前馈神经网络（FFN）

对融合了英文历史信息和中文原文信息的每个 token 进行独立的非线性加工。

最终输出形状：

```text
dec_out.shape = (1, 4, 4)
```

注意，此时输出仍然是隐藏向量。下一小节 9.7 才会通过 LM Head 映射到词表大小，得到 logits。

------

<a id="sec-11-3"></a>

### 11.3 逐行讲解 DecoderLayer 的代码

#### 11.3.1 初始化函数

```python
class DecoderLayer(nn.Module):

    def __init__(self, dim, n, dff, dropout_posffn, dropout_attn):

        assert dim % n == 0
        super(DecoderLayer, self).__init__()
        hdim = dim // n
```

这几行和 EncoderLayer 完全一样。

- `dim` 表示隐藏维度。
- `n` 表示注意力头数。
- `dff` 表示 FFN 中间维度。
- `hdim` 表示每个头的特征维度。

```python
self.norm1 = nn.LayerNorm(dim)
self.norm2 = nn.LayerNorm(dim)
self.norm3 = nn.LayerNorm(dim)
```

创建三个独立的 LayerNorm，分别用于三个子层之后。

```python
self.poswise_ffn = PoswiseFFN(dim, dff, p=dropout_posffn)
```

创建之前手写的 FFN 模块。

```python
self.dec_attn = MultiHeadAttention(
    hdim, hdim, dim, n, dropout_attn
)

self.enc_dec_attn = MultiHeadAttention(
    hdim, hdim, dim, n, dropout_attn
)
```

这里创建了两个多头注意力对象。

| 对象                | 用途                                |
| ------------------- | ----------------------------------- |
| `self.dec_attn`     | Decoder 内部的因果自注意力          |
| `self.enc_dec_attn` | Encoder 与 Decoder 之间的交叉注意力 |

**两个对象使用同一个类创建，但拥有各自独立的权重矩阵。**

这里也体现了我们之前手写 MultiHeadAttention 时，将 Q、K、V 分别作为输入参数的好处。一个类就可以实现多种注意力机制。

#### 11.3.2 前向传播函数

```python
def forward(self, dec_in, enc_out, dec_mask, dec_enc_mask):
```

接收四个参数。

| 参数         | 含义                   | 本例形状    |
| ------------ | ---------------------- | ----------- |
| dec_in       | 当前 DecoderLayer 输入 | `(1, 4, 4)` |
| enc_out      | Encoder 最终输出       | `(1, 3, 4)` |
| dec_mask     | 因果掩码               | `(1, 4, 4)` |
| dec_enc_mask | 交叉注意力掩码         | `(1, 4, 3)` |

##### 第一步，Masked Self-Attention

```python
residual = dec_in

context = self.dec_attn(
    dec_in, dec_in, dec_in, dec_mask
)

dec_out = self.norm1(residual + context)
```

- 保存原始输入，用于残差连接。
- Q、K、V 的输入全部来自 Decoder。
- 使用因果掩码，防止看到未来 token。
- 残差相加后进行 LayerNorm。

##### 第二步，Cross-Attention

```python
residual = dec_out

context = self.enc_dec_attn(
    dec_out, enc_out, enc_out, dec_enc_mask
)

dec_out = self.norm2(residual + context)
```

这是整节最重要的代码。

回顾你之前写的函数定义。

```python
def forward(self, Q, K, V, attn_mask):
```

因此这里的参数对应关系为：

```python
Q = dec_out
K = enc_out
V = enc_out
attn_mask = dec_enc_mask
```

可以直观理解为，Decoder 带着自己当前的需求（Q），去 Encoder 提供的信息中进行匹配（K），然后提取需要的信息（V）。

```text
Decoder 当前输出              Encoder 最终输出
       │                        │
       ↓                   ┌────┴────┐
      W_Q                 W_K       W_V
       ↓                   ↓         ↓
       Q                   K         V
       └─────────┬─────────┘         │
                 ↓                   │
          Softmax(QKᵀ/√d_k + M)      │
                 └──────── × ────────┘
                           ↓
                      输出投影
```

##### 第三步，FFN

```python
residual = dec_out

out = self.poswise_ffn(dec_out)

dec_out = self.norm3(residual + out)

return dec_out
```

与 EncoderLayer 中的 FFN 处理过程相同。

完成非线性特征变换、残差连接和 LayerNorm，最后返回当前层的输出。

------

<a id="sec-11-4"></a>

### 11.4 逐行讲解完整 Decoder 的代码

#### 11.4.1 创建 Token Embedding

```python
self.tgt_emb = nn.Embedding(tgt_vocab_size, dec_dim)
```

这是与上一小节 Encoder 的一个重要区别。

假设：

```python
tgt_vocab_size = 32000
dec_dim = 512
```

那么这里会创建一个可学习的词嵌入矩阵。

```text
self.tgt_emb.weight.shape = (32000, 512)
```

每个 Token ID 对应一个 512 维的向量。

```python
self.dropout_emb = nn.Dropout(p=dropout_emb)
```

创建输入阶段的 Dropout 模块。

#### 11.4.2 创建位置编码表

```python
self.pos_emb = nn.Embedding.from_pretrained(
    pos_sinusoid_embedding(tgt_len, dec_dim),
    freeze=True
)
```

和 Encoder 中的实现一样，提前计算正弦位置编码。

注意区分两个 Embedding。

| 模块           | 查询依据 | 是否参与训练 |
| -------------- | -------- | ------------ |
| `self.tgt_emb` | Token ID | 是           |
| `self.pos_emb` | 位置编号 | 否           |

#### 11.4.3 创建多个 DecoderLayer

```python
self.layers = nn.ModuleList([
    DecoderLayer(
        dec_dim, num_heads, dff,
        dropout_posffn, dropout_attn
    )
    for _ in range(num_layers)
])
```

假设 `num_layers=6`，就创建六个独立的 DecoderLayer。

和上一小节的 Encoder 逻辑一致。

#### 11.4.4 Decoder 的前向传播

```python
def forward(self, labels, enc_out, dec_mask, dec_enc_mask):
```

这里的 `labels` 表示传入 Decoder 的 Token ID 序列。实际训练时要注意将目标序列右移，构造前面例子中的 Decoder 输入。

假设：

```python
labels = torch.tensor([[0, 5, 8, 12]])
```

对应：

```text
0     5      8       12
BOS   cat    chases  dog
```

##### 第一步，获取词向量

```python
tgt_emb = self.tgt_emb(labels)
```

形状变化：

```text
(1, 4) → (1, 4, 512)
```

##### 第二步，获取位置编码

```python
pos_emb = self.pos_emb(
    torch.arange(labels.size(1), device=labels.device)
)
```

拆开来看：

```python
labels.size(1)       # 4

positions = torch.arange(4)
# tensor([0, 1, 2, 3])

pos_emb = self.pos_emb(positions)
# shape (4, 512)
```

##### 第三步，相加并执行 Dropout

```python
dec_out = self.dropout_emb(tgt_emb + pos_emb)
```

利用广播机制完成相加。

```text
tgt_emb    (1, 4, 512)
pos_emb       (4, 512)
                ↓
dec_out    (1, 4, 512)
```

##### 第四步，依次执行所有 DecoderLayer

```python
for layer in self.layers:
    dec_out = layer(
        dec_out, enc_out, dec_mask, dec_enc_mask
    )

return dec_out
```

假设有三层，展开之后相当于：

```python
X1 = self.layers[0](X0, enc_out, dec_mask, dec_enc_mask)

X2 = self.layers[1](X1, enc_out, dec_mask, dec_enc_mask)

X3 = self.layers[2](X2, enc_out, dec_mask, dec_enc_mask)
```

这里需要特别注意：

**每一层 DecoderLayer 都会访问同一份 Encoder 最终输出 `enc_out`。**

```text
Encoder 最终输出 ──────┬────────────┬────────────┐
                      ↓            ↓            ↓
输入 ───────────→ Decoder 1 ──→ Decoder 2 ──→ Decoder 3 ──→ 输出
```

虽然 `enc_out` 相同，但每层 Cross-Attention 拥有独立的 K、V 投影矩阵，因此提取信息的方式可以不同。

------

<a id="sec-11-5"></a>

### 11.5 三种注意力机制的对比

你需要记住三种注意力机制的区别。

| 注意力机制             | Q 来源  | K、V 来源 | 掩码                 |
| ---------------------- | ------- | --------- | -------------------- |
| Encoder Self-Attention | Encoder | Encoder   | Padding Mask         |
| Decoder Self-Attention | Decoder | Decoder   | Causal Mask          |
| Cross-Attention        | Decoder | Encoder   | Encoder Padding Mask |

我也使用你之前手写的组件实际验证了因果掩码。修改 Decoder 输入的最后一个 token 后，前面三个位置的输出变化量全部为 0，符合预期。

你现在可以在 `Encoder` 类后面继续手写 `DecoderLayer` 和 `Decoder` 了。下一节 9.7 就可以将整个 Transformer 组装起来。

<a id="sec-12"></a>

## 12. Transformer 的组装与前向验证

今天我们把 [9.7 组装完整 Transformer](https://caomaolufei.github.io/AIInfraGuide/guides/模块一-前置知识/transformer/32-transformer全貌及代码实现/#97-组装完整-transformer) 和 [9.8 前向验证](https://caomaolufei.github.io/AIInfraGuide/guides/模块一-前置知识/transformer/32-transformer全貌及代码实现/#98-前向验证) 放在一起学习。

前面 9.1～9.6 已经实现了所有核心组件，现在只剩下两件事。

- **9.7** 将各个组件连接起来，构建完整模型。
- **9.8** 构造输入数据，实际运行模型，验证计算过程。

<a id="sec-12-1"></a>

![image-20261221214547355](./assets/image-20261221214547355.png)



### 12.1 组装完整的 Transformer

#### 12.1.1 理解整体结构

网站这里使用的是一个类似语音识别的例子，输入是语音特征，输出是目标 token 的预测分数。

假设使用网站 9.8 中的参数，整个数据流如下。

![image-20261221214741913](./assets/image-20261221214741913.png)

这里比之前的 Encoder 和 Decoder 多了两个组件。

| 组件     | 作用                                                       |
| -------- | ---------------------------------------------------------- |
| Frontend | 将原始输入特征转换成模型需要的隐藏维度                     |
| LM Head  | 将 Decoder 输出的隐藏向量转换成词表中每个 token 的预测分数 |

#### 12.1.2 初始化 Transformer

```python
class Transformer(nn.Module):

    def __init__(self, frontend: nn.Module, encoder: Encoder,
                 decoder: Decoder, dec_out_dim: int, vocab: int):

        super().__init__()

        self.frontend = frontend
        self.encoder = encoder
        self.decoder = decoder

        self.linear = nn.Linear(dec_out_dim, vocab)
```

这里有一个和之前不同的写法。

```python
self.encoder = encoder
self.decoder = decoder
```

之前我们都是在初始化函数内部创建对象，例如：

```python
self.fc1 = nn.Linear(512, 2048)
```

这里则是提前在外部创建好 Encoder 和 Decoder 对象，然后通过参数传进来。

```python
encoder = Encoder(...)
decoder = Decoder(...)

model = Transformer(
    feature_extractor,
    encoder,
    decoder,
    512,
    26
)
```

最后这一行：

```python
self.linear = nn.Linear(dec_out_dim, vocab)
```

就是创建我们之前多次提到的 **LM Head**。

假设隐藏维度为 512，词表大小为 26。

```python
self.linear = nn.Linear(512, 26)
```

每个 token 的 512 维隐藏向量最终会被转换成 26 个 logits。

------

<a id="sec-12-2"></a>

### 12.2 Transformer 的前向传播

#### 12.2.1 接收输入数据

```python
def forward(self, X, X_lens, labels):
```

一共有三个输入。

| 参数   | 含义                    | shape           |
| ------ | ----------------------- | --------------- |
| X      | Encoder 输入特征        | `(16, 100, 80)` |
| X_lens | 每条输入序列的真实长度  | `(16,)`         |
| labels | Decoder 输入的 Token ID | `(16, 50)`      |

```python
X_lens, labels = X_lens.long(), labels.long()
```

`.long()` 将张量转换为 `torch.int64` 类型，因为序列长度和 Token ID 都使用整数表示。

```python
b, device = X.size(0), X.device
```

获取 batch 大小和输入所在设备。

```python
b = 16
device = X.device
```

#### 12.2.2 执行 Frontend

```python
out = self.frontend(X)
```

假设外部传入的是：

```python
feature_extractor = nn.Linear(80, 512)
```

那么形状变化为：

```text
(16, 100, 80)
       ↓
Linear(80, 512)
       ↓
(16, 100, 512)
```

这里的 80 表示每一个语音帧使用 80 个特征值表示。Frontend 负责将这 80 个特征映射到 512 维。

如果我们做的是文本翻译，这里的 Frontend 也可以换成 Token Embedding。

#### 12.2.3 生成 Encoder Mask 并执行 Encoder

```python
max_feat_len = out.size(1)
```

得到当前输入的序列长度 100。

```python
enc_mask = get_len_mask(
    b, max_feat_len, X_lens, device
)
```

调用我们 9.1 手写的第一个掩码函数，屏蔽输入中的 PAD。

```text
enc_mask.shape = (16, 100, 100)
```

这也解释了之前 9.5 中为什么 Encoder 内部没有使用 `X_lens` 生成掩码，网站将这一步放到了 Transformer 中统一处理。

```python
enc_out = self.encoder(out, X_lens, enc_mask)
```

执行添加位置编码和六层 EncoderLayer。

```text
enc_out.shape = (16, 100, 512)
```

#### 12.2.4 生成 Decoder 的两种 Mask

```python
max_label_len = labels.size(1)
```

得到 Decoder 输入序列长度 50。

##### ① 因果掩码

```python
dec_mask = get_subsequent_mask(
    b, max_label_len, device
)
```

屏蔽 Decoder 中未来的 token。

```text
dec_mask.shape = (16, 50, 50)
```

##### ② 交叉注意力掩码

```python
dec_enc_mask = get_enc_dec_mask(
    b, max_feat_len, X_lens, max_label_len, device
)
```

屏蔽 Encoder 中无效的输入位置。

```text
dec_enc_mask.shape = (16, 50, 100)
```

到这里，9.1 手写的三个 Mask 函数就全部用上了。

| Mask         | Query 长度 | Key 长度 | shape          |
| ------------ | ---------- | -------- | -------------- |
| enc_mask     | 100        | 100      | `(16,100,100)` |
| dec_mask     | 50         | 50       | `(16,50,50)`   |
| dec_enc_mask | 50         | 100      | `(16,50,100)`  |

记住 Mask 的通用形状规律。

`(batch_size, Q 长度, K 长度)`

#### 12.2.5 执行 Decoder

```python
dec_out = self.decoder(
    labels, enc_out, dec_mask, dec_enc_mask
)
```

调用 9.6 实现的 Decoder。

内部完成：

```text
Token Embedding
      ↓
添加位置编码
      ↓
Masked Self-Attention
      ↓
Cross-Attention ← enc_out
      ↓
FFN
      ↓
重复执行六层 DecoderLayer
```

最终得到：

```text
dec_out.shape = (16, 50, 512)
```

#### 12.2.6 执行 LM Head

```python
return self.linear(dec_out)
```

执行最后一次线性投影。

```text
(16, 50, 512)
       ↓
Linear(512, 26)
       ↓
(16, 50, 26)
```

至此，整个 Transformer 前向传播完成。

------

<a id="sec-12-3"></a>

### 12.3 前向验证

这一小节的代码可以直接写在 `transformer.py` 文件的最下面，与各个类同级。

#### 12.3.1 定义程序入口和模型参数

```python
if __name__ == "__main__":

    batch_size = 16
    max_feat_len = 100
    max_label_len = 50
    fbank_dim = 80
    hidden_dim = 512
    vocab_size = 26
```

`if __name__ == "__main__":` 表示直接运行当前 Python 文件时，才执行下面的测试代码。其他文件通过 `import` 导入这个模块时，会跳过这部分。

| 参数          | 含义                          |
| ------------- | ----------------------------- |
| batch_size    | 一次处理 16 个样本            |
| max_feat_len  | 每个输入样本最多 100 个语音帧 |
| max_label_len | Decoder 输入长度为 50         |
| fbank_dim     | 每个语音帧有 80 个特征        |
| hidden_dim    | Transformer 隐藏维度为 512    |
| vocab_size    | 目标词表有 26 个 token        |

Fbank 是 Filter Bank（滤波器组）特征，是一种常用的语音特征表示方式。

#### 12.3.2 随机生成测试数据

```python
fbank_feature = torch.randn(
    batch_size, max_feat_len, fbank_dim
)
```

`torch.randn()` 从标准正态分布中生成随机浮点数，模拟输入特征。

```text
fbank_feature.shape = (16, 100, 80)
```

------

```python
feat_lens = torch.randint(
    1, max_feat_len, (batch_size,)
)
```

`torch.randint()` 用来生成随机整数，取值范围左闭右开。

这里随机生成 16 个范围在 `[1, 100)` 内的整数。

例如：

```text
tensor([80, 65, 32, 78, 91, 45, ...])
```

表示第一个样本有 80 个有效帧，剩余 20 个位置需要被掩码屏蔽。

------

```python
labels = torch.randint(
    0, vocab_size, (batch_size, max_label_len)
)
```

随机生成取值范围为 `[0, 26)` 的 Token ID。

```text
labels.shape = (16, 50)
```

例如：

```text
tensor([
    [3, 12, 5, 8, 21, ...],
    [7,  4, 9, 2, 15, ...],
    ...
])
```

这些都是随机测试数据，没有实际语义。

#### 12.3.3 创建 Frontend

```python
feature_extractor = nn.Linear(
    fbank_dim, hidden_dim
)
```

创建一个从 80 维映射到 512 维的线性层。

#### 12.3.4 创建 Encoder 和 Decoder

这里我将网站的参数整理了一下，方便对比。

```python
encoder = Encoder(
    dropout_emb=0.1,
    dropout_posffn=0.1,
    dropout_attn=0.,
    num_layers=6,
    enc_dim=512,
    num_heads=8,
    dff=2048,
    tgt_len=2048
)
decoder = Decoder(
    dropout_emb=0.1,
    dropout_posffn=0.1,
    dropout_attn=0.,
    num_layers=6,
    dec_dim=512,
    num_heads=8,
    dff=2048,
    tgt_len=2048,
    tgt_vocab_size=26
)
```

这里需要区分几个容易混淆的数字。

- `100` 是本次 Encoder 输入的序列长度。
- `50` 是本次 Decoder 输入的序列长度。
- `tgt_len=2048` 是提前生成的位置编码表容量。
- `dff=2048` 是 FFN 中间层的特征维度。

后面两个 2048 数值相同，含义完全独立。

#### 12.3.5 组装完整模型

```python
model = Transformer(
    feature_extractor,
    encoder,
    decoder,
    hidden_dim,
    vocab_size
)
```

调用刚才 9.7 中定义的初始化函数。

此时 `model` 就是一个完整的 Transformer 模型对象，内部包含六层 EncoderLayer 和六层 DecoderLayer。

#### 12.3.6 执行前向传播

```python
logits = model(fbank_feature, feat_lens, labels)

print(f"logits shape: {logits.shape}")
```

执行 `model(...)` 时，就会自动调用刚刚实现的 `Transformer.forward()`。

预期输出：

```text
logits shape: torch.Size([16, 50, 26])
```

<a id="sec-12-4"></a>

### 12.4 如何理解最终输出的 `(16, 50, 26)`？

这是整个实践中非常重要的一点。

```python
logits[0, 0, :]
```

表示第一个样本、第一个预测位置，对词表中全部 26 个候选 token 的打分。

假设得到：

```text
[1.2, 0.5, 3.8, 2.1, ..., 0.7]
```

如果需要转换成概率，可以执行：

```python
probs = torch.softmax(logits, dim=-1)
```

如果需要直接选出每个位置得分最高的 Token ID，可以执行：

```python
predictions = logits.argmax(dim=-1)
```

得到：

```text
predictions.shape = (16, 50)
```

这里也要注意，网站最后一行返回的是 **logits（原始分数）**，尚未经过 Softmax。

<a id="sec-12-5"></a>

### 12.5 实际运行验证结果

我已经在你的 WSL PyTorch 虚拟环境中，使用你保存的 Encoder 等组件和网站的完整参数配置进行了测试。由于磁盘中的代码目前还没有保存 Decoder，我在内存中临时实现了后续部分，没有修改你的源文件。

| 验证项目                        | 实际结果         |
| ------------------------------- | ---------------- |
| Frontend 输出                   | `(16, 100, 512)` |
| Encoder 输出                    | `(16, 100, 512)` |
| Decoder 输出                    | `(16, 50, 512)`  |
| LM Head 输出                    | `(16, 50, 26)`   |
| 输出是否存在 NaN 或 Inf         | 无               |
| 修改 PAD 数据对输出的影响       | 0                |
| 修改未来 token 对历史输出的影响 | 0                |

全部通过。

你自己敲完代码之后，可以在 VS Code 的 WSL 终端中，从仓库根目录运行：

```bash
python code/transformer/transformer.py
```

最后记住，**9.8 验证的是模型结构和前向计算能否正常运行。**

目前模型使用随机初始化的权重和随机输入数据，还没有计算损失、反向传播和更新参数，因此暂时不具备实际的翻译或语音识别能力。
