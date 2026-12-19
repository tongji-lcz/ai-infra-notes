# 1.为什么 `attention()` 可以自动调用 forward()？

这个问题特别好，我们先暂时抛开 PyTorch，复习一下 Python 面向对象编程。

## ① 类和对象的区别

假设我们定义一个类。

```
class Student:

    def __init__(self, name):
        self.name = name

    def study(self):
        print(self.name, "正在学习")
```

然后创建一个对象：

```
student = Student("小明")
```

此时：

- `Student` 是类。
- `student` 是这个类创建出来的实例对象。

我们可以调用它的方法：

```
student.study()
```

输出：

```
小明 正在学习
```

但是如果我们直接写：

```
student()
```

就会报错。

```
TypeError: 'Student' object is not callable
```

因为目前这个对象没有定义被直接调用时应该执行什么操作。

## ② Python 中有一个特殊方法 `__call__()`

我们给刚才的类增加一个方法。

```
class Student:

    def __init__(self, name):
        self.name = name

    def study(self):
        print(self.name, "正在学习")

    def __call__(self):
        self.study()
```

现在再执行：

```
student = Student("小明")

student()
```

就会输出：

```
小明 正在学习
```

这是因为 Python 在执行：

```
student()
```

时，会通过 `__call__()` 方法执行对应的逻辑。

定义了这种调用行为的对象叫作**可调用对象（Callable Object）**。

## ③ PyTorch 的 nn.Module 已经实现了 `__call__()`

还记得我们的类定义吗？

```
class MultiHeadAttention(nn.Module):
```

我们的类继承了 `nn.Module`。

而 PyTorch 在 `nn.Module` 内部已经实现了调用机制。

为了方便理解，可以将它的核心逻辑简化成：

```
class Module:

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
```

这里是简化后的原理演示，实际源码还会处理 Hook、编译等逻辑。

现在我们创建对象：

```
attention = MultiHeadAttention(
    d_k=2,
    d_v=2,
    d_model=4,
    num_heads=2
)
```

然后调用：

```
output = attention(Q, K, V, attn_mask)
```

整个流程就是：

```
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

```
output = attention(Q, K, V, attn_mask)
```

直接调用 `attention.forward(...)` 虽然也可以执行前向计算，但会绕过模块调用机制中的部分功能，例如注册的 Hook。





# 2. `self.W_Q(Q)` 为什么可以这样写？W_Q 到底是什么类型？

这个问题和第二个问题实际上是同一个原理。

我们回顾一下初始化代码。

```
self.W_Q = nn.Linear(4, 4)
```

这一行实际上创建了一个 `nn.Linear` 类的实例对象，然后将它保存在当前 `MultiHeadAttention` 对象的属性 `W_Q` 中。

## ① 类的属性可以存放另一个类的对象

我们用一个简单的 Python 例子理解。

```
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

```
car = Car()

car.run()
```

输出：

```
发动机启动
```

这里的：

```
self.engine = Engine()
```

表示对象的属性 `engine` 保存了一个 `Engine` 实例。

同理：

```
self.W_Q = nn.Linear(4, 4)
```

表示 `self.W_Q` 保存了一个线性层对象。

## ② nn.Linear 本身也继承了 nn.Module

简化后的原理如下。

```
class Linear(nn.Module):

    def __init__(self, in_features, out_features):
        super().__init__()

        # 创建权重和偏置
        ...

    def forward(self, x):
        return x @ self.weight.T + self.bias
```

因此 `nn.Linear` 同样继承了 `__call__()`，也可以像函数一样直接调用。

```
self.W_Q(Q)
```

整个执行过程为：

```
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

## ③ W_Q 和 W_Q.weight 有什么区别？

这是你这里最需要区分的地方。

假设：

```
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

```
layer = nn.Linear(4, 4)

print(type(layer))
print(type(layer.weight))
print(type(layer.bias))

print(layer.weight.shape)
print(layer.bias.shape)
```

输出类似：

```
<class 'torch.nn.modules.linear.Linear'>
<class 'torch.nn.parameter.Parameter'>
<class 'torch.nn.parameter.Parameter'>

torch.Size([4, 4])
torch.Size([4])
```

所以，我们之前为了方便理解，经常把 `self.W_Q` 直接称为权重矩阵，更严谨地说，**代码中的 `self.W_Q` 是线性层对象，真正的权重矩阵是 `self.W_Q.weight`。**

## ④ 整个 MultiHeadAttention 对象的内部结构

```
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





# 3.计算流程示意图

```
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





# 4.理解一下masked_fill_，这是张量对象自带的方法

`masked_fill_()` 是 **`torch.Tensor` 张量对象自带的方法**。

我们看这行代码：

```
scores.masked_fill_(attn_mask, -1e4)
```

谁在调用这个方法？

```
scores
```

而 `scores` 是前面矩阵乘法产生的张量。

```
scores = torch.matmul(Q, K_T)
```

因此：

```
type(scores)

# torch.Tensor
```

## ① 举个简单的例子

```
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

```
scores.masked_fill_(mask, -10000)
```

结果：

```
tensor([
    [1., 2., -10000.],
    [4., -10000., -10000.]
])
```

## ② 为什么有一个下划线？

PyTorch 中很多带有末尾下划线的方法表示原地操作（In-place Operation）。

```
scores.masked_fill_(mask, -10000)
```

直接修改 scores 中的数据。

而：

```
new_scores = scores.masked_fill(mask, -10000)
```

返回一个新的张量，原来的 scores 保持不变。

## ③ 回顾一下这一节不同函数的归属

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



# 5.stride，内存连续性和contiguous()函数

这个问题我们从最基础的 stride 开始重新讲一遍。

## 5.1 回顾什么是 stride

假设我们创建一个张量：

```
A = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
```

它的形状是：

```
A.shape

# (2, 3)
```

虽然我们在数学上认为它是一个二维矩阵，但是它的元素在底层内存中是线性排列的。

```
内存偏移量    0    1    2    3    4    5
             ↓    ↓    ↓    ↓    ↓    ↓
内存数据     [1]  [2]  [3]  [4]  [5]  [6]
```

现在查询：

```
A.stride()

# (3, 1)
```

这两个数字是什么意思？

- `3` 表示第一个维度的下标增加 1，需要在内存中移动 3 个元素。
- `1` 表示第二个维度的下标增加 1，需要在内存中移动 1 个元素。

例如：

```
A[0, 0]  # 1
A[1, 0]  # 4
```

从 1 到 4，在内存中移动了 3 个元素。

```
A[0, 0]  # 1
A[0, 1]  # 2
```

从 1 到 2，在内存中移动了 1 个元素。

因此，忽略存储起始偏移时，访问 `A[i,j]` 所对应的内存偏移量为：

\[ offset=i\times3+j\times1 \]

例如：

\[ A[1,2]\Rightarrow1\times3+2\times1=5 \]

偏移量 5 对应的元素就是 6。

**stride 描述的是如何根据张量下标找到底层存储中的元素。它的单位是元素个数。**

------

## 5.2 为什么转置之后内存就不连续了？

执行：

```
B = A.transpose(0, 1)
```

得到：

```
tensor([
    [1, 4],
    [2, 5],
    [3, 6]
])
```

此时：

```
B.shape     # (3, 2)
B.stride()  # (1, 3)
```

请注意，底层内存中的数据排列并没有改变。

```
内存偏移量    0    1    2    3    4    5
             ↓    ↓    ↓    ↓    ↓    ↓
内存数据     [1]  [2]  [3]  [4]  [5]  [6]
```

但是现在我们按 B 的逻辑顺序逐行读取。

```
第一行：1 → 4
第二行：2 → 5
第三行：3 → 6
```

对应的内存访问顺序为：

```
0 → 3 → 1 → 4 → 2 → 5
```

以前逐行读取 A 时，偏移量是：

```
0 → 1 → 2 → 3 → 4 → 5
```

这就是之前我们说的，转置之后沿着一行读取元素，可能需要在内存中跳着读。

```
A.is_contiguous()  # True
B.is_contiguous()  # False
```

这里的连续性指的是 PyTorch 默认内存格式下，按照张量的逻辑顺序读取时，元素是否连续排列。

------

## 5.3 contiguous() 做了什么？

现在执行：

```
C = B.contiguous()
```

PyTorch 发现 B 的内存布局不连续，就会创建一份新的连续数据。

原来的底层存储：

```
[1, 2, 3, 4, 5, 6]
```

新的底层存储：

```
[1, 4, 2, 5, 3, 6]
```

此时再看 C：

```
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

## 5.4 回到多头注意力，为什么这里需要 contiguous()？

我们现在终于可以解释网站中的这三步了。

```
output = output.transpose(1, 2)

output = output.contiguous()

output = output.reshape(N, -1, d_v * num_heads)
```

假设刚刚完成：

```
output = torch.matmul(attns, V)
```

此时：

```
output.shape = (2, 2, 4, 2)
```

我们暂时只观察第一个样本，并且用连续的数字模拟每一个特征值。

### 第一步，观察原始数据

```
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

```
头0的所有token                   头1的所有token
┌───────────────────┐           ┌───────────────────────┐
[0,1,2,3,4,5,6,7,                8,9,10,11,12,13,14,15]
```

当前：

```
shape  = (2, 2, 4, 2)
stride = (16, 8, 2, 1)
```

### 第二步，执行 transpose(1, 2)

我们希望将同一个 token 的两个头合并。

交换维度之后，逻辑上变成：

```
             头0        头1

BOS         [0,1]      [8,9]
cat         [2,3]      [10,11]
chases      [4,5]      [12,13]
dog         [6,7]      [14,15]
```

此时：

```
shape  = (2, 4, 2, 2)
stride = (16, 2, 8, 1)
```

虽然逻辑上同一个 token 的两个头已经放在一起了，但是物理内存仍然是：

```
[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]
```

假设现在要合并 BOS 的两个头，需要访问：

```
头0：[0, 1]  → 内存偏移量 0、1
头1：[8, 9]  → 内存偏移量 8、9
```

它们在内存中相隔了一段距离。

### 第三步，执行 contiguous()

```
output = output.contiguous()
```

这一步会重新排列数据。

```
原始内存：

[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]

重新排列后：

[0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15]
 └─────┘  └───────┘  └────────┘  └────────┘
   BOS       cat        chases       dog
```

现在同一个 token 对应的两个头，在物理内存中也连续了。

```
shape  = (2, 4, 2, 2)
stride = (16, 4, 2, 1)
```

### 第四步，执行 reshape()

```
output = output.reshape(2, 4, 4)
```

将最后两个维度合并。

得到：

```
[
    [0, 1, 8, 9],
    [2, 3, 10, 11],
    [4, 5, 12, 13],
    [6, 7, 14, 15]
]
```

至此，成功完成多头拼接。

## 5.5 如果不执行 contiguous() 会怎样？

这里还有一个很重要的知识点，`view()` 和 `reshape()` 的区别。

假设：

```
output = output.transpose(1, 2)
```

此时张量处于非连续状态。

如果直接执行：

```
output = output.view(2, 4, 4)
```

在我们这个例子中会报错。

```
RuntimeError: view size is not compatible
with input tensor's size and stride
```

因为当前的内存布局无法在保持数据逻辑顺序的前提下，直接合并最后两个维度。

但是执行：

```
output = output.reshape(2, 4, 4)
```

却可以正常运行。

这是因为 `reshape()` 在无法直接创建视图时，可以自动复制数据。

因此对于网站中的这段代码，下面三种写法都能得到正确结果。

```
# 写法一
output = output.transpose(1, 2).contiguous().view(2, 4, 4)

# 写法二
output = output.transpose(1, 2).contiguous().reshape(2, 4, 4)

# 写法三
output = output.transpose(1, 2).reshape(2, 4, 4)
```

我在你的环境中实际验证过这三种写法。

对于这个例子，第三种写法虽然省略了显式的 `contiguous()`，但仍然需要在底层进行数据复制。



# 6.理解一下view，reshape和contiguous



你对 `Q` 拆分多头的整个过程理解得完全正确。不过这里有两个容易混淆的概念，我们分别来看。

# 一、为什么 view 和 reshape 都可以拆分和合并多头？

首先，你需要重新认识一下这两个函数。

**`view()` 和 `reshape()` 都是用来改变张量形状的函数，它们都可以拆分多头，也都可以合并多头。**

具体是拆分还是合并，取决于你传入的目标形状。

## 1. 拆分多头

回顾一下我们之前的代码。

```
Q = self.W_Q(Q).view(N, -1, num_heads, d_k).transpose(1, 2)
```

假设线性投影后的形状为 `(2, 4, 4)`。

我们可以把这行代码拆开来写。

```
Q = self.W_Q(Q)          # (2, 4, 4)

Q = Q.view(2, 4, 2, 2)   # (2, 4, 2, 2)

Q = Q.transpose(1, 2)    # (2, 2, 4, 2)
```

其中 `view()` 完成了这样的操作。

假设第一个 token 的向量为：

```
[1, 2, 3, 4]
```

经过 `view()` 后：

```
[
    [1, 2],  # 第一个头
    [3, 4]   # 第二个头
]
```

那么我们能不能用 `reshape()` 完成同样的操作呢？

当然可以。

```
Q = self.W_Q(Q).reshape(N, -1, num_heads, d_k).transpose(1, 2)
```

计算结果完全一样。

## 2. 合并多头

经过 Attention 计算后，我们得到了：

```
output = torch.matmul(attns, V)
```

此时形状为 `(2, 2, 4, 2)`。

接下来需要将两个头的结果拼接起来。

```
output = output.transpose(1, 2)  # (2, 4, 2, 2)

output = output.contiguous()     # (2, 4, 2, 2)

output = output.view(2, 4, 4)    # (2, 4, 4)
```

假设第一个 token 的两个头计算结果分别为：

```
[
    [1, 2],  # 第一个头
    [3, 4]   # 第二个头
]
```

经过 `view()` 后：

```
[1, 2, 3, 4]
```

同样，这里也可以换成：

```
output = output.reshape(2, 4, 4)
```

所以整个过程中，`view()` 和 `reshape()` 都可以完成下面的操作。

```
             (2, 4, 4)
                 ↕
           view / reshape
                 ↕
           (2, 4, 2, 2)
```

往下是拆分，往上是合并。

## 3. 那么 view 和 reshape 到底有什么区别？

区别在于**当现有内存布局无法直接支持目标形状时，是否允许复制数据。**

| 对比项                     | view() | reshape()          |
| -------------------------- | ------ | ------------------ |
| 改变张量形状               | 可以   | 可以               |
| 拆分多头                   | 可以   | 可以               |
| 合并多头                   | 可以   | 可以               |
| 复制底层数据               | 不允许 | 必要时允许         |
| 当前内存布局不支持目标形状 | 报错   | 自动复制并调整布局 |

所以之前提到的三种写法都成立。

```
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

```
output = output.transpose(1, 2).view(2, 4, 4)
```

因为此时转置后的内存布局无法直接完成最后两个维度的合并。

你现阶段可以这样记忆：

- `view()`：我要改变形状，并且必须复用原来的底层数据。
- `reshape()`：我要改变形状，必要时可以复制数据。
- `transpose()`：我要交换两个维度。
- `contiguous()`：我要让数据按照当前维度的逻辑顺序连续存储。

# 二、为什么 contiguous() 会产生 512 MiB 的数据读写量？

这里的关键在于理解，**将不连续的张量变成连续的张量，具体是怎么实现的。**

## 1. 回顾一下转置前的内存布局

假设经过 Attention 计算之后：

```
output.shape = (2, 2, 4, 2)
```

为了方便观察，我们只看第一个样本。

```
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

```
内存位置  0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15
存储数据  0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15
          └───── 第一个头 ─────┘  └────── 第二个头 ──────┘
```

## 2. 执行 transpose()

```
output = output.transpose(1, 2)
```

形状变成 `(2, 4, 2, 2)`。

逻辑上，第一个样本现在长这样：

```
[
    [[0, 1], [8, 9]],      # token 0
    [[2, 3], [10, 11]],    # token 1
    [[4, 5], [12, 13]],    # token 2
    [[6, 7], [14, 15]]     # token 3
]
```

但是，**此时底层内存中的数据一个都没有移动。**

```
实际存储顺序
0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15
```

假如现在要读取 token 0 的全部特征，就需要依次访问：

```
内存位置 0 → 1 → 8 → 9
```

这就是之前我们讲过的跳跃式读取。

## 3. 执行 contiguous()

```
output = output.contiguous()
```

为了让同一个 token 的所有特征在内存中连续存储，PyTorch 需要分配一块新的内存，并按照当前逻辑顺序复制数据。

```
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

```
output = output.view(2, 4, 4)
```

就可以直接完成多头合并，无需再次复制数据。

## 4. 512 MiB 是怎么算出来的？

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

```
(16, 32, 2048, 128)
```

总元素数量为：

\[ 16\times32\times2048\times128 =134217728 \]

FP16 每个元素占用 2 字节，因此整个张量占用：

\[ 134217728\times2 =268435456\text{ Bytes} =256\text{ MiB} \]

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

## 5. 这和 AI Infra 有什么关系？

你会发现，执行 `contiguous()` 的过程中，我们没有做矩阵乘法，没有做 Softmax，甚至没有改变任何元素的数值，却产生了 512 MiB 的数据读写量。

这也是为什么 AI Infra 中非常重视内存布局。

假如我们能够让 Attention 算子在计算完成时，直接按照下面的布局写入显存：

```
(batch_size, seq_len, num_heads, d_v)
```

那么后续就可以直接执行：

```
output = output.view(batch_size, seq_len, d_model)
```

从而省去一次额外的数据搬运。

**这就是 AI Infra 中常见的一类优化思路，通过设计合适的内存布局，减少不必要的数据搬运，即使数学计算量完全没有减少，也有可能提高模型运行速度。**