# 一、前置基础

## 目录

- **[1. 核心理念](#sec-1)**
- **[2. 编程语言基础](#sec-2)**
    - [2.1 三层语言](#sec-2-1)
    - [2.2 常见命令工具箱](#sec-2-2)
    - [2.3 Python 脚本到工程](#sec-2-3)
    - [2.4 Python 并发与性能分析](#sec-2-4)
    - [2.5 C/C++：内存、生命周期与资源管理](#sec-2-5)
    - [2.6 C++ 编译、链接、模板与构建系统](#sec-2-6)
    - [2.7 Python 与 C++ 互操作](#sec-2-7)
    - [2.8 Linux 基础](#sec-2-8)
    - [2.9 环境隔离和 GPU 软件栈](#sec-2-9)
    - [2.10 实战案例：给 Python 添加一个 C++ 算子](#sec-2-10)
- **[3. 数学基础](#sec-3)**
    - [3.1 前置](#sec-3-1)
    - [3.2 线性代数](#sec-3-2)
    - [3.3 分块矩阵与 GEMM](#sec-3-3)
    - [3.4 概率论](#sec-3-4)
    - [3.5 Softmax、交叉熵和 KL 散度](#sec-3-5)
    - [3.6 微积分与反向传播](#sec-3-6)
    - [3.7 优化、梯度稳定性与归一化](#sec-3-7)
    - [3.8 数值计算和混合精度](#sec-3-8)
    - [3.9 从数学公式到 GPU Kernel 的固定检查表](#sec-3-9)
- **[4. Transformer](#sec-4)**
    - [4.1 快速入门](#sec-4-1)
        - [1. 理解一下 Self-Attention](#sec-4-1-1)
        - [2. 从输入到输出的完整流程](#sec-4-1-2)
        - [3. MHA，Multi-Head Attention，多头注意力机制](#sec-4-1-3)
        - [4. 前馈网络 FFN](#sec-4-1-4)
        - [5. 位置编码](#sec-4-1-5)
        - [6. LayerNorm 与残差连接](#sec-4-1-6)
        - [7. 详解 Transformer Decoder Block](#sec-4-1-7)
            - [① 数据流图解](#sec-4-1-7-1)
            - [② 因果掩码 Causal Mask ➡ Masked Self-Attention](#sec-4-1-7-2)
            - [③ Decoder-only Block 的例子](#sec-4-1-7-3)
            - [④ 对于一个 LLaMA-2-7B 而言，模型的参数究竟哪里来呢](#sec-4-1-7-4)
        - [8. 从 Transformer 到 LLM：自回归生成](#sec-4-1-8)
            - [① 自回归生成](#sec-4-1-8-1)
            - [② Decoder Block 的输出是怎么变成文字的](#sec-4-1-8-2)
            - [③ Prefill 和 Decode](#sec-4-1-8-3)
            - [④ KV Cache](#sec-4-1-8-4)
            - [⑤ KV Cache 的显存开销](#sec-4-1-8-5)
        - [9. 总结](#sec-4-1-9)
        - [10. 自我检验清单](#sec-4-1-10)
            - [① 模型结构与注意力](#sec-4-1-10-1)
            - [② 计算量与参数量](#sec-4-1-10-2)
            - [③ 推理与显存](#sec-4-1-10-3)
            - [④ 用三个问题复盘一项优化](#sec-4-1-10-4)
    - [4.2 Transformer 全貌以及代码实现](#sec-4-2)
        - [1. 词表、分词器、Embedding 和 LM Head](#sec-4-2-1)
            - [① 词表](#sec-4-2-1-1)
            - [② 分词器 tokenizer](#sec-4-2-1-2)
            - [③ Embedding 层](#sec-4-2-1-3)
            - [④ LM Head 层](#sec-4-2-1-4)
        - [2. Transformer 总体概述](#sec-4-2-2)
            - [① 传统的 Transformer 之中有三种不同的注意力机制](#sec-4-2-2-1)
            - [② 注意区分 RoPE 和原始 Transformer 的位置编码](#sec-4-2-2-2)
            - [③ Encoder Self-Attention](#sec-4-2-2-3)
            - [④ Decoder Block](#sec-4-2-2-4)
            - [⑤ 主要流程](#sec-4-2-2-5)
            - [⑥ 为什么 Decoder-only 对工程来说最友好呢](#sec-4-2-2-6)
- **[5. PyTorch 框架](#sec-5)**
    - [5.1 Tensor 的形状、设备和数据类型](#sec-5-1)
        - [1. 创建张量和变换形状](#sec-5-1-1)
        - [2. 从 seq_len 理解位置索引和设备](#sec-5-1-2)
        - [3. dtype 和占用空间](#sec-5-1-3)
    - [5.2 自动微分和梯度](#sec-5-2)
        - [1. 有确定数值的 w 为什么还能求导](#sec-5-2-1)
        - [2. 向量和矩阵的梯度是什么形状](#sec-5-2-2)
        - [3. 梯度为什么要清零](#sec-5-2-3)
        - [4. 从四条样本学出一条直线](#sec-5-2-4)
    - [5.3 nn.Module 如何组织模型](#sec-5-3)
        - [1. 用两层 MLP 识别手写数字](#sec-5-3-1)
        - [2. 参数量、常用层和模型状态](#sec-5-3-2)
    - [5.4 完整训练循环](#sec-5-4)
        - [1. Dataset、DataLoader、Batch 和 Epoch](#sec-5-4-1)
        - [2. 从预测分数到参数更新](#sec-5-4-2)
        - [3. 评估、学习率调度和断点恢复](#sec-5-4-3)
    - [5.5 GPU 训练、混合精度和显存](#sec-5-5)
        - [1. 模型和数据放在哪里](#sec-5-5-1)
        - [2. autocast 和 GradScaler](#sec-5-5-2)
        - [3. 如何统计显存](#sec-5-5-3)
    - [5.6 用 Profiler 找训练瓶颈](#sec-5-6)
        - [1. 测量一次训练更新](#sec-5-6-1)
        - [2. 读懂结果并定位瓶颈](#sec-5-6-2)
    - [5.7 把训练循环接到手写 Transformer 上](#sec-5-7)
        - [1. 为什么 Decoder 输入和答案要错开一位](#sec-5-7-1)
        - [2. 三种注意力掩码和损失里的 PAD](#sec-5-7-2)
    - [5.8 总结和自我检验](#sec-5-8)

---

<a id="sec-1"></a>

## 1. 核心理念

明确一个观点，所有的优化都是在计算、通信和显存的不可能三角中做取舍，学习时候始终要记住，这个技术牺牲了什么，换取了什么

<a id="sec-2"></a>

## 2. 编程语言基础

<a id="sec-2-1"></a>

### 2.1 三层语言

编排层Python、Shell，系统层C/C++，设备层CUDA C++，Triton，AI infra工程师最重要的语言能力是沿调用链跨层追踪问题

<a id="sec-2-2"></a>

### 2.2 常见命令工具箱

```bash
python --version       # 正在使用哪个 Python
which python           # 这个可执行文件来自哪里
python -m pip --version

g++ --version          # C++ 编译器版本
cmake --version        # 构建系统版本

uname -a               # 内核与系统信息
ps aux                 # 有哪些进程
free -h                # 主机内存使用
df -h                   # 文件系统容量

nvidia-smi             # 驱动可见的 GPU 与进程
nvcc --version         # CUDA Toolkit 中的编译器版本
```

<a id="sec-2-3"></a>

### 2.3 Python 脚本到工程

#### 1. Python 变量

更准确的说法是“**名字绑定到对象**”，写函数时自问一句：我这个函数是“改造了传进来的东西”，还是“做了个新东西返回出去”？这两者的语义完全不同，接口设计时要想清楚

#### 2. 常见不可变对象

包括 `int`、`float`、`bool`、`str`、`bytes` 和元素均不可变时的 `tuple`；常见可变对象包括 `list`、`dict`、`set` 和大多数自定义实例。

#### 3. `|` 表示联合类型

`int|string`表达的是，int和string类型都可以

#### 4. 可变默认参数与列表复用

```python
# 错误：同一个列表会被多次调用共享
def collect_bad(x: int, result: list[int] = []) -> list[int]:
    result.append(x)
    return result

collect_bad(1) -> [1]        id=1459917953216
collect_bad(2) -> [1, 2]     id=1459917953216
collect_bad(3) -> [1, 2, 3]  id=1459917953216     ← 三次是同一个列表！

#这里的严重问题在于局部变量 result 每次调用都是新创建的，并非同一个变量，但每次它都绑定到同一个列表对象（存在 __defaults__ 里的那个），累加发生在那个对象里，不是发生在变量里

# 正确：用 None 表示“未提供”
def collect(x: int, result: list[int] | None = None) -> list[int]:
    if result is None:
        result = []
    result.append(x)
    return result

```

这部分代码里需要注意的是，if result is None和if not result可完全不是一个东西，后者只是判断了，result为不为真，例如[]是false但是不是None

#### 5. 深拷贝和浅拷贝

```python
import copy

src = [[1], [2]]
shallow = src.copy()           # 只复制最外层列表
deep = copy.deepcopy(src)      # 递归复制内部对象

shallow[0].append(9)
print(src)                     # [[1, 9], [2]]
print(deep)                    # [[1], [2]]

shallow = src.copy()      # 新外层 S，但 S[0] 还是 B，S[1] 还是 C
deep = copy.deepcopy(src) # 新外层 + 新内层 B'、C'
```

#### 6. Python 按 LEGB 顺序查找名字

Local（当前函数内部，函数参数、函数里赋值的变量）→ Enclosing（外层函数，闭包，内层函数看到外层函数的变量）→ Global（模块）→ Builtins（内置）。

```python
x = 1
def f():
    print(x)     # 报 UnboundLocalError！
    x = 2        # 因为函数里出现了对 x 的赋值，x 在整个函数内都被判定为 local
    
#核心思想，函数里只要给某个名字赋过值，它在整个函数里就是局部变量，和"先读到未赋值的局部变量"冲突就报错
```

在 Python 里，函数本身也是一个"值"，可以赋值给变量、放进列表、被返回；只有写出名字(...) 时才真正执行它。 

```python
from collections.abc import Callable

def make_multiplier(scale: float) -> Callable[[float], float]:
    def multiply(x: float) -> float:
        return x * scale
    return multiply

double = make_multiplier(2.0)
print(double(3.0))  # 6.0
#double就是一个函数对象，类型是function
#可以理解成：make_multiplier(2.0) 造出了一台"乘以 2"的机器，double 是这台机器的名字；double(3.0) 才是把 3.0 塞进机器里运行。再调用一次 make_multiplier(10) 会造出另一台"乘以 10"的机器，两台互不影响，各自记着自己的 scale。

-----------------------------------------------------------------------------

# 三个函数最终都读取同一个 i，结果都是 2
bad = [lambda: i for i in range(3)]

# 用默认参数在每轮定义时保存当前值
good = [lambda i=i: i for i in range(3)]
print([fn() for fn in good])  # [0, 1, 2]

```

lambda是匿名函数的简写，格式是lambda参数: 表达式，这里bad是一个三个函数对象的list列表

#### 7. Python 的特殊方法让对象接入语言协议

例如，实现 `__len__` 后可调用 `len(obj)`，实现 `__iter__` 后可被 `for` 遍历。

#### 8. `@` 表示装饰器

@dataclass是类装饰器，@classmethod是方法装饰器，让方法的第一个参数变成类本身

**`@dataclass` 是「自动写代码」的机器**（省掉手写 `__init__`/`__repr__`/`__eq__`）； **`@classmethod` 是「把第一个参数换成类」的开关**（省掉先造实例才能调用的麻烦）。

#### 9. 迭代器和生成器：按需生产数据

yield是生成器函数，iterator是迭代器，生成器函数是编写迭代器的简介方式，**函数体内只要出现 `yield`，整个函数就变成生成器函数**——不管你调多少次，它都不会像普通函数那样直接跑完返回结果。

#### 10. 装饰器就是一个普通函数

**接收一个可调用对象，返回另一个可调用对象。** `@` 只是语法糖。

在调用边界附加行为

```python
from collections.abc import Callable
from functools import wraps
from time import perf_counter
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

def timed(fn: Callable[P, R]) -> Callable[P, R]:
    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        start = perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            elapsed_ms = (perf_counter() - start) * 1_000
            print(f"{fn.__name__}: {elapsed_ms:.3f} ms")
    return wrapper

@timed
def preprocess(values: list[float]) -> list[float]:
    return [value * 2 for value in values]


##  @timed = 在函数调用前后加计时代码；@wraps(fn) = 保留原函数名和文档，让装饰后"看起来还是原函数"。
##  @timed 等价于 preprocess = timed(preprocess)。functools.wraps 会保留函数名、文档字符串等属性，这对日志、测试和框架反射很重要。
```

#### 11. 上下文管理器

```python
from contextlib import contextmanager
from collections.abc import Iterator
from time import perf_counter

@contextmanager
def timer(name: str) -> Iterator[None]:
    start = perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (perf_counter() - start) * 1_000
        print(f"{name}: {elapsed_ms:.3f} ms")

with timer("load data"):
    data = [value for value in range(100_000)]

    
## 如果只是单个调用点需要计时，一个普通的 with timer(): 往往更直白，不必为了“高级”而使用装饰器。
```

with语句是成对的准备收尾动作，收尾一定执行，所以 `with timer("load data"):` 的意思是：进入这个块时启动计时，离开块时打印耗时。

@contextmanager装饰器相当于把一个“生成器函数”改造成上下文管理器，`yield` 之前的代码 = `__enter__` 里做的事；`yield` 本身 = 交出控制权，`with` 块在这里执行；`yield` 之后的代码 = `__exit__` 里做的事，`@contextmanager` 是把普通生成器函数变成 `with` 能用的工具。

不是 `with` 需要"装饰器"，而是 `with` 需要对象有 `__enter__`/`__exit__`；文件、锁、数据库连接天生就有，而你的生成器没有，`@contextmanager` 就是帮你把这两条"缝隙"补上，让 `with` 能驱动它，所以「任何实现了 `__enter__` 和 `__exit__` 的对象 = 上下文管理器」，而 `@contextmanager` 只是帮你少写这两个方法的快捷方式。

#### 12. `@dataclass` 是类装饰器，给类嵌入了三个特殊函数

```python
from dataclasses import dataclass
from collections.abc import Sequence

@dataclass(frozen=True)
class ShardSpec:
    rank: int
    world_size: int

def shard(values: Sequence[int], spec: ShardSpec) -> Sequence[int]:
    return values[spec.rank::spec.world_size]


# Sequence[int]	“给我任何能切片的整数序列”，我不改它
# ShardSpec(frozen=True)	“这份 rank/world_size 的规格一旦定下就不会变”，可缓存可当 key
# values[rank::world_size]	“从第 rank 个开始，每 world_size 个取一个” → 每个 worker 拿到自己那一份
```

<a id="sec-2-4"></a>

### 2.4 Python 并发与性能分析

#### 1. 并发并行

**并发（concurrency）**：多个任务在同一时间段内推进；

**并行（parallelism）**：多个任务在同一时刻真正执行。

#### 2. GIL

是一个进程级别的互斥锁，CPython用来保护自己内部状态，同一进程中，通常只有一个线程能同时执行 Python 字节码，字节码是编译之后的给python虚拟机看的指令序列，CPython 是这门语言最主流的实现

```
进程（独立内存）
├── 线程 A ──┐
├── 线程 B ──┼──→ 抢同一把 GIL ──→ 同一时刻只有一个能执行字节码
└── 线程 C ──┘
```

Python CPU 密集是说时间花在 CPython 虚拟机**逐条 dispatch 字节码**上。GIL 全程被占着 → 多线程 = 0 加速

GIL并不是让多线程没用，脑子里需要知道，什么情况下线程会失效、什么情况下不会

判断一个 Python 程序能不能靠多线程提速，只需要问一句：这段时间里，线程是在“跑 Python 字节码”，还是在“等”或者“跑 C 代码”？ 前者不能并行，后两者可以。

#### 3. 多进程：绕开 GIL，但是数据搬运有成本

多进程的本质是花钱购买真正的并行能力： GIL 收的是“并行税”（同进程内线程没法同时跑 Python 代码），多进程免了这笔税；但每次跨进程都要付“搬运费”。 只有当“计算量 ≫ 搬运量”时，多进程才划算。

多进程的主要成本包括：

- 创建进程和独立解释器
- 参数与返回值的序列化/反序列化；
- 复制或映射内存
- 进程间通信与同步

`if __name__ == "__main__":` 对使用 `spawn` 启动子进程的平台尤其重要，可避免子进程重新导入模块时递归创建新进程，守卫，避免再次执行创建进程池

#### 4. asyncio：协作式 I/O 并发，用事件循环调度协程

协程只在await处主动让出控制权，当任务在等待的时候，将线程给别的任务用，之前是一个线程做一个任务，任务等待的时候也占用了这个线程，当你使用了asyncio时，一个线程处理一万个任务，谁好了就处理谁，任务等待的时候去做别的任务

```python
import asyncio

async def worker(name: str, delay: float) -> str:
    await asyncio.sleep(delay)  # 模拟非阻塞 I/O
    return name

async def main() -> None:
    results = await asyncio.gather(
        worker("a", 0.2),
        worker("b", 0.1),
    )
    print(results)

asyncio.run(main())

```

什么是协程，`async def` 定义的函数。**调用它不会立刻执行**，只是返回一个待办事项对象，worker("a", 0.2)

什么是事件循环，一个 `while` 循环 + 就绪队列 + 定时器堆。它不停问“谁准备好了”，把准备好的任务推进一小步，asyncio.run(main())创建的就是事件循环

什么是await，唯一的让出点，我这里要等，让别人先跑， await asyncio.sleep(delay)

理解：我们在调用async def函数时候（也就是协程），函数体压根不会执行，它只会返回一个协程对象，有三个路启动它

await worker("a", 0.2)                          # ① 直接 await
asyncio.create_task(worker("a", 0.2))           # ② 包成 Task
asyncio.gather(worker("a", 0.2), ...)           # ③ 交给 gather（内部也是 ②）

上面这段代码里，worker("a", 0.2)跑到await asyncio.sleep(delay)被挂起，worker("b", 0.1)跑到worker("b", 0.1)也被挂起

![image-20261126215159383](./assets/image-20261126215159383.png)

#### 5. 正确做基准测试

**性能数字只有在测量方法正确时才有意义**，别只测一次、别把初始化算进去、别在异步系统上用 CPU 计时器直接当执行时间——**先定义清楚你测的是什么，再让测量方式配得上这个定义**

#### 6. 从慢定位到具体代码的顺序

建议按由粗到细的顺序：

1. **端到端计时**：确认回归真实存在；
2. **阶段计时**：区分数据、计算、通信和保存；
3. **函数级 profiling**：用 `cProfile` 找累计耗时高的函数；
4. **行级/采样 profiling**：进一步定位热点行或原生调用栈；
5. **内存 profiling**：用 `tracemalloc` 等工具找 Python 分配增长；
6. **GPU profiling**：进入 PyTorch Profiler、Nsight Systems/Compute 等专用工具。

#### 7. Python 性能优化的优先级

①先改算法复杂度和数据结构；

②减少不必要的 I/O、复制和序列化；

③把细粒度 Python 循环改成批处理/向量化原生算子；

④减少 Python 与 C++/GPU 边界的频繁往返；

⑤确认热点后，再写 C++、CUDA 或 Triton 扩展。

<a id="sec-2-5"></a>

### 2.5 C/C++：内存、生命周期与资源管理

#### 1. 值、地址、指针与引用

```c++
&表示引用，&value表示value的地址
*表示指针，int* ptr表示指向int的指针
int& ref = value，int&表示别名，ref就是value
*ptr表示解引用指针
指针可以为空，可以重定向
    
void consume(T value);          // 按值：函数获得自己的对象
void update(T& value);          // 可变借用：函数会修改调用方对象
void inspect(const T& value);   // 只读借用：避免复制
void optional(T* value);        // 指针可能为空，通常不拥有对象

```

#### 2. 数组、指针与连续内存

**原生数组在大多数表达式中会退化为首元素指针，长度信息丢失**（`sizeof(arr)` 在函数里只剩指针大小）

```c++
//老式C, 老式 C API（包括 CUDA）的签名几乎都是 指针 + 长度
void scale(float* data, std::size_t size, float factor) {
    for (std::size_t i = 0; i < size; ++i) {
        data[i] *= factor;
    }
}

//data[i] 等价于 *(data + i)：指针先往后跳 i × sizeof(float) 字节，再解引用；*= 是原地写入，改的就是调用方的内存


//现代C
#include <span>

void scale(std::span<float> values, float factor) {
    for (float& value : values) {
        value *= factor;
    }
}

//for (float value : values) 是按值拷贝，循环里改 value 不会影响原数组；必须是 float& 或 const float&，代码里value是别名，是引用，改动的话就会改动原数组的内容
```

`std::span` 不拥有数据，只是“指针 + 长度”的轻量视图。调用期间底层内存必须仍然有效。

第一段是「指针 + 长度」的经典 C 风格：知道起点、必须自己带长度，灵活但容易出错；第二段用 `std::span` 把「指针 + 长度」打包成一个不拥有数据的视图，参数更少、更通用、更安全。**读别人代码时两种都会遇到，CUDA kernel 里至今主要还是第一种。**

#### 3. 矩阵，内存是一维的，"二维矩阵"只是我们脑补出来的形状

矩阵在内存里实际是一行接一行平铺存储的（行主序，row-major，C/C++/NumPy/PyTorch 默认）

![image-20261127003742559](./assets/image-20261127003742559.png)

**`offset = row × N + col` 把二维坐标换算成一维内存地址**；记住两件事就够了：① CUDA 里只有扁平指针，必须手算它；② 按行连续访问快、跨列跳跃访问慢，这条规律贯穿缓存、合并访存和 tensor 布局。

GEMM、卷积、Attention 的 kernel 里，全都在做 `row * N + col` 这类地址计算，以及更一般的形式 `row * ld + col`（`ld` = leading dimension，因为矩阵可能只是大矩阵里切出来的一块子矩阵）

#### 4. RAII，资源获取就是初始化，在构造时获取资源，在析构时释放资源

```c++
#include <cstdio>
#include <stdexcept>

class File {
public:
    explicit File(const char* path)
        : handle_(std::fopen(path, "rb")) {
        if (handle_ == nullptr) {
            throw std::runtime_error("failed to open file");
        }
    }

    ~File() {
        std::fclose(handle_);
    }

    File(const File&) = delete;
    File& operator=(const File&) = delete;

private:
    std::FILE* handle_;
};

//构造函数，类初始化的时候调用，析构函数，类生命周期结束的时候执行
```

实际项目中优先使用标准库已有的 RAII 类型，如 `std::vector`、`std::string`、`std::fstream`、`std::lock_guard` 和智能指针，不要重复造轮子。

#### 5. 智能指针和所有权

```c++
auto unique = std::make_unique<Buffer>(1024);
// 完全等价于：
std::unique_ptr<Buffer> unique = std::make_unique<Buffer>(1024);

//auto的作用是让编译器在编译期从初始化表达式推出类型，然后当成你手写了这个类型
```

C++中所有权必须显示表达出来，如果所有权没有共享需求，不要使用 `shared_ptr`。“避免思考所有权”不是共享所有权的合理理由。

#### 6. `std::vector` 的初始化与移动语义

```c++
std::vector<float> values(1'000'000, 0.0f);
└──────┬──────┘  └──┬─┘ └───┬───┘ └─┬─┘
     类型            变量名   参数1   参数2
    

std::vector<float> a(1'000'000, 0.0f);   // ✅ 100 万个元素，全是 0.0f
std::vector<float> b{1'000'000, 0.0f};   // ⚠️ 只有 2 个元素：1000000.0f 和 0.0f

#include <utility>
#include <vector>

std::vector<float> make_buffer() {
    std::vector<float> values(1'000'000, 0.0f);
    return values;  // 编译器通常消除复制，必要时可移动
}

auto a = make_buffer();
auto b = std::move(a);  
// a 仍有效，但内容处于未指定状态，移动：只搬 3 个指针，a 变成空（O(1)，快）
// std::move 只是给 a 贴了一张“可以搬走”的标签，让编译器愿意调用移动构造而不是拷贝构造。
/* 
	b._M_start          = a._M_start          ← 把地址抄过来
    b._M_finish         = a._M_finish
    b._M_end_of_storage = a._M_end_of_storage
    a._M_start          = nullptr             ← 让 a 忘掉这块内存
    a._M_finish         = nullptr
    a._M_end_of_storage = nullptr
*/



```

如果类只由标准库 RAII 成员组成，通常无需手写析构、复制和移动操作，这就是 **Rule of Zero**。只有直接管理特殊资源时才需要自定义这些操作，并清晰定义所有权

不要随手对返回值写 `std::move`；它可能阻止返回值优化。也不要在移动后假设源对象仍保留原内容。

#### 7. undefined behavior，UB

```c++
std::vector<int> values(4);
values[4] = 1;  // 越界，未定义行为，指向了第五个元素，然后赋值为1

//和java巨大的差异
std::vector<int> a(4);          // size=4,  4 个元素，下标 0~3
std::vector<int> b; b.reserve(4); // size=0,  一个元素都没有，容量 4
//java 中 new ArrayList<>(4) 是“容量 4、元素 0 个”，reserve(n) 表示“先申请能放下 n 个元素的内存，但一个元素都还没创建
```

<a id="sec-2-6"></a>

### 2.6 C++ 编译、链接、模板与构建系统

#### 1. 从源代码到可执行文件

```c++
  a.cpp  b.cpp  c.cpp        ← 源文件
     │
     │  ① 预处理（cpp / g++ -E）
     ▼
  a.ii  b.ii  c.ii           ← 展开 #include、宏、条件编译（纯文本）
     │
     │  ② 编译（cc1plus / g++ -S）   语法 + 类型检查
     ▼
  a.s   b.s   c.s            ← 汇编文本（人可读）
     │
     │  ③ 汇编（as / g++ -c）
     ▼
  a.o   b.o   c.o            ← 机器码 + 符号表 + 重定位表
     │
     ├──────────── ④ 归档（ar rcs）────────────► libx.a  （一堆 .o 的包）
     │
     │  ⑤ 链接（ld / g++）
     ▼
  app.exe  或  libx.so        ← 已解析符号、已重定位的"可加载映像"
     │
     │  ⑥ 装载（ld.so / LoadLibrary）
     ▼
  进程的内存映像
```

#### 2. 编译、ABI 与动态库搜索路径

g++ -c实际执行了编译加汇编的动作，由.cpp - .s - .o三个路径，我们常说的编译实际上是编译加汇编的综合

编译通过不代表实现存在，源码兼容不代表二进制兼容（ABI，二进制层面的调用规定、名称修饰、对象布局和标准库类型实现等等），经常会出现ABI不兼容的情况

Linux 动态库搜索会受到二进制的 RPATH/RUNPATH、`LD_LIBRARY_PATH`、系统缓存与默认目录影响。临时设置 `LD_LIBRARY_PATH` 适合诊断，不应成为掩盖安装布局问题的长期万能方案。

`LD_LIBRARY_PATH` 是“临时告诉加载器去哪找”，而 RPATH/`ldconfig` 是“让二进制自己知道去哪找”。

前者是诊断工具，后者才是部署方案。

```c++
# 库随手扔在 /opt/myapp/lib，程序根本不知道去哪找
cp libfoo.so /opt/myapp/lib/

# 于是要求每个使用者都先 export 一下
export LD_LIBRARY_PATH=/opt/myapp/lib:$LD_LIBRARY_PATH
./app        # 好了
    
/*
export LD_LIBRARY_PATH=/opt/myapp/lib:$LD_LIBRARY_PATH = "在这个终端里，先到 /opt/myapp/lib 找库，找不到再用原来的路径"。

export 保证子进程能看见它；放在前面保证新库优先；保留 $LD_LIBRARY_PATH 保证不破坏已有配置。 但它只活在这个 shell 里 —— 这正是它适合诊断、不适合部署的原因。
*/
```

#### 3. 模板：编译期的代码生成器

```c++
template <typename T>
T add(T lhs, T rhs) {
    return lhs + rhs;
}

auto i = add(1, 2);        // 实例化 add<int>
auto f = add(1.0f, 2.0f);  // 实例化 add<float>

//类型变成了参数，typename和class完全一样
//auto就是编译期类型推导的作用

template <typename T, std::size_t N>
T sum(const std::array<T, N>& values) {
    T result{};
    for (const T& value : values) {
        result += value;
    }
    return result;
}

//参数类型是 std::array<T, N>：元素类型 T、长度 N 的定长数组
//T result{};实际上就是定义了一个T类型的变量result，然后进行初始化
```

模板的本质不是复用代码，而是用代码生成代码，代价是编译时间和体积，收益是零运行时开销的类型安全

模板必须把声明和定义都放在头文件

#### 4. 举个例子说明一下编译和链接的区别

```c++
// add.h
int add(int, int);        // 只有声明 ✓ 足够


// main.cpp，只有调用没有实现
auto x = add(1, 2);       // 编译器的产出：
                          //   mov edi, 1
                          //   mov esi, 2
                          //   call _Z3addii     ← 只写“去调这个符号”

//app.cpp
int add(int x, int y){
    return x + y;
}
```

编译 `main.cpp` 时，编译器只看到 `add.h` 复制过来的**声明**，于是它生成一条 `call _Z3addii`，并在 `main.o` 里留下一条欠条 `U _Z3addii`。

编译 `add.cpp` 时，编译器看到的是**声明 + 函数体**，于是生成真正的机器码，并在 `add.o` 里记下 `T _Z3addii`。

链接器把所有 `.o` 的符号表合成一张全局表，逐个把 `U` 和 `T` 配对，配对成功后把 `call` 后面的 4 字节地址填上。配不上就报 `undefined reference`。

**而“返回值不能重载”是另一件事**：它源于 C++ 语言规定“重载决议不考虑返回类型”（编译器无法从 `f(1)` 这个表达式判断你要哪个），和链接器无关；mangling 不编码返回类型，只是这条规则在二进制层面的自然结果

#### 5. STL 容器与迭代器

有序树就是平衡二叉搜索树，主流实现是红黑树

deque结构是一块块buffer + 一个中控数组

```c++
          2(B)
        /      \
     1(B)      4(B)
              /    \
           3(R)    5(R)
           
//红黑树的叶子指的是外部空节点NIL，也叫哨兵 外部节点           
           
           
           
           
              ┌─ 中控数组（map）：存每块的首地址 ─┐
              │                                   │
              ▼                                   │
     ┌────────┬────────┬────────┐                │
 map │  p0    │  p1    │  p2    │                │
     └───┬────┴───┬────┴───┬────┘                │
         │        │        │                     
         ▼        ▼        ▼                     
 块0: [ _  _  1  2 ]   ← 每块固定大小（libstdc++ 默认 512 字节）
 块1: [ 3  4  5  6 ]      对 int 就是 128 个/块
 块2: [ 7  _  _  _ ]
       └── 头尾预留空位，方便两端插入
```

#### 6. 最小 CMake 项目

CMake是构建系统生成器，项目的构建说明书，不是编译器也不是构建工具本身，是生成构建工具的规则文件

打个比方，**CMake 是“菜谱翻译器”，Make 是“厨师”。** 你写一份 CMakeLists.txt（中文菜谱），CMake 把它翻译成 make 能看懂的形式（Makefile），厨师（make）照着做。

```cmake
cmake_minimum_required(VERSION 3.20)
project(vector_ops LANGUAGES CXX)

add_library(vector_ops src/vector_ops.cpp)
target_include_directories(vector_ops PUBLIC include)
target_compile_features(vector_ops PUBLIC cxx_std_20)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(vector_ops PRIVATE -Wall -Wextra -Wpedantic)
endif()

```

CMakeLists.txt回答了

1. 这个项目叫什么、用什么语言、要什么版本的 CMake
2. 要产出哪些**目标**（可执行文件 / 库）
3. 每个目标由哪些源文件构成
4. 每个目标需要什么**头文件路径、C++ 标准、编译选项、依赖库**

现代 CMake 的核心是 **target**。用 `target_include_directories`、`target_link_libraries`、`target_compile_features` 描述依赖，少用全局的 `include_directories` 和手工拼接编译命令。

#### 7. 高性能并发优化前，首先保证正确性

使用 ThreadSanitizer 等工具检查数据竞争。

互斥锁保证临界区互斥，原子类型适合简单共享状态，条件变量用于等待状态变化。不要把 `volatile` 当作线程同步工具；它不提供原子性或线程间 happens-before 关系。

原子性就是说一个操作要么全部完成，要么完全没发生，中间状态别人看不见

<a id="sec-2-7"></a>

### 2.7 Python 与 C++ 互操作

#### 1. 跨语言并不自动变快

一次调用要做参数检查、类型/布局转换、可能的数据复制和异常翻译。如果每个元素都跨一次边界，绑定开销可能完全吞掉原生计算收益。理想接口通常传递一个批次或连续缓冲区。

#### 2. 核心原则是跨语言边界不要转移所有权，谁分配，谁释放

#### 3. `pybind11`：自然地绑定 C++ 接口

绑定可以写得很自然，但边界上要核对的事反而更多了

|              | 6.2 `ctypes`                | 6.3 `pybind11`                          |
| ------------ | --------------------------- | --------------------------------------- |
| 干什么       | **调用别人已经编好的 C 库** | **把你自己的 C++ 变成一个 Python 模块** |
| 需要编译吗   | ❌ 直接加载 `.so`            | ✅ 要编译扩展                            |
| 能暴露什么   | 只有 C ABI（函数、POD）     | **函数、类、方法、异常、STL、numpy**    |
| 谁做类型转换 | 你手写 `argtypes`（运行时） | 编译器（**编译期**生成转换代码）        |

#### 4. 什么是零拷贝

零拷贝指的是“传地址、不传数据”：共享同一块内存，而非复制一份，让两个组件看同一块内存，而不是各存一份

它要求双方对以下契约达成一致：

```c++
地址 + 元素类型 + 形状 + 步长 + 设备 + 生命周期 + 可变性
```

<a id="sec-2-8"></a>

### 2.8 Linux 基础

#### 1. 文件目录文本流

```bash
python train.py >train.log 2>train.err       # 分别重定向
python train.py >train.all.log 2>&1           # 合并输出
rg 'loss=' train.log | tail -n 20

          ┌──────────────┐
  键盘 ──►│  0  stdin    │
          │              │
          │  1  stdout   │──► 正常输出（print / printf）
          │              │
          │  2  stderr   │──► 错误/警告（traceback / warnings）
          └──────────────┘
          
```

| 片段             | 含义                                                         |
| ---------------- | ------------------------------------------------------------ |
| `>train.log`     | stdout 写进 `train.log`（文件不存在就创建，存在就清空）      |
| `2>train.err`    | stderr 写进 `train.err`                                      |
| `>train.all.log` | 先把 stdout 指向文件                                         |
| `2>&1`           | 让 fd 2 指向“fd 1 此刻指向的地方”，也就是同一个文件，效果是两个流都进同一个文件，按时间顺序交错。 |

#### 2. 引号、变量与退出码

```bash
name='experiment 01'
printf '%s\n' "$name"   # 双引号：变量展开，但整体保留为一个参数 → experiment 01
printf '%s\n' '$name'   # 单引号：不展开，原样输出 → $name
printf '%s\n' $name     # 不加引号：按空格拆成两个参数 → experiment / 01
```

未加引号的变量可能发生单词分割和通配符展开。Shell 脚本中几乎总应写 `"$variable"`。

```bash
python check_data.py
status=$?
printf 'exit code: %s\n' "$status"

```

`$?` 取上一条命令的退出码，必须紧接着取，中间再跑任何命令就会覆盖

脚本里常用 `if ! cmd; then`、`cmd || exit 1` 做判断。

注意：在shell脚本里面，1表示失败是假值，0表示成功是真值，`||` 是短路或，先判断左边，左边成功就结束，左边失败才执行右边

```bash
#!/usr/bin/env bash
set -euo pipefail
```

-e：未处理的失败 → 立即退出

-u：使用未定义变量时报错并退出（防止变量拼错变成空字符串）

-o pipefail 连起来读：启用名为 pipefail 的选项

#### 3. 权限模型

```bash
ls -l script.sh
# -rwxr-x---  owner group ... script.sh

chmod u+x script.sh          # 给所有者增加执行权限
chmod 640 config.yaml        # owner: rw, group: r, other: none

# u+x是chmod的符号模式，含义是给user增加execute权限，u代表所有者，+代表增加，x代表执行

# 640 chmod的八进制数字模式，三位分别对应所有者/组/其他，r=4 w=2 x=1，6=4+2，所以权限分别是读+写，只读和无权限
```

r/w/x 对文件分别表示读、写、执行；对目录则表示列出名称、修改目录项、穿越目录。权限问题先用 ls -l、id 和父目录权限定位，不要习惯性 chmod 777

#### 4. Linux 进程的处理原则

①优先使用 `SIGTERM`，让程序有机会保存 checkpoint、释放共享资源和刷新日志。`SIGKILL` 无法被捕获或清理

②长期远程任务可使用 `tmux` 或集群调度系统，而不是仅依赖 SSH 终端：

```bash
tmux new -s train
# Ctrl-b d：退出但保持会话
tmux attach -t train
```

**③ 常见的命令**

| 问题     | 常用命令                             |
| :------- | :----------------------------------- |
| CPU/负载 | `top`、`uptime`、`mpstat`            |
| 进程内存 | `ps`、`top`、`pmap -x PID`           |
| 系统内存 | `free -h`、`vmstat`                  |
| 磁盘容量 | `df -h`                              |
| 目录占用 | `du -sh PATH`、`du -h --max-depth=1` |
| 文件 I/O | `iostat`、`iotop`                    |
| 监听端口 | `ss -lntp`                           |
| 连接测试 | `curl -v URL`、`nc -vz HOST PORT`    |

“内存不够”至少可能指主机 RAM、GPU 显存、共享内存 `/dev/shm`、进程地址空间限制或磁盘满。先确认资源种类再行动

#### 5. 环境变量

环境变量由父进程传给子进程。修改 `~/.bashrc` 不会神奇地改变已经运行的终端、IDE 或服务。环境变量在进程创建的那一刻被“快照”复制，之后父进程再改，子进程也看不到。

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

env | sort
which nvcc
type -a python

# ${LD_LIBRARY_PATH:-}表示 检查 LD_LIBRARY_PATH 有没有定义/为空
# 检查的是 LD_LIBRARY_PATH 自己，不是 CUDA_HOME。它的作用是避免变量为空时拼出一个以冒号结尾的路径 —— 而空路径元素在 ld.so 眼里等于“当前目录”，既是 bug 也是安全隐患。
```

```
┌─────────────────────────────────────────┐
│ shell 内部变量（只存在于 bash 自己的内存里）   │
│   FOO=bar                               │
│   echo $FOO   →  bar   ✅                │
└─────────────────────────────────────────┘
                    │ export FOO
                    ▼
┌─────────────────────────────────────────┐
│ 环境变量（会被复制给子进程）                 │
│   子进程 python 里 os.environ['FOO'] → bar ✅ │
└─────────────────────────────────────────┘
```

export的作用是把这个变量登记到环境变量表中，这样 fork + exec 出来的子进程能继承它。

#### 6. 调试原生程序

```bash
g++ -g -O0 main.cpp -o app
gdb ./app


g++  -g  -O0  main.cpp  -o  app
 │    │   │      │       │   │
 │    │   │      │       │   └── ④ 输出文件名：app
 │    │   │      │       └────── ③ 选项 -o：表示"下一个词是输出文件名"
 │    │   │      └────────────── ② 输入的源文件
 │    │   └───────────────────── ③ 选项 -O0：优化等级 0（不优化）
 │    └───────────────────────── ② 选项 -g：生成调试信息
 └────────────────────────────── ① 程序名：C++ 编译器
```

-O0表示零级优化，不是小写o零

什么是gdb，命令行调试器，GNU Debugger，让程序停下来，检查内部状态

g++表示C++编译器，-g表示生成调试信息 

<a id="sec-2-9"></a>

### 2.9 环境隔离和 GPU 软件栈

#### 1. 环境隔离就是让每个项目用自己的依赖

比如项目 A 需要某个库的旧版，项目 B 需要新版。两个项目各用一个环境，就可以各自安装所需版本，切换项目时激活对应的环境。`venv`、conda 和容器的区别在于，它们能管到哪一层。

**补充**：

1. pip是python的包安装工具，负责安装不同的包，例如 python -m pip install numpy，始终用 `python -m pip` 可以减少“运行的是 A 环境的 Python，却调用 B 环境的 pip”这类混淆。
2. 解释器自始至终都只有一个，虚拟环境调用的也是外部的解释器，当我们用本地的py 3.12创建多个虚拟环境时，即使他们的第三方库不同，但是解释器也是一个
3. `-m` 让前面的 `python` 找到指定的模块，并把它当作程序执行。你看到的两条命令用的是同一个规则，例如python -m pip install numpy的含义是运行 pip，把 install numpy 交给它处理。
4. `venv` 从你已有的 Python 出发，conda 可以把 Python 本身作为依赖装进环境。

#### 2. 容器不是虚拟机

**Docker 容器可以带着自己的应用和依赖运行，同时借用宿主机的内核和 GPU 驱动**，GPU 容器通常仍使用**宿主机 NVIDIA 驱动**，再通过 NVIDIA Container Toolkit 把设备和驱动库暴露给容器

把宿主机的当前目录挂载到容器里的 `/workspace` 后，**在容器里改这个目录里的文件，宿主机上的文件也会跟着改**。这和 GPU 的例子一样，都是在说明容器可以访问启动时明确提供给它的宿主机资源。

#### 3. GPU 软件栈，四个层级

 **GPU 工作、运行现成的 PyTorch 算子、编译自己写的 CUDA 代码，分别靠哪一层软件。** 平时这几层都容易被笼统地叫作「CUDA」，但是要学会区分

| 组件                      | 它负责什么                                                   |
| ------------------------- | ------------------------------------------------------------ |
| **NVIDIA Driver**         | 让操作系统和应用能使用 GPU。上一节容器借用的就是宿主机上的这套驱动。 |
| **CUDA Toolkit**          | 写和编译 CUDA 程序用的开发工具包。里面有 `nvcc`、头文件、调试和性能分析工具。 |
| **CUDA Runtime 和数学库** | 程序运行时用到的组件。比如 `cudart` 提供分配显存、启动 GPU kernel 的接口，cuBLAS 提供矩阵乘法等运算。 |
| **cuDNN**                 | 面向深度学习算子的独立加速库，比如提供卷积实现。             |

#### 4. GPU 环境诊断顺序

```bash
# 1. 驱动是否看到设备，nvidia-smi 查询 NVIDIA 驱动，并显示它能看到的 GPU。如果它报错说无法和驱动通信，先查驱动。命令如果是在容器里跑的，还要确认启动容器时有没有把 GPU 提供给它
nvidia-smi

# 2. 编译工具链来自哪里
which nvcc
nvcc --version

# 3. Python 与框架来自哪里
# 让Python 自己打印可执行文件路径。-c 表示执行引号里的代码。路径可以帮你确认自己用的是系统 Python、.venv，还是某个 conda 环境。
which python
python -c 'import sys; print(sys.executable)'

# 4. 框架看到什么
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("built with CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("device count:", torch.cuda.device_count())
PY

```

<a id="sec-2-10"></a>

### 2.10 实战案例：给 Python 添加一个 C++ 算子

下面用 `pybind11` 实现逐元素缩放，完整走过源码、构建、导入和验证。这个例子只为了展示跨语言链路；真正的数值计算应优先使用成熟向量化库。

**这一小节回答的是，怎样把一个 C++ 函数做成 Python 可以 `import` 并调用的模块？**

------

#### 一些记录问题

##### 1. CMake 是什么？`CMakeLists.txt` 每行在做什么？

**CMake 是生成构建规则的工具。** 它读取 `CMakeLists.txt`，根据里面的指令找依赖、确定要编译哪些源文件、生成构建规则。接下来运行 `cmake --build build`，构建工具才会按这些规则调用 C++ 编译器，把 `scale.cpp` 构建成 Python 能加载的扩展文件。

| 教程里的这一行                                               | 它的意思                                                     |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| `cmake_minimum_required(VERSION 3.20)`                       | 要求 **CMake** 版本至少是 3.20。                             |
| `project(fast_scale LANGUAGES CXX)`                          | 项目叫 `fast_scale`，启用 C++ 构建。`CXX` 是 CMake 对 C++ 的写法。 |
| `find_package(Python COMPONENTS Interpreter Development REQUIRED)` | 找到 Python 解释器和构建扩展需要的开发组件，例如 Python 头文件。`REQUIRED` 表示找不到就报错。 |
| `find_package(pybind11 CONFIG REQUIRED)`                     | 查找 `pybind11` 提供的 CMake 配置文件。找到后，下面的 `pybind11_add_module` 就可以使用了。 |
| `pybind11_add_module(fast_scale scale.cpp)`                  | 用 `scale.cpp` 构建一个名叫 `fast_scale` 的 Python 扩展模块。 |
| `target_compile_features(fast_scale PRIVATE cxx_std_17)`     | 要求构建 `fast_scale` 时至少支持 C++17。`PRIVATE` 表示这项要求只用于构建这个目标本身。 |

这里的 `pybind11_add_module` 会处理 Python 扩展所需的编译设置和文件命名。

##### 2. `PYBIND11_MODULE` 这段在做什么？

**它把已经写好的 C++ 函数 `scale` 注册成 Python 能调用的 `fast_scale.scale`。**

- **`PYBIND11_MODULE(fast_scale, module)`** 是 `pybind11` 提供的 C++ 宏。第一个参数 `fast_scale` 是 Python 里的模块名。第二个参数 `module` 是大括号里可以使用的 C++ 变量，代表正在初始化的 Python 模块。
- **`module.def("scale", &scale, ...)`** 在模块里注册一个函数。`"scale"` 是给 Python 用户看的函数名，`&scale` 是 C++ 函数 `scale` 的地址，告诉绑定代码实际该调用哪个函数。
- **`pybind11::arg("input")` 和 `pybind11::arg("factor")`** 给第一个和第二个参数取名字。这样 Python 里除了按位置传参，还可以写 `input=` 和 `factor=`。

所以，Python 加载模块时会先完成注册。等你调用下面这行时，才会执行 C++ 里的乘法循环。

```
import fast_scale

fast_scale.scale(input=[1.0, 2.0], factor=2.0)  # [2.0, 4.0]
```

##### 3. NumPy 是什么？

**NumPy 是 Python 的数值计算库。** 它的核心类型 `ndarray` 可以表示一维向量、二维矩阵和更高维的数组。比如把一组数全部乘以 2，可以直接写 `np.array([1.0, 2.0, 3.0]) * 2`。

教程提到 NumPy，是因为它的数值数组有明确的元素类型和数据布局。将来如果把接口改成接收一块连续的 NumPy 数组，C++ 可以直接读取这块数据，省下把 Python 列表逐个转换成 `std::vector` 的开销。

##### 4. `sys.path.insert(0, "build")` 在做什么，build 来自于哪里

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install pybind11
   
   # 第一行cmake指令是配置，第二行cmake指令是编译
   cmake -S . -B build \
     -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
     -DCMAKE_BUILD_TYPE=Release
   cmake --build build --parallel



   python -m venv .venv
   source .venv/bin/activate
   python -m pip install pybind11

   cmake -S . -B build \
     -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
     -DCMAKE_BUILD_TYPE=Release
   cmake --build build --parallel

   ```

   ```python
   # test_scale.py
   import sys

   sys.path.insert(0, "build")
   import fast_scale

   actual = fast_scale.scale([1.0, -2.0, 3.5], 2.0)
   expected = [2.0, -4.0, 7.0]
   assert actual == expected
   print(actual)

   ```

   **CMake 负责把 `fast_scale` 扩展构建出来，`sys.path.insert(0, "build")` 负责让 Python 到扩展所在的目录找它。** 两边通过 `build/` 这个目录接起来

   从 `cmake -S . -B build` 开始的三行是**一条命令**。行末的 `\` 告诉 Bash，下一行接着读。

   - **`-S .`** 指定源码目录。`.` 是当前目录，CMake 会自动在这里读取 `CMakeLists.txt`。
   - **`-B build`** 指定构建目录。CMake 把生成的构建规则等文件放进 `build/`。
   - **`-Dpybind11_DIR="$(python -m pybind11 --cmakedir)"`** 先让 Bash 执行 `$()` 里的命令，拿到 `.venv` 中 `pybind11` 的 CMake 配置目录，再把这个路径交给 CMake。这样，`CMakeLists.txt` 里的 `find_package(pybind11 CONFIG REQUIRED)` 就知道去哪找。外层的双引号让含空格的路径也能作为一个参数传进去。
   - **`-DCMAKE_BUILD_TYPE=Release`** 为教程常用的 Make 或 Ninja 单配置构建选择 `Release`，通常会启用编译优化。

------

<a id="sec-3"></a>

## 3. 数学基础

<a id="sec-3-1"></a>

### 3.1 前置

看到公式能立刻回答三个工程问题，**张量是什么形状、需要多少计算和存储（代价）、怎样实现才稳定**。

<a id="sec-3-2"></a>

### 3.2 线性代数

#### 1. 什么是张量，shape，索引，stride

在 AI Infra 里，可以先把**张量理解成按若干个轴排列的一组数**。有几个轴，就是几维张量。每个轴的长度合起来，就是它的形状 `shape`，标量、向量和矩阵都可以看作张量，举例说明

一个2*3矩阵 `[[1, 2, 3], [4, 5, 6]]`，这个就是一个二维的张量，只是写成了一行，他就是一个2行3列的矩阵

**`stride`（步长）说的是：某个轴的索引加 1，内存位置要移动多少。** `shape` 告诉你每个轴有多长，`stride` 告诉你沿着那个轴怎么找下一个元素，这里的stride是（3，1），行的步长是3，列的步长是1

#### 2. 什么是广播

广播：做逐元素运算时，两个张量怎么把元素配对。 形状相同时，相同位置的元素直接配对。形状不同时，如果**满足对齐规则**，就可以广播，也就是在计算中重复使用较短轴上的数据

从尾部维度向前对齐时，每对维度必须满足：

1. 两者大小相等；或
2. 至少一个大小为 1；或
3. 某一方不存在该维度。

#### 3. 点积

Attention 用 Query 与 Key 的点积衡量匹配程度；Embedding 检索常用归一化后的点积近似余弦相似度

------

如果向量范数接近 0，分母会不稳定，工程实现通常加一个很小的 ϵ

什么是范数，**范数是衡量向量大小的一种方式**。这里用的 **L2 范数**就是箭头的长度。比如 $y=(3,4)$，

![image-20261205175201859](./assets/image-20261205175201859.png)

#### 4. Batched Matrix Multiplication

![image-20261205174028969](./assets/image-20261205174028969.png)

前两维 是 batch 维，每个 `(batch, head)` 独立执行一个矩阵乘法。不要把“高阶张量乘法”想得过于神秘，它通常只是对最后两维做矩阵乘法，前面的维度负责批处理和广播。

#### 5. 仿射变换就是先做线性变换，再加一个固定的偏移

神经网络里常写成 $y=Wx+b$。

#### 6. 低秩近似

如果一个大矩阵的主要信息集中在少数几个独立方向上，就有机会用两个更小的矩阵相乘来近似它，从而减少存储和计算

![image-20261205174848415](./assets/image-20261205174848415.png)

#### 7. SVD 奇异值分解

![image-20261208215830345](./assets/image-20261208215830345.png)

------

理解一下这句话：SVD 本身也有计算和内存成本。大型模型权重的实际压缩通常使用截断、随机化算法或直接训练低秩因子，而不是对所有巨大矩阵做完整 SVD。

这句话在讲：**如果最后只想保留最重要的 10 个方向，可以把计算集中在这 10 个方向上。** 完整 SVD 会先把大矩阵的所有奇异值和对应方向都算出来。矩阵越大，这一步花的时间和内存就越多。

假设有一个 $1000\times1000$ 的权重矩阵 $W$，你想把它近似成秩为 10 的矩阵。这句话提到三种做法：

- **截断**。用能直接求前 10 个奇异分量的算法，只算最重要的那部分。
- **随机化**。用少量随机向量去探测 $W$，估计它最重要的方向，再在一个小得多的矩阵上做分解。它可以和截断一起用。
- **直接训练低秩因子**。从训练设置上就把这层权重写成两个小矩阵的乘积 $W\approx PQ$，然后直接训练 $P$ 和 $Q$。

第三种可以具体算一下。原来的 $W$ 有 **100 万个数**。如果用 $1000\times10$ 的 $P$ 和 $10\times1000$ 的 $Q$ 来近似它，只需要保存 **2 万个数**。这就是「低秩」能省存储的原因。至于保留 10 个方向够不够，就看这个近似在模型上会损失多少效果。

#### 8. LoRA（低秩适配）的低秩更新

**微调大模型时，可以只训练两个小矩阵，用它们给原来的权重加上一份修正。** 这个方法叫 **LoRA（低秩适配）**

![image-20261205182306029](./assets/image-20261205182306029.png)

4096 维输入 → A → 16 维 → B → 4096 维修正

修正分支要经过中间这 16 维，所以 $BA$ 的秩最多是 16，这里里的 $r=16$ 就是中间维数，$\alpha/r$ 是调节修正幅度的系数。如果让这层的全部权重参与微调，需要训练 $4096^2$ 个数。用 LoRA，只需训练两个小矩阵里的 $2\times4096\times16$ 个数，约是前者的 0.78%。这个比例说的是这一层的可训练参数。原权重 $W_0$ 仍然要存放，也仍然参与前向计算。

<a id="sec-3-3"></a>

### 3.3 分块矩阵与 GEMM

#### 1. 归约维 K

就是矩阵乘法中间维度，也就是算出矩阵乘法最后的结果中的一个元素，最少需要多少对元素相乘后相加，把K个乘积加成一个数，就是归约

比如 A 的第一行是 `[1, 2, 3]`，B 的第一列也是 `[1, 2, 3]`。这里 $K=3$，所以输出左上角是：

$$
C_{00}=1\times1+2\times2+3\times3=14
$$

把刚才的 $K=3$ 切成「前两个」和「最后一个」，就可以先算 $1\times1+2\times2=5$，再算 $3\times3=9$，最后把它们加成 $14$。

放到整个矩阵上也是一样。**沿 $M$ 或 $N$ 切，是把输出划成不同的块。沿 $K$ 切，是把同一个输出块的计算分成几段来累加。** 这样 GPU 就可以每次搬入一小块 A 和 B，在片上重复使用这些数据，等所有 $K$ 段都加完，再把输出块写回显存。

#### 2. GEMM

GEMM就是通用矩阵乘法，如果 $A$ 的形状是 $(M,K)$，$B$ 的形状是 $(K,N)$，结果 $C$ 就有 $M\times N$ 个元素。**每个输出元素都要沿 $K$ 做一次点积**。按每一步一乘一加计，整个 GEMM 大约需要 $2MKN$ 次浮点运算。

**矩阵乘法的速度既取决于做多少次乘加，也取决于要从显存搬多少次数据。**

比如算 $C[0,0]$ 和 $C[0,1]$ 时，两次都要用 **A 的第 0 行**。算 $C[0,0]$ 和 $C[1,0]$ 时，两次都要用 **B 的第 0 列**。如果每次算一个输出都回显存重新取数据，相同的数就会被反复搬运。

所以上一小节讲了分块，**把一小块 A 和 B 搬到 GPU 片上，让多个输出元素共用它们**。每个输出的中间和可以留在寄存器里，等 $K$ 方向全部累加完，再把结果写回显存。要算的乘加仍然是那些，省下来的是重复搬数据的开销

#### 3. 算术强度

理想情况下FP16 GEMM 每个输入矩阵只从 HBM 读一次，输出写一次

**FP16 是一种用 16 个二进制位存储一个数的浮点格式**，也叫半精度浮点数。因为 8 位等于 1 字节，**每个 FP16 元素占 2 字节**。这就是 3.3 算显存读写量时，分母里那个 `2` 的来源。

沿用前面的例子，$A$ 是 $2\times3$，$B$ 是 $3\times2$，算出的 $C$ 是 $2\times2$。如果三个矩阵都用 FP16 存储，并假设 **A、B 各读一遍，C 写一遍**：

- **计算量**约是 $2\times2\times3\times2=24$ 次浮点运算。第一个 `2` 来自每一步一乘一加。
- **显存读写量**是 $(6+6+4)\times2=32$ 字节。这里的 `2` 来自每个 FP16 元素占 2 字节。

所以这个例子估算出的算术强度是 **$24/32=0.75$ FLOP/字节**。实际运行还要看数据被重复读了多少次。

#### 4. GEMM 分块时，一块矩阵数据该切多大

块大一些，搬进 GPU 片上的数据往往能被更多输出元素复用。块太大，又可能占用太多共享内存和寄存器，导致 GPU 同时能处理的线程组变少。

![image-20261206130830704](./assets/image-20261206130830704.png)比如，假设用一个 thread block 算一块 $16\times16$ 的输出 tile，每个线程负责一个输出元素。那这个 block 就有 **256 个线程**，分成 **8 个 warp**，由同一个 SM 调度执行。资源够用时，一个 SM 还能同时容纳多个 block

tile 选择是在数据复用、占用率、指令效率和形状适配之间折中。假设把输出 tile 加大，一批搬进来的 A、B 数据就可能供更多输出元素使用，省下重复读显存的时间。同时，每个 block 可能要占用更多共享内存，保存更多中间结果。假如一个 SM 原本能容纳四个这样的 block，改大后只能容纳两个，那么有线程在等数据时，SM 可切换去执行的其他 warp 就可能更少。

#### 5. 矩阵尺寸除不尽 tile 大小时，最后那块该怎么处理

这块装不满的 tile 就叫**尾块**。

比如输出矩阵有 **10 列**，每个 tile 负责 **4 列**。前两块各算 4 列，最后一块只剩 2 列。

```
输出列编号  [0  1  2  3]  [4  5  6  7]  [8  9  ·  ·]
                                         └── 尾块 ──┘
```

有两种常见处理方式：

- **加边界判断或掩码（mask）**。最后一块只读写第 `8`、`9` 列对应的有效位置，防止访问越界。
- **补齐（padding）**。把右侧输入矩阵 $B$ 从 10 列补到 12 列，新加的两列填 `0`。这样每块都可以照常算 4 列，最后取输出的前 10 列。

**掩码多了边界处理，补齐多了存储和计算。** 所以有的 GEMM 实现会给尺寸刚好对齐的输入走快路径，遇到尾块再用能处理边界的通用路径。

#### 6. 同一个矩阵乘法，换一种分块或累加顺序，浮点结果可能会有差异

浮点加法不严格满足结合律，回到 GEMM，每个输出元素都要沿 $K$ 把许多乘积加起来。**改变 tile 的大小，可能就改变了哪些乘积先加、哪些后加**。因此，验证优化版 GEMM 时，通常会用与数据精度相匹配的**误差容限**来判断结果是否足够接近。

<a id="sec-3-4"></a>

### 3.4 概率论

#### 1. 链式法则

![image-20261206132510022](./assets/image-20261206132510022.png)

#### 2. 方差

衡量一组数围绕着平均数有多分散，期望就是按概率加权取平均，对任意随机变量 $Y$，它的方差是「它与**自己的期望**之差的平方

![image-20261206133446541](./assets/image-20261206133446541.png)

![image-20261206151215332](./assets/image-20261206151215332.png)

协方差衡量两个变量共同变化，**协方差看两个变量怎么一起偏离各自的均值**

#### 3. 无偏样本方差

大大大前提是什么，抽样的均值不是整体所有元素的真实均值，因为你只抽了一部分，所以当我们用样本的均值代替了真实的均值之后，平方差总和的期望从 $n\sigma^2$ 降到了 $(n-1)\sigma^2$，这也就是无偏样本方差

**补充**：需要充分理解推导过程

![image-20261206152119528](./assets/image-20261206152119528.png)

#### 4. 最大似然和负对数似然

怎么把「模型应该给正确答案更高的概率」写成一个训练目标

##### ① 什么是最大似然

沿用 4.2 的例子，假设训练数据告诉我们，前文是 `我 想`，正确的下一个 token 是 `吃饭`。一组模型参数给 `吃饭` 的概率是 `0.8`，另一组只给了 `0.2`。对这条训练数据来说，前一组参数让真实答案更可能出现。

有很多条训练样本时，就把模型给每条真实答案的概率乘起来。最大似然就是找一组参数 $\theta$，让这个乘积尽可能大，**数据是给定的，我们在比较不同的模型参数。**

##### ② 为什么训练时写成「负对数似然」？

许多个小于 `1` 的概率相乘，结果容易小到计算机表示不了。取对数可以把连乘变成相加，而且原来概率乘积越大，取完对数也越大。再加一个负号，就把「越大越好」变成了训练里常写的「损失越小越好」：

$$
\mathcal L_{\mathrm{NLL}}=-\sum_i\log p_\theta(y_i\mid x_i).
$$

回到 `吃饭` 的例子，给正确答案 `0.8` 的概率，损失是 $-\log 0.8\approx0.22$。只给 `0.2`，损失就是 $-\log 0.2\approx1.61$。给真实答案的概率越高，这条样本产生的损失越小。

<a id="sec-3-5"></a>

### 3.5 Softmax、交叉熵和 KL 散度

#### 1. 什么是 logits

logits就是模型给每一个候选token打的原始分数，可以为负，也不要求和为1，Softmax 负责把这些分数转成加起来等于1的概率。

Softmax先对每个分数取指数，再除以所有指数的和。这样分数最高的候选仍排第一，所有候选的概率加起来是1，Softmax 对统一平移不敏感，因为分子分母都会乘以相同的指数，这个性质正是稳定实现的依据

![image-20261206155107225](./assets/image-20261206155107225.png)

![image-20261206155127269](./assets/image-20261206155127269.png)

`log_softmax` 用稳定的方式直接算这个结果，能避免极小的概率先被舍入成 `0`，再遇到 $\log 0$

#### 2. 温度参数

决定了概率有多集中，温度改变的是采样分布，不等于修改模型权重，工程实现应先缩放 logits，再应用稳定 Softmax，并谨慎处理非常小的温度

#### 3. 交叉熵、信息熵和 KL 散度

##### ① 交叉熵计算

交叉熵看模型给目标答案分配了多少概率，举个例子来说明这个计算

![image-20261206160133529](./assets/image-20261206160133529.png)

![image-20261206160228958](./assets/image-20261206160228958.png)

##### ② 信息熵

信息熵看一个分布自身有多不确定。如果三个候选都是 $1/3$，熵比较高。如果概率几乎都集中在 `吃饭`，熵就低。

![image-20261206160453433](./assets/image-20261206160453433.png)

##### ③ KL 散度

KL 散度比较两个分布。$D_{\mathrm{KL}}(q\|p)$ 衡量用模型分布 $p$ 描述目标分布 $q$ 时，多出来的代价。两个分布相同时 KL 为 `0`，**交换顺序通常会得到不同的值**

$$
D_{\mathrm{KL}}(q\|p)=\sum_i q_i\bigl(\log q_i-\log p_i\bigr)
$$

![image-20261206160739111](./assets/image-20261206160739111.png)

训练数据给出的 $q$ 固定，所以降低交叉熵，也就是在降低这部分 KL 散度。

#### 4. 困惑度 PPL-Perplexity

把一段文本里每个真实 token 的 NLL （负对数似然，用于衡量损失）取平均，再取指数，就是困惑度

假设给定前文「我想」，真实后续有两个 token，分别是 `吃饭` 和 `。`。

| 预测时给定的前文 | 真实的下一个 token | 模型给它的概率 | 这一 token 的 NLL          |
| ---------------- | ------------------ | -------------- | -------------------------- |
| `我想`           | `吃饭`             | $0.5$          | $-\ln 0.5\approx0.693$     |
| `我想吃饭`       | `。`               | $0.125$        | $-\ln 0.125\approx2.079$   |

整段的 NLL 是两步相加。算困惑度时，先除以 token 数得到平均 NLL，再取指数：

$$
\text{平均 NLL}=\frac{\ln 2+\ln 8}{2}=\ln 4, \qquad \text{困惑度}=e^{\ln 4}=4.
$$

困惑度为 4，可以直观理解为：模型在这段文本上的平均预测难度，相当于每一步都在 4 个等概率的候选里猜

#### 5. Top-k 和 Top-p 采样

模型输出分布之后，解码策略决定了如何选择token

还是用 `[66.5%, 24.5%, 9.0%]` 这组概率：

- **Greedy** 直接选概率最大的 `吃饭`。
- **Top-k** 按**候选数量**筛选。比如 $k=2$，就保留 `吃饭` 和 `睡觉`。
- **Top-p** 按**累计概率**筛选。比如阈值设成 `90%`，从高到低累加。`吃饭` 一项只有 `66.5%`，加上 `睡觉` 后达到 `91.0%`，于是保留这两个。

Top-k 和 Top-p 保留候选后，会把剩余概率重新归一化到和为 `1`，再从中抽出下一个 token

<a id="sec-3-6"></a>

### 3.6 微积分与反向传播

#### 1. Jacobian 和 Hessian

首先明确一个概念，在当前位置走同样长的一小步，沿负梯度走，损失降得最快

如果同一个模型一次处理输入 `2` 和 `3`，就有两个预测值 $(2w+b,\ 3w+b)$。**Jacobian 把「每个输出对每个参数的偏导」排成一张表**：

$$
J=
\begin{bmatrix}
2 & 1 \\
3 & 1
\end{bmatrix}
.
$$

行对应两个输出，列对应 $w,b$。比如左下角的 `3` 表示，第二个输出对 $w$ 的变化率是 `3`。

------

**梯度告诉你函数现在的斜率，Hessian 告诉你这些斜率本身会怎么变。** 「标量函数」指的是**输出只有一个数**，输入可以有多个。

换一个例子，设 $f(u,v)=u^2+uv+3v^2$。先分别对 $u$ 和 $v$ 求一次偏导，得到梯度：

$$
\nabla f=(2u+v,\ u+6v).
$$

现在把**这两个斜率**分别再对 $u$ 和 $v$ 求导，得到 Hessian：

$$
H=
\begin{bmatrix}
\frac{\partial(2u+v)}{\partial u} & \frac{\partial(2u+v)}{\partial v} \\[4pt]
\frac{\partial(u+6v)}{\partial u} & \frac{\partial(u+6v)}{\partial v}
\end{bmatrix}
=
\begin{bmatrix}
2 & 1 \\
1 & 6
\end{bmatrix}
.
$$

挑右上角的 `1` 来看。它回答的是**改变 $v$ 时，$u$ 方向的斜率怎么变**。比如固定 $u=1$，把 $v$ 从 `2` 调到 `2.1`，那么 $u$ 方向的斜率 $2u+v$ 就从 `4` 变成 `4.1`。输入 $v$ 增加 `0.1`，斜率也增加 `0.1`，变化率就是 `1`。这就是 Hessian 里一项二阶偏导的具体含义。

#### 2. 理解一下前向和反向，不同路径梯度相加的概念

##### ① 前向与反向计算

网站的例子是 $a=xy,\ b=a+x,\ L=b^2$。

- **前向算数值**。从已经知道的 $x,y$ 出发，依次算 $a,b,L$。例如 $x=1,\ y=2$，就得到 $a=2,\ b=3,\ L=9$。
- **反向算梯度**。从最后的损失 $L$ 往回算，问「$b$、$a$、$x$、$y$ 各动一点，最终的 $L$ 会怎么变？」第一步是 $\partial L/\partial b=2b$，因为 $L=b^2$。

##### ② 梯度相加

![image-20261206173514222](./assets/image-20261206173514222.png)

#### 3. 线性层的反向传播

把标量例子换成批量矩阵，就是 $Y=XW+b$。假设后面的计算已经传回了损失对 $Y$ 的梯度 $G$，这一层可以算出：

| 要算的梯度        | 怎么算                     | 用在哪                       |
| ----------------- | -------------------------- | ---------------------------- |
| 输入 $X$ 的梯度   | $GW^\top$                  | 继续传给前一层               |
| 权重 $W$ 的梯度   | $X^\top G$                 | 交给优化器更新权重           |
| 偏置 $b$ 的梯度   | 沿 batch 维把 $G$ 加起来   | 因为每条样本都用了同一个偏置 |

------

**沿 batch 维把 $G$ 加起来，就是把不同样本的梯度按列相加。** 每一行是一条样本，每一列对应一个输出特征。加完后，每个输出特征留下一个数，正好对应一个偏置。

沿用之前的输入 `2` 和 `3`。现在让同一个线性层对每条输入都输出 **3 个数**：

$$
X=
\begin{bmatrix}
2 \\
3
\end{bmatrix}
,\qquad W=
\begin{bmatrix}
4 & 1 & 2
\end{bmatrix}
,\qquad b=
\begin{bmatrix}
1 & 2 & 3
\end{bmatrix}
.
$$

算 $Y=XW+b$ 时，**两行都加同一个偏置 $b$**：

$$
Y=
\begin{bmatrix}
2\times4+1 & 2\times1+2 & 2\times2+3 \\
3\times4+1 & 3\times1+2 & 3\times2+3
\end{bmatrix}
=
\begin{bmatrix}
9 & 4 & 7 \\
13 & 5 & 9
\end{bmatrix}
.
$$

假设后面的计算已经传回了损失对 $Y$ 的梯度：

$$
G=\frac{\partial L}{\partial Y} =
\begin{bmatrix}
1 & 2 & 3 \\
4 & 5 & 6
\end{bmatrix}
.
$$

看第一列。第一个偏置 $b_1$ 同时加到了两条样本的第一个输出上。**$b_1$ 增加一点，这两个输出就各增加同样多**。第一条样本给 $b_1$ 的梯度贡献是 `1`，第二条是 `4`，所以 $b_1$ 的梯度就是 `5`。这和 6.5 一样，**同一个变量通过多条路径影响损失，各条路径的贡献要相加**。

三列分别这样算，就得到：

$$
\frac{\partial L}{\partial b} =
\begin{bmatrix}
1+4 & 2+5 & 3+6
\end{bmatrix}
=
\begin{bmatrix}
5 & 7 & 9
\end{bmatrix}
.
$$

**权重梯度** $X^\top G=[14,19,24]$ 交给优化器，**输入梯度** $GW^\top=[12,33]^\top$ 则可以继续传给上一层。

#### 4. Softmax + 交叉熵的简洁梯度

损失有很多的表达方式，这里介绍非常重要的交叉熵损失

**交叉熵损失 $L$ 对每个 logit $z_i$ 的梯度**。结果 $p_i-y_i$ 里的两项，分别来自 Softmax 的归一化和正确答案的标签。

设正确类别是第 $t$ 个，$z_i$ 是第 $i$ 个候选的 logit。Softmax 给正确类别的概率是：

$$
p_t=\frac{e^{z_t}}{\sum_j e^{z_j}}.
$$

因为标签是 one-hot，交叉熵只留下正确类别那一项。用「商的对数等于对数之差」展开：

$$
L=-\log p_t =-\log\frac{e^{z_t}}{\sum_j e^{z_j}} =\underbrace{-z_t}_{\text{只涉及正确类别}} +\underbrace{\log\sum_j e^{z_j}}_{\text{涉及所有类别}}.
$$

**第一项 $-z_t$**。如果你动的就是正确类别的分数 $z_t$，导数是 $-1$。如果你动的是其他类别的分数，这一项的导数是 $0$。用 one-hot 标签表示，正好是 $-y_i$。

**第二项 $\log\sum_j e^{z_j}$**。设 $S=\sum_j e^{z_j}$。只动 $z_i$ 时，$S$ 里面只有 $e^{z_i}$ 这一项会变。用链式法则：

$$
\frac{\partial\log S}{\partial z_i} =\frac{1}{S}\cdot e^{z_i} =\frac{e^{z_i}}{\sum_j e^{z_j}} =p_i.
$$

两项加起来，就得到 **$\displaystyle\frac{\partial L}{\partial z_i}=p_i-y_i$**。

这是深度学习最重要的简化之一，对正确类别，梯度是 py−1；对其他类别，梯度是pi。预测越错，推动 logits 修正的力度越大。

#### 5. 梯度检查（中心差分思想）

举个例子来说明一下梯度检查的方法

假设模型预测 $\hat y=2w$，正确答案是 `4`，损失是 $L=(\hat y-4)^2$。现在 $w=1$。

$$
\frac{dL}{dw} =\frac{dL}{d\hat y}\frac{d\hat y}{dw} =2(\hat y-4)\times2 =-8.
$$

反向传播说 $w=1$ 时梯度是 `−8`。可以固定 $b=0$，把 $w$ 向两边各拨 `0.01`，重算两次损失：

$$
\frac{L(1.01)-L(0.99)}{0.02} =\frac{3.9204-4.0804}{0.02} =-8.
$$

这叫**中心差分**。它用实际算出来的损失变化来估计斜率，再和反向传播的结果对照。写自己的算子时，这是一种检查反向公式有没有写错的方法。

<a id="sec-3-7"></a>

### 3.7 优化、梯度稳定性与归一化

#### 1. 全量梯度、SGD 和 mini batch

用同一组模型参数，分别算每条数据的损失，再求每条损失对这些参数的梯度。 每条数据的输入和正确答案不同，所以它们可能希望模型往不同方向调整。批次小，每步用的数据少，但梯度波动往往更大。批次大，梯度通常更稳定，也更容易让 GPU 并行处理多条数据，但要为更多中间结果留出显存。

| 方法                    | 做一次参数更新时，用多少条数据？                             |
| ----------------------- | ------------------------------------------------------------ |
| **全量梯度下降**        | 用全部 $N$ 条数据，取它们的平均梯度。                        |
| **SGD（最基本的形式）** | 随机用 1 条数据，用它的梯度更新。                            |
| **Mini-batch SGD**      | 每次取一小批 $B$ 条数据，取这批的平均梯度。平时说的 SGD 也常指这种做法。   |

#### 2. 动量

SGD 是 Stochastic Gradient Descent 的缩写，中文叫随机梯度下降

和前面的权力梯度或小批次梯度类比看，动量想解决的是如果某一批数据算出的梯度突然反向了，可以将这一步的梯度和过去几步积累下来的梯度做加权平均，再用这个均值更新参数，上一小节是指在同一步里面，对多条样本的梯度取平均，动量是指在多步之间，对每一步算出来的梯度做加权平均。

#### 3. Adam 的尺度自适应

模型里每个参数的梯度大小可能差很多，Adam 会根据每个参数自己的梯度历史调整步长，对于每个参数Adam会分别维护

- $m$ 是梯度的加权平均，保留正负号，用来判断参数往哪边调。
- $v$ 是梯度平方的加权平均，开根号后得到梯度的典型大小。比如 $+4$ 和 $-4$ 平均后是 $0$，但平方都是 $16$，所以 $v$ 仍然能记录到这两次梯度都不小。

更新规则是用 $m$ 除以 $\sqrt v$，再乘学习率。

#### 4. 梯度消失和爆炸

反向传播时，梯度每经过一层都要做一次乘法。层数一多，原本不大的缩小或放大，就会被反复累积，这就是为什么深层网络中，靠近输入的层有时很难训练

------

深入理解一下雅可比矩阵，Jacobian 矩阵（雅可比矩阵）就是一张偏导数表。 每一行对应一个输出，每一列对应一个输入。表里的一个格子回答的是：只动这一列的变量，固定其他变量，这一行的输出会以多快的速度变化

假设一层收到两个数 $(x_1,x_2)$，算出两个数 $(y_1,y_2)$。$x_1,x_2$ 各是一个**输入分量**，$y_1,y_2$ 各是一个**输出分量**。假设这一层的计算规则是：

$$
y_1=2x_1+x_2,\qquad y_2=3x_1+4x_2
$$

| 观察哪个输出？ | 只动 $x_1$   | 只动 $x_2$   |
| -------------- | ------------ | ------------ |
| $y_1$          | $2$          | $1$          |
| $y_2$          | $3$          | **$4$**      |

拿右下角的 $4$ 来看。它所在的列是 $x_2$，所以只动 $x_2$，固定 $x_1$。它所在的行是 $y_2$，所以观察 $y_2$。比如让 $x_2$ 增加 $0.1$，$y_2$ 就增加 $4\times0.1=0.4$。这个「输入动一点，输出跟着动多少」的比例，就是这里说的变化率。

- **竖着看一列**：只动一个输入，看看它分别怎样影响所有输出。
- **横着看一行**：盯住一个输出，看看各个输入分别怎样影响它。

上一例里，我们关心预测值怎样随 $w,b$ 变化，所以列写的是 $w,b$。7.4 里，我们关心梯度怎样传回上一层，所以**固定这一层的权重**，把这一层收到的 $x_1,x_2$ 写成列。

------

这也引出了后面两种做法：**梯度裁剪**限制已经过大的梯度，**残差连接**给梯度提供一条更直接的传播路径。

#### 5. 非常重要的残差连接

残差连接的标准形式：

$$
\mathbf{y}=\mathbf{x}+F(\mathbf{x})
$$

它对输入求导：

$$
\frac{\partial \mathbf{y}}{\partial \mathbf{x}} =
\mathbf{I}+\frac{\partial F}{\partial \mathbf{x}}
$$

关键是单位矩阵 $\mathbf{I}$：反向传播时梯度里始终有一项不依赖 $F$ 的雅可比，相当于给梯度提供了一条“恒等高速公路”，缓解深层网络的梯度消失/爆炸。但残差连接不绝对保证稳定，还要配合归一化、初始化、梯度裁剪等。它是连接“梯度消失/爆炸”和“归一化”的桥梁：**残差解决梯度能不能传回去，归一化解决传回去是否数值稳定**。

##### 举个例子说明这个问题

最典型的实例就是 **ResNet 的基本残差块**：输入 $\mathbf{x}$ 走两条路——一条直接短路到输出，另一条经过两层卷积/全连接得到 $F(\mathbf{x})$，最后逐元素相加：

$$
\mathbf{y}=\mathbf{x}+F(\mathbf{x})
$$

设输入是一个 2 维向量：

$$
\mathbf{x}=
\begin{bmatrix}
1 \\
2
\end{bmatrix}
$$

残差分支 $F$ 是一个小 MLP：

$$
F(\mathbf{x})=W_2\,\mathrm{ReLU}(W_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2
$$

取：

$$
W_1=I,\quad \mathbf{b}_1=
\begin{bmatrix}
-1 \\
-1
\end{bmatrix}
,\quad
W_2=
\begin{bmatrix}
0.5 & 0 \\
0 & 0.5
\end{bmatrix}
,\quad \mathbf{b}_2=\mathbf{0}
$$

先算隐藏层：

$$
W_1\mathbf{x}+\mathbf{b}_1=
\begin{bmatrix}
1 \\
2
\end{bmatrix}
+
\begin{bmatrix}
-1 \\
-1
\end{bmatrix}
=
\begin{bmatrix}
0 \\
1
\end{bmatrix}
$$

经过 ReLU：

$$
\mathrm{ReLU}\left(
\begin{bmatrix}
0 \\
1
\end{bmatrix}
\right) =
\begin{bmatrix}
0 \\
1
\end{bmatrix}
$$

再乘 $W_2$：

$$
F(\mathbf{x})=
\begin{bmatrix}
0.5 & 0 \\
0 & 0.5
\end{bmatrix}
\begin{bmatrix}
0 \\
1
\end{bmatrix}
=
\begin{bmatrix}
0 \\
0.5
\end{bmatrix}
$$

于是残差块输出：

$$
\mathbf{y}=\mathbf{x}+F(\mathbf{x}) =
\begin{bmatrix}
1 \\
2
\end{bmatrix}
+
\begin{bmatrix}
0 \\
0.5
\end{bmatrix}
=
\begin{bmatrix}
1 \\
2.5
\end{bmatrix}
$$

这里 $\mathbf{y}$ 的第一个元素直接保留了 $x_1=1$，第二个元素是 $x_2=2$ 加上修正量 $0.5$。

对 $\mathbf{y}=\mathbf{x}+F(\mathbf{x})$ 求导：

$$
\frac{\partial \mathbf{y}}{\partial \mathbf{x}} =
I+\frac{\partial F}{\partial \mathbf{x}}
$$

在这个例子里，$F_1=0.5\,\mathrm{ReLU}(x_1-1)$，$F_2=0.5\,\mathrm{ReLU}(x_2-1)$。在 $\mathbf{x}=[1,2]^T$ 附近：

$$
\frac{\partial F}{\partial \mathbf{x}} =
\begin{bmatrix}
0 & 0 \\
0 & 0.5
\end{bmatrix}
$$

所以：

$$
\frac{\partial \mathbf{y}}{\partial \mathbf{x}} =
\begin{bmatrix}
1 & 0 \\
0 & 1
\end{bmatrix}
+
\begin{bmatrix}
0 & 0 \\
0 & 0.5
\end{bmatrix}
=
\begin{bmatrix}
1 & 0 \\
0 & 1.5
\end{bmatrix}
$$

梯度里始终有单位矩阵 $I$ 这一项。即使 $F$ 的某一路梯度很小甚至为 0，$\mathbf{x}$ 仍有一条直接通路把梯度传回去。

#### 6. 初始化和方差传播

**有一个最基本的概念，我们需要让各层前向方差大致稳定，让输入方差和输出方差接近**

神经网络刚开始训练时，权重该初始化到多大。 权重的尺度会影响数据每经过一层后波动有多大。层数一多，每层的一点放大或缩小都可能累积起来，从简单直觉上想一想，输入项多了，每项的权重就要初始化的小一点，把权重的方差设在 $1/n$ 的量级，就能抵消求和带来的那个 $n$，让输出方差和输入方差接近。

**方差传播要看的事：数据通过一层后，波动有没有被明显放大或缩小**。Xavier 和 Kaiming 初始化都在控制这个尺度，让信号在多层网络里传得更稳定

#### 7. LayerNorm

怎么把一个 token 的隐藏特征调整到合适的尺度，这个操作叫 LayerNorm（层归一化）。它用这组特征自己的均值把数据移到 `0` 附近，再用标准差控制波动大小，首先要理解层归一化的操作

假设一个 token 的隐藏向量是 `[2, 6]`。LayerNorm 先做两步：

1. **减去均值**。均值是 `4`，减完得到 `[-2, 2]`。
2. **按标准差缩放**。方差是 $((-2)^2+2^2)/2=4$，所以标准差是 `2`，除完约得到 `[-1, 1]`。

这里的方差除以 `2`，因为当前有 **2 个特征**。这正是你在 4.8 问过的 LayerNorm 用 $n$ 作分母的情况。

完整公式还包括两个可学习参数：

$$
y_i=\gamma_i\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_i.
$$

$\epsilon$ 是一个很小的数，避免方差为 `0` 时除以 `0`。$\gamma_i$ 和 $\beta_i$ 分别让模型学习每个特征需要的缩放和平移。

##### 目的

**LayerNorm 的主要作用是，让下一层收到的输入尺度更稳定。** 这样，上一层输出的特征即使整体偏大、偏小，下一层也更容易在相近的数值范围里处理它们。

比如两个 token 的隐藏特征分别是 `[2, 4, 6]` 和 `[100, 110, 120]`。它们的整体大小差很多，但**相对各自均值的模式一样**：第一个偏低，第二个居中，第三个偏高。经过 LayerNorm 的标准化步骤以后，两组都约为 `[-1.22, 0, 1.22]`。这样，下一层可以在相近的尺度下处理这个特征模式。

**这对训练也有用。** 回想之前讲的线性层的反向传播，线性层的权重梯度是 $X^\top G$。在传回来的梯度 $G$ 相同的情况下，输入 $X$ 整体放大十倍，权重梯度也会放大十倍。让输入尺度更稳定，就能减少这类由输入幅度变化带来的梯度波动。

**所以，初始化和方差传播讲的是，初始化控制的是训练刚开始时的尺度，LayerNorm 则在每次前向时，根据当前 token 的特征重新调整尺度。**

#### 8. RMSNorm

RMSNorm均方根归一化，对一个 token 的隐藏向量，它先算出这组特征值整体有多大，再用这个数去除每个特征值，这样的话，即使输入整体放大了，传给下一层的数值也能保持相近的尺度

![image-20261207234714196](assets/image-20261207234714196.png)

假设一个 token 只有两个特征，组成向量 $x=[1,7]$。先把可学习的缩放系数都设为 $1$，为了手算方便，暂时忽略公式里的小量 $\epsilon$。

1. **算均方根。** 把两个数分别平方，取平均，再开根号，得到 $\sqrt{(1^2+7^2)/2}=\sqrt{25}=5$。
2. **用同一个数缩放每个特征。** 两个分量都除以 $5$，得到 $[0.2,\,1.4]$。

现在把输入整体放大十倍，变成 $[10,70]$。它的均方根也放大十倍，变成 $50$。两项除以 $50$，结果还是 **$[0.2,\,1.4]$**。这就是 RMSNorm 的作用：输入整体放大的倍数被约掉了，而第二个特征仍是第一个的 7 倍。完整公式会在根号内加上 $\epsilon$ 以避免除零，并让归一化后的每个特征再乘自己的可学习系数 $\gamma_i$。

#### 9. 梯度裁剪

如果某一步算出来的梯度特别大，怎样在交给优化器之前限制它的大小，同时保留它的方向

假设模型只有两个参数，这一步算出的梯度是 $g=[3,4]$。把它看成一个向量，它的长度就是 **L2 范数**：

$$
\|g\|_2=\sqrt{3^2+4^2}=5
$$

如果我们规定梯度长度最多为 $2$，就把**整个向量**缩小到原来的 $2/5$：

$$
[3,4]\times\frac25=[1.2,1.6]
$$

新梯度的长度恰好是 $2$，两个分量的比例仍是 $3:4$，所以方向保持一致。如果原来的长度已经小于等于 $2$，就直接使用原梯度。**阈值管的是整个梯度向量的长度**，这就是教程里「全局 L2 范数裁剪」的含义。

这节还有一个 AI Infra 要点。假设梯度分片存在两张 GPU 上，第一张只存 `3`，第二张只存 `4`。它们要先分别算出平方和 `9` 和 `16`，再跨卡求和得到 `25`。这样两张卡才能算出同一个全局长度 `5`，并对各自的梯度乘同一个系数 `2/5`。所以，梯度裁剪在分布式训练里也可能需要一次跨卡通信，因此看似简单的数学操作也会引入集合通信。

<a id="sec-3-8"></a>

### 3.8 数值计算和混合精度

#### 1. 浮点数只能精确表示一部分数值

需要明白不同类型的浮点数他的符号位、指数位、尾数字段分别代表什么

把浮点数想成**用二进制写的科学计数法**。对于 FP16 的正规数，公式是

$$
\text{数值}=(-1)^s\times\underbrace{(1.f_1f_2\ldots f_{10})_2}_{\text{significand，有效数}}\times 2^e
$$

举一个例子FP16怎么存-6.5

因为 $6.5=4+2+0.5$，所以它的二进制是 $110.1_2$。把小数点向左移两位，就得到科学计数法：

$$
-6.5=-1.101_2\times 2^2
$$

```
符号位    指数位    尾数字段
   1      10001     1010000000
```

- **符号位 `1`** 给出负号。
- **指数位 `10001`** 是十进制的 17，减去 15，得到实际指数 $2$。
- **尾数字段 `1010000000`** 补上 `1.`，得到有效数 $1.101_2=1+\tfrac12+\tfrac18=1.625$。

把三部分合起来就是 $-1.625\times 2^2=-6.5$。

#### 2. 浮点格式有两种不同的能力

动态范围决定它能覆盖多大、多小的数，精度决定它在某个数附近能分得多细。

举个例子来说明这个问题

从 `1024` 往上，FP16 能表示的下一个数是 `1025`，BF16 能表示的下一个数是 `1032`。所以同样存入 `1025`，FP16 能精确保存，BF16 按最接近值舍入后得到 `1024`。这就是在同一数量级上，FP16 的精度更高。

动态范围看的是能覆盖哪些数量级。例如 $131072=2^{17}$，它的二进制有效数就是 `1.0`，但它需要指数 $17$。BF16 可以精确表示它，而 FP16 的最大有限值是 `65504`，装不下这个数。这就是动态范围问题。往接近零的方向看，BF16 也能表示比 FP16 更小的非零数。

有些正数非常接近 0，小到用 FP16 存下来会变成 0，但用 BF16 还能保留这个非零值，假设要存的是 $2^{-30}$，大约是 `0.00000000093`：

- **用 FP16 存**，从 0 往右，第一个能表示的正数是 $2^{-24}$。你要存的 $2^{-30}$ 只有它的 $1/64$，离 0 更近，所以按最接近值舍入就得到 **0**。
- **用 BF16 存**，它能直接写成 $1.0\times 2^{-30}$，所以保存下来仍然是 **$2^{-30}$**。

这里说的「更小」，指的是**离 0 更近**。放到训练里，如果某个梯度恰好是 $2^{-30}$，用 FP16 存这次梯度会丢掉它，用 BF16 则能把它保留下来

#### 3. 舍入和机器精度

数学基础的 8.3 讲的是，浮点数只能表示有限的一些值，计算结果落在这些值之间时，就需要舍入。 这会影响小数运算，也可能让训练中很小的权重更新被舍掉。

可以先看 `1` 和它右边下一个可表示的数隔多远。在 FP16 里，这两个数是 `1` 和 `1.0009765625`。如果你想把权重从 `1` 更新到 `1.0001`，按最接近的 FP16 值舍入后，存回去的还是 `1`。梯度算出来了，但这一步的更新太小，存回权重时被舍掉了。

而且，数值的量级越大，附近可表示的浮点数通常也隔得越远。这就是混合精度训练常保留一份 **FP32 主权重**的原因。学习得到的小更新可以先累积在精度更高的权重上，再按需转换成低精度参与计算

#### 4. 非结合性和归约顺序

同一组数求和，换一种分组顺序，浮点结果可能不同，舍入会怎么影响总和，这就是浮点加法的非结合性

假设每次加法都用 FP16，要求和的数据是 `[4096, 1, 1, 1, 1]`。在 FP16 中，`4096` 右边下一个能表示的数是 `4100`。

- **把四个 `1` 依次加到 `4096` 上**。每次算 `4096 + 1` 都会舍入回 `4096`，最后得到 **`4096`**。
- **先把四个 `1` 加到一起**。小数先累积成 `4`，再算 `4096 + 4`，就能得到 **`4100`**。

GPU 求和时，通常会让不同线程或 block 先各自算部分和，再合并。改变线程数或分块方式，就可能改变哪些数先加、哪些数后加，工程上常用更高精度累加，比如用 FP32 累加 FP16 数据，来减少中间结果的舍入误差。比较两个实现时，也会用与数据精度相匹配的误差容限来判断结果是否足够接近。

#### 5. 溢出、下溢和非有限值

当我们在浮点运算时碰到了表示范围的边界时会发生什么，以及训练里的 `inf` 和 `NaN` 应该从哪一步查起

| 情况                  | 意思                                                         | 例子                                                         |
| --------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **溢出（overflow）**  | 结果的绝对值太大，超出了浮点格式能表示的范围。               | FP16 最大有限值是 `65504`。如果用 FP16 保存 $60000\times2$ 的结果，就会得到 `+inf`。   |
| **下溢（underflow）** | 结果的绝对值太小，接近 `0`，只能用精度更低的数表示，再小就会舍入成 `0`。 | $0.0001\times0.0001$ 大约是 $10^{-8}$，用 FP16 保存时会舍入成 `0`。     |
| **`NaN`**             | 运算产生了无定义的结果。                                     | 在浮点张量运算里，`0/0`、`inf - inf` 都会产生 `NaN`。        |

它们可以接着发生，比如在第 5 节的 Softmax 里，直接算很大的指数，某个 $e^{z_i}$ 可能先溢出成 `inf`。接下来归一化时，`inf / inf` 就变成了 `NaN`。最终虽然是在 loss 里看到 `NaN`，最早出问题的却是取指数的那一步。

**沿计算过程找第一个出现 `inf` 或 `NaN` 的中间结果**，而下溢更隐蔽，小梯度可能直接变成 `0`，表面上仍然是个正常数字。

#### 6. 灾难性消减

灾难性消减：两个很接近的数相减时，差值可能比这两个数原有的舍入误差还小。这节想让你记住的是，**数学上等价的公式，在浮点计算里可以有很不同的精度**，这也是实现 LayerNorm 这类需要算方差的算子时，要关心具体怎么计算的原因。

假设数据是 `[10000, 10002]`，均值是 `10001`。用「平方的平均减去平均的平方」来算方差：

$$
\operatorname{Var}(X) =\mathbb E[X^2]-\mathbb E[X]^2 =100\,020\,002-100\,020\,001 =1.
$$

**公式在数学上是对的。** 但用 FP32 分别保存这两个中间结果时，在这个量级，相邻浮点数的间隔是 `8`。这两个数都会被舍入成 `100020000`，再相减就得到 **`0`**。真正要找的差是 `1`，它被前面的舍入盖掉了。

#### 7. 条件数：输入误差会被放大多少

条件数是指一个问题对于输入误差有多敏感，有的问题的输入只变一点点，算出来的答案就会变很多，这就是病态问题

假设我们在解 $Ax=b$，其中：

$$
A=
\begin{bmatrix}
1 & 0 \\
0 & 0.001
\end{bmatrix}
.
$$

这个方程的第二行就是 $0.001x_2=b_2$，所以求解时要用 $b_2$ **除以 $0.001$**。

| 给定的 $b$    | 算出的 $x$   |
| ------------- | ------------ |
| $(1,0)$       | $(1,0)$      |
| $(1,0.001)$   | $(1,1)$      |

输入只变了 $0.001$，答案却变了 $1$。这个方向上的误差被放大了 1000 倍。接回你学过的 SVD，这个矩阵最大的奇异值是 `1`，最小的是 `0.001`，所以它的 2-范数条件数就是 $1/0.001=1000$。

灾难性消减的方差例子里，误差来自怎么算，可以换成更稳定的两遍法。条件数这里，即使两次方程都精确求解，答案也会因为输入本身变了一点而差很多。提高计算精度可以减少舍入误差，条件数描述的是这个问题本身的敏感程度。

#### 8. 混合精度训练的基本模式

**这一节讲的是混合精度训练：算量大的地方用低精度加速，容易受舍入误差影响的地方用更高精度。 同一个算子的输入、内部累加和输出，都可以用不同的精度。**

| 训练里的操作                 | 常见的精度安排                                               |
| ---------------------------- | ------------------------------------------------------------ |
| **大型矩阵乘法**             | 输入用 FP16 或 BF16，减少数据搬运，并利用 GPU 的 Tensor Core 加速。许多实现用 FP32 累加乘积，最后按需要选择输出类型。 |
| **归约、LayerNorm、Softmax** | 求和、均值、方差等中间计算常提升到 FP32，减少反复舍入带来的误差。 |
| **更新权重**                 | 一些实现保留 FP32 主权重或优化器状态，让很小的参数更新也能累积起来。 |

拿 8.4 的 `[4096, 1, 1, 1, 1]` 来看。**这些输入都能用 FP16 存储**。但如果每次相加都把中间结果存回 FP16，四个 `1` 会依次被舍掉，得到 `4096`。如果**输入还是 FP16，中间改用 FP32 累加**，就能得到 `4100`。最后即使转回 FP16，`4100` 也能保留下来。

这就是混合的具体意思。**存进来用什么精度、计算途中用什么精度、写出去用什么精度，可以分别决定。** 所以看一个算子的精度时，这三个地方要分别看。

#### 9. Loss Scaling 为什么有用

Loss Scaling（损失缩放），它主要用来防止 FP16 反向传播中的小梯度被舍入成 `0`。 做法是先把损失乘大一点，再做反向传播，最后把算出的梯度除回去。Loss Scaling 主要解决小梯度下溢，scale 过大反而会造成溢出。BF16 动态范围更大，通常不依赖 Loss Scaling，但仍可能因模型本身不稳定产生非有限值。

##### 为什么放大损失也能放大梯度？

假设原来的损失是 $L$，乘上常数 $S$ 后得到 $L'=SL$。求导时，这个常数会保留下来：

$$
\frac{\partial L'}{\partial w} =S\frac{\partial L}{\partial w}.
$$

比如某个权重的真实梯度约是 `0.00000001`，存成 FP16 时会舍入成 `0`。如果在反向传播**之前**把损失乘以 `16384`，反向算出的梯度就会放大到约 `0.00016384`，FP16 可以保留它。反向结束后，再用更高精度把梯度除以 `16384`，就能用接近原来的 `0.00000001` 更新权重。

##### 缩放倍数怎么选

**倍数太小，小梯度仍可能下溢。倍数太大，较大的梯度又可能溢出。** 所以实际训练常用**动态 Loss Scaling**。如果检测到梯度有 `inf` 或 `NaN`，就跳过这次参数更新，把倍数调小。连续多步都稳定，再尝试把倍数调大。

#### 10. 稳定算法通常也更适合融合

这一小节讲的是，一种更稳定的计算写法，有时也能让 GPU 少搬数据。 融合指的是把原本分开执行的几个步骤放进同一个 GPU kernel，让中间结果尽量留在片上，减少写回显存再读进来的开销。

你在 6.8 推导过，正确类别是 $y$ 时，交叉熵可以写成：

$$
L=(m-z_y)+\log\sum_j e^{z_j-m}, \qquad m=\max_j z_j.
$$

比如 logits 是 `[1002, 1001, 1000]`，正确答案是第一项。先减最大值，指数的输入就变成 `[0, -1, -2]`，所以能稳定地算出 $L=\log(1+e^{-1}+e^{-2})\approx0.408$。

这套写法同时解决了两件事：

- **数值更稳定**。指数的输入最大是 `0`，避开了直接算 $e^{1002}$ 带来的溢出。
- **显存搬运更少**。分开算时，可以先让 `log_softmax` 把所有候选的对数概率写出，再让 NLL 读取正确类别的那一项。融合后，kernel 可以直接用最大值、指数和、正确类别的分数算出损失，省掉整份中间张量的写回。

------

##### 为什么可以省显存呢，看一个 token 的前向计算

| 实现方式                      | GPU 要写出什么？                                             |
| ----------------------------- | ------------------------------------------------------------ |
| 分开执行 `log_softmax` 和 NLL | 第一个 kernel 写出整行词表的对数概率。第二个 kernel 再读取正确类别那一项，取负号得到损失。 |
| 融合交叉熵                    | 用全部 logits 算出最大值 $m$ 和指数和，取出正确类别的 $z_y$，直接算出损失。整行对数概率可以省去写回。     |

比如词表有 5 万个候选，中间对数概率用 FP32 存储。分开执行时，仅那一行中间结果就要写出 $50{,}000\times4=200{,}000$ 字节。融合后这笔中间写出可以省掉。所有 logits 仍然参与归一化，因为分母要考虑所有候选。节省来自中间结果的搬运，具体读几遍 logits 则取决于 GPU 实现。

融合交叉熵的前向**可以直接跳过生成整行对数概率**。GPU 仍会读取所有 logits，用它们算最大值 $m$ 和指数和 $S=\sum_j e^{z_j-m}$，再取出正确类别的分数 $z_y$。有了这三个量，就可以直接算 $L=(m-z_y)+\log S$，把损失写出去。

所以，片上暂存和传递的主要是**当前处理的数据块、部分和等统计量**，NLL 要用的正确类别的对数概率，可以从这些量直接得到。

<a id="sec-3-9"></a>

### 3.9 从数学公式到 GPU Kernel 的固定检查表

看到一个新算子时，按以下顺序拆解：

1. 输入、输出和中间量的 shape 是什么？
2. 哪些维度保留，哪些维度归约？
3. 能否分块？分块状态如何合并？
4. FLOPs 和理论最小访存量是多少？
5. 是否存在广播、转置或非连续 stride？
6. 哪些操作对精度敏感，需要高精度累加？
7. 是否会出现 exp 溢出、除零、消减或长归约误差？
8. 中间张量能否融合消除？
9. 边界 shape 和尾块如何处理？
10. 用什么参考实现、dtype 容差和极端输入验证？

这份检查表把抽象数学转换成可执行的 Infra 工作流。

<a id="sec-4"></a>

## 4. Transformer

<a id="sec-4-1"></a>

### 4.1 快速入门

<a id="sec-4-1-1"></a>

#### 1. 理解一下 Self-Attention

**Attention 就是让句子中的每个词去”关注”其他所有词，然后根据关注程度加权汇总信息，从而得到一个融合了上下文的”新含义”。**

在 Self-Attention 中，序列里的每个 token 都**同时**扮演这三种角色：它既是提问者（生成 Q），也是被查询的索引（生成 K），还是信息的提供者（生成 V）。通过 Q 和 K 的匹配来计算”注意力权重”，再用这些权重对 V 做加权求和，就完成了信息的聚合。

<a id="sec-4-1-2"></a>

#### 2. 从输入到输出的完整流程

用 `river bank`（河岸）做一次 **Self-Attention**。我们重点看第二个 token `bank`，它怎样把 `river` 的信息加进自己的输出向量。下面用手设的二维向量和权重，按教程 3.2 的六步算一遍。两个位置都可以关注彼此。

##### ① 把输入投影成 Q、K、V

假设两个 token 的输入向量分别是 `river = [1, 0]`、`bank = [1, 1]`。把它们按行堆成 $X$，再用同一组参数 $W_Q,W_K,W_V$ 处理两个 token：

$$
X=
\begin{bmatrix}
1 & 0 \\
1 & 1
\end{bmatrix}
,\qquad W_Q=
\begin{bmatrix}
1 & 0 \\
0 & 1
\end{bmatrix}
,\qquad W_K=
\begin{bmatrix}
1 & 1 \\
0 & -1
\end{bmatrix}
,\qquad W_V=
\begin{bmatrix}
2 & 0 \\
-2 & 1
\end{bmatrix}
.
$$

分别计算 $Q=XW_Q,\ K=XW_K,\ V=XW_V$，得到：

| token   | $Q$ 用于发起匹配   | $K$ 用于接受匹配   | $V$ 用于提供信息   |
| ------- | ------------------ | ------------------ | ------------------ |
| `river` | `[1, 0]`           | `[1, 1]`           | `[2, 0]`           |
| `bank`  | `[1, 1]`           | `[1, 0]`           | `[0, 1]`           |

比如 `bank` 的 $V$ 就是 $[1,1]W_V=[0,1]$。这里的三次投影，都是前面学过的矩阵乘法。

##### ② 用 Q 和 K 算匹配分数

拿 `bank` 的 $Q=[1,1]$ 和两个 token 的 $K$ 分别做点积：

- 对 `river` 的分数是 $[1,1]\cdot[1,1]=2$。
- 对自己的分数是 $[1,1]\cdot[1,0]=1$。

对两个 token 都这样算，就得到 $QK^\top=\begin{bmatrix}1&1\\2&1\end{bmatrix}$。**每一行表示「这个 token 要关注谁」**。第二行 `[2, 1]` 就是 `bank` 给 `river` 和自己打的分。

##### ③④ 缩放分数，再逐行做 Softmax

这里每个 $K$ 有两个分量，所以把分数除以 $\sqrt{2}$，再对**每一行**做 Softmax。`bank` 那一行的变化是：

$$
[2,1]\;\longrightarrow\;[2/\sqrt2,\ 1/\sqrt2] \;\xrightarrow{\mathrm{Softmax}}\;[0.670,\ 0.330].
$$

也就是说，在这次计算里，`bank` 给 `river` 约 **67%** 的注意力权重，给自己约 **33%**。

##### ⑤ 用权重汇总 V

分数决定拿多少，$V$ 决定拿到什么。`bank` 用刚算出的权重，把两个 $V$ 向量加权相加：

$$
0.670\underbrace{[2,0]}_{V_{\text{river}}} +0.330\underbrace{[0,1]}_{V_{\text{bank}}} \approx[1.34,\ 0.33].
$$

这一步就是 $AV$。`bank` 的新向量里，已经有了来自 `river` 的贡献。

##### ⑥ 做输出投影

最后乘上输出权重 $W_O=\begin{bmatrix}1&1\\0&1\end{bmatrix}$。它把每一行 $[a,b]$ 变成 $[a,a+b]$。因此 `bank` 的最终输出约为 **`[1.34, 1.67]`**，`river` 的最终输出是 **`[1, 1.5]`**。输出仍然是一行对应一个输入 token，可以交给模型的下一步计算。

##### 补充

###### ① 隐藏维度

隐藏维度就是模型内部用多少个数来表示一个 token。 上一个例子里，`bank` 经过注意力后得到 `[1.34, 1.67]`，这个向量有 2 个分量，所以例子的隐藏维度是 `2`。

整个输出矩阵的形状是 `(2, 2)`。**第一个 `2` 是有两个 token，第二个 `2` 是每个 token 用两个数表示。** 如果一个模型的隐藏维度设为 `4096`，那它每个 token 的隐藏向量就有 4096 个分量。「隐藏」说的是这些向量在模型的中间层之间传递，供下一步计算使用。

###### ② 什么是输出权重，这里的输出权重是哪里来的，为什么要乘以输出权重呢

$$
W_O=
\begin{bmatrix}
1 & 1 \\
0 & 1
\end{bmatrix}
$$

$W_O$ 是注意力层里的可训练参数，和你之前学过的线性层权重 $W$ 属于一类。 模型结构先确定它的形状，训练再学出里面每个数的值。

拿刚才的例子来说，注意力汇总后每个 token 有 2 个特征，模型也需要输出 2 个隐藏特征，所以 $W_O$ 是一个 $2\times2$ 的矩阵。例子里的具体数字是为了手算设定的。 实际训练时，先初始化 $W_O$，再通过反向传播算出损失对它的梯度，由优化器更新。推理时加载训练好的矩阵，这一层的所有 token 都用它来做输出投影。

$AV$ 负责从其他 token 汇总信息，$W_O$ 负责把汇总得到的特征重新组合。 $W_O$ 是模型训练学到的权重，每个 token 都用同一组权重做这一步。

沿用刚才的例子，`bank` 汇总 Value 后得到 `[1.34, 0.33]`。乘上我们设定的 $W_O$：

$$
[1.34,\ 0.33]
\begin{bmatrix}
1 & 1 \\
0 & 1
\end{bmatrix}
=[1.34,\ 1.34+0.33]=[1.34,\ 1.67].
$$

输入和输出都是 2 维，这次乘法的作用体现在**第二个输出特征用了前面两个特征的信息**。多头注意力也是这个思路。先把同一个 token 在各个头里的结果拼起来，再用 $W_O$ 把**不同头的特征组合起来**，映射回模型使用的隐藏维度。

###### ③ 输出矩阵里的每个数代表什么

| 对应的 token | 隐藏特征 1 | 隐藏特征 2 |
| ------------ | ---------- | ---------- |
| `river`      | 1.00       | 1.50       |
| `bank`       | 1.34       | 1.67       |

**行表示哪个 token，列表示它的哪个隐藏特征。** 比如 `1.67` 是 `bank` 在这次注意力计算后，**第 2 个隐藏特征的值**。在这个手算例子里，我们能追到它具体来自 `1.34 + 0.33`。在训练好的模型里，通常要把 `[1.34, 1.67]` **整行**看成 `bank` 在当前上下文里的表示，后续层会继续用这整组特征计算。

<a id="sec-4-1-3"></a>

#### 3. MHA，Multi-Head Attention，多头注意力机制

**白话解释：**一个头只能关注一种”关系模式”（比如语法依赖），多个头就能同时关注多种关系（语法、语义、位置关系等），就像多个人从不同角度看同一个问题，最后综合意见。

![image-20261210205836029](./assets/image-20261210205836029.png)

![image-20261210205758280](./assets/image-20261210205758280.png)

因此，一次大矩阵乘法 + 一次 reshape，就等价于 32 次独立投影，32 个 head 是从同一个输入 X 中学习到 32 个不同的表示子空间——而不是简单地把一个 Q 切成 32 段。

**关键点：**reshape 不是把一个统一的 Q简单切成 32 段，而是把32 个 head 并行投影后被 GEMM 合并存放在一起的结果重新拆开，数学上是 32 个独立投影，工程上合并成一次 GEMM——两者完全等价

------

![image-20261210210637324](./assets/image-20261210210637324.png)

**AI Infra 关联：**多头结构天然适合**张量并行（Tensor Parallelism）**。32 个头可以均匀分配到多张 GPU 上——比如 4 张卡各处理 8 个头，每张卡只需要 1/4 的 QKV 权重和计算量。这就是 Megatron-LM 张量并行的核心思想：沿着”头”的维度切分 Attention 模块。切分之后只需要一次 AllReduce 通信就能将各卡的部分结果汇总。

此外，Attention 头数的变种——**MQA（Multi-Query Attention）** 让所有头共享一组 KV、**GQA（Grouped-Query Attention）** 让若干头共享一组 KV——直接影响 KV Cache 的大小和张量并行的切分方式，是推理优化中的核心概念。

<a id="sec-4-1-4"></a>

#### 4. 前馈网络 FFN

FFN不涉及不同token之间的交互，对每个token已有的信息进行非线性的加工，同一层FFN中，所有的token使用完全相同的模型参数，但是各自独立计算

**核心：理解为什么要升维然后降维，为什么要加入激活函数，为什么要经过前馈神经网络FFN呢**

##### ① 升维

升维之后模型有了更多空间去构造不同的特征组合，配合激活函数可以表达更加复杂的关系。

##### ② 非线性激活函数

非线性激活函数带来了表达能力，模型可以根据输入的不同，产生不同的处理效果。

##### ③ FFN 占据了模型参数的大头

假设隐藏维度是 $d$，传统 FFN 的中间维度是 $4d$，忽略偏置。

Attention 有四个权重矩阵。

$$
W_Q,W_K,W_V,W_O
$$

标准多头注意力的参数量为

$$
4d^2
$$

FFN 有两个权重矩阵。

- $W_1$ 的形状是 $(d,4d)$
- $W_2$ 的形状是 $(4d,d)$

所以参数量为

$$
d\times4d+4d\times d=8d^2
$$

当 $d=4096$ 时：

| 模块      | 参数量     | 两者中的占比 |
| --------- | ---------- | ------------ |
| Attention | 约 6711 万 | 33.3%        |
| FFN       | 约 1.34 亿 | 66.7%        |

在这种配置下，**FFN 的参数量约为 Attention 的两倍**，这也是 AI Infra 中非常重视 FFN 矩阵乘法优化的原因之一。

##### ④ 常见的激活函数，ReLU，GELU，SwiGLU，具体此处不展开了

$$
\operatorname{FFN}_{SwiGLU}(X)= \big( \operatorname{SiLU}(XW_{gate}) \odot (XW_{up}) \big)W_{down}
$$

其中

- $W_{gate}$ 是门控权重矩阵，负责计算如何调节特征。
- $W_{up}$ 是升维权重矩阵，负责提取特征。
- $W_{down}$ 是降维权重矩阵，负责将结果映射回原来的隐藏维度。
- $\odot$ 表示逐元素相乘。

**GELU 根据特征自身的数值决定如何缩放它，而 SwiGLU 可以根据整个输入向量计算出门控系数，再用这些系数调节另一组特征。**

------

SwiGLU 稍微复杂一些，严格来说，SwiGLU 是一种带门控机制的网络结构，其中使用了一个叫作 **SiLU（也叫 Swish**，取参数为 1）的激活函数。

Sigmoid 的公式为

$$
\sigma(x)=\frac{1}{1+e^{-x}}
$$

它可以将任意实数映射到 $0$ 和 $1$ 之间。

例如

$$
\sigma(1)=\frac{1}{1+e^{-1}}\approx0.7311
$$

$$
\sigma(-1)=\frac{1}{1+e^1}\approx0.2689
$$

接着

$$
\operatorname{SiLU}(x)=x\cdot\sigma(x)
$$

你会发现，它和 GELU 的公式非常相似。

$$
\operatorname{GELU}(x)=x\cdot\Phi(x)
$$

$$
\operatorname{SiLU}(x)=x\cdot\sigma(x)
$$

两者使用的系数计算函数不同。

------

假设某个 token 的输入向量为

$$
X=[1,2]
$$

为了方便计算，这里暂时让中间维度和输入维度都等于 2，并人为设定三个权重矩阵。

假设

$$
W_{gate}=
\begin{bmatrix}
-1 & 1 \\
1 & -1
\end{bmatrix}
$$

计算

$$
XW_{gate} = [1,2]
\begin{bmatrix}
-1 & 1 \\
1 & -1
\end{bmatrix}
=[1,-1]
$$

接下来经过 SiLU 激活函数。

$$
\operatorname{SiLU}([1,-1])
$$

$$
=[1\times0.7311,-1\times0.2689]
$$

$$
=[0.7311,-0.2689]
$$

这就是**门控向量**。

假设

$$
W_{up}=
\begin{bmatrix}
0 & 1 \\
1 & 1
\end{bmatrix}
$$

计算

$$
XW_{up} = [1,2]
\begin{bmatrix}
0 & 1 \\
1 & 1
\end{bmatrix}
=[2,3]
$$

这就是**特征向量**。

门控向量与特征向量逐元素相乘，这是 SwiGLU 最核心的一步。

$$
[0.7311,-0.2689]\odot[2,3]
$$

$$
=[0.7311\times2,-0.2689\times3]
$$

$$
\approx[1.462,-0.807]
$$

| 特征       | 原始特征值 | 门控系数 | 加工后的特征值 |
| ---------- | ---------- | -------- | -------------- |
| 第一个特征 | 2          | 0.7311   | 1.462          |
| 第二个特征 | 3          | -0.2689  | -0.807         |

这就是所谓的**门控机制（Gating）**。

模型通过一个额外的计算分支，根据当前输入动态决定如何调节各个特征。

需要注意的是，SiLU 输出的门控系数可以是负数，也可以大于 1，因此它可以削弱、放大甚至改变特征的符号。

假设

$$
W_{down}=
\begin{bmatrix}
1 & 1 \\
0 & 1
\end{bmatrix}
$$

计算

$$
Y= [1.462,-0.807]
\begin{bmatrix}
1 & 1 \\
0 & 1
\end{bmatrix}
$$

$$
\boxed{Y\approx[1.462,0.655]}
$$

至此，完成了一次完整的 SwiGLU FFN 计算。

| 对比项             | ReLU             | GELU                 | SwiGLU                                           |
| ------------------ | ---------------- | -------------------- | ------------------------------------------------ |
| 核心计算           | $\max(0,x)$      | $x\Phi(x)$           | $\operatorname{SiLU}(XW_{gate})\odot(XW_{up})$   |
| 处理方式           | 负数置零         | 根据自身大小平滑缩放 | 额外学习一组门控参数来调节特征                   |
| FFN 权重矩阵数量   | 2 个             | 2 个                 | 3 个                                             |
| 是否有独立门控分支 | 否               | 否                   | 是                                               |
| 典型应用           | 原始 Transformer | BERT、GPT-2          | LLaMA、Mistral                                   |

<a id="sec-4-1-5"></a>

#### 5. 位置编码

##### ① 位置编码的作用

Transformer 是怎么知道一个 token 在句子中的位置，以及不同 token 之间的先后顺序的，位置编码就回答的是这个问题

##### ② 原始的 Transformer 论文中位置编码的实现方式

$$
X=\operatorname{Embedding}(token)+PE(pos)
$$

$$
PE(pos,2i)= \sin\left(\frac{pos}{10000^{2i/d}}\right)
$$

$$
PE(pos,2i+1)= \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

其中 $PE$ 就是位置编码，d是模型的隐藏维度，i是维度索引，位置编码的作用，让模型的输入向量同时携带内容信息和位置信息

那为什么要用正弦和余弦呢，每个维度对应一个不同”频率”的时钟。低频维度变化缓慢（用来区分远距离位置），高频维度变化快速（用来区分近距离位置）。这就像用”年-月-日-时-分-秒”来编码时间——“年”变化最慢但能区分大时间跨度，“秒”变化最快但只能区分小时间跨度。所有维度组合起来，每个位置就有了唯一的”时间戳”

##### ③ RoPE，旋转位置编码，当前大模型的主流选择

核心：和原始的位置编码最大的区别就是位置编码的加入时机，原始transformer中位置编码是直接加到输入的embedding上的，但是RoPE是在计算完Q, K, V之后根据位置旋转Q和K，将位置信息融入注意力分数的计算中

RoPE的核心思想是**既然改变向量的方向可以改变点积，那么我们就可以通过位置控制旋转角度，进而影响 Attention 的匹配分数**

此外，RoPE还有一个关键性质，**旋转后的 Q 和 K 做内积时，结果只依赖于两个 token 的相对位置差**，而不是绝对位置。

------

##### 补充，什么是特征维度和隐藏维度呢，同时来看一个 RoPE 的计算实例

特征维度就是之前讲过的隐藏维度，进入多头注意力后，每个头还会有自己的特征维度，每个 token 使用多少个数来表示，也叫特征维度

网站中的公式为

$$
\theta_i=\frac{1}{10000^{2i/d}}
$$

$$
\text{旋转角度}=pos\times\theta_i
$$

这里先搞清楚三个概念。

| 符号         | 含义                                                    |
| ------------ | ------------------------------------------------------- |
| $d$          | 参与 RoPE 旋转的向量维度                                |
| $i$          | 第几组二维特征，从 0 开始                               |
| $\theta_i$   | 第 $i$ 组特征每前进一个位置需要旋转的角度，单位为弧度   |

注意，$i$ 是特征分组的编号，$pos$ 是 token 的位置编号，两者是不同的概念，$i$ 是一对一对的两个一组

<a id="sec-4-1-6"></a>

#### 6. LayerNorm 与残差连接

##### ① 残差连接的重要性

保留原始信息，让模型学习增量 + 缓解梯度消失问题（需要注意残差连接能够缓解梯度消失，但无法保证梯度永远不会消失或爆炸）

##### ② LayerNorm 层归一化的重要性

将每个 token 的特征调整到相对稳定的数值尺度，降低后续计算对输入尺度变化的敏感程度

LayerNorm 实际上包含两个阶段。

1. 通过均值和方差进行标准化，稳定数值尺度。
2. 通过可学习参数进行缩放和平移，让模型自己学习合适的特征分布。

这里的 $\gamma$ 和 $\beta$ 也和之前的 $W_Q\text{、}W_K\text{、}W_V$ 一样，都是通过反向传播和优化器更新的模型参数，模型在训练过程中发现，对于当前这个层，另一种尺度和偏移更有利于降低损失，那么它就可以通过学习 $\gamma$ 和 $\beta$ 来调整，同一层中的所有 token 共享这两组参数

##### ③ LayerNorm 层归一化究竟应该放在哪个位置，Pre-Norm 和 Post-Norm

当前主流大模型都采用Pre-Norm，原始的transformer采用的是Post-Norm，二者根本差别在于**残差的路径是否经过层归一化**

$$
H=X+Attention(LayerNorm_1(X))
$$

$$
Y=H+FFN(LayerNorm_2(H))
$$

特别注意，残差分支保存的是**未经归一化的原始输入**。

------

##### 引申：算子融合

假设需要执行以下两个操作。

$$
Z=X+Y
$$

$$
H=LayerNorm(Z)
$$

如果使用两个独立的 GPU Kernel，可以简化理解为

```
Kernel 1：残差连接
读取 X、Y
计算 X + Y
将 Z 写入显存

Kernel 2：LayerNorm
从显存读取 Z
计算均值、方差、归一化
将 H 写入显存
```

如果将两个算子融合，在合适的实现条件下，就可以得到

```
融合 Kernel
读取 X、Y
计算 X + Y
将中间结果暂存在片上
计算均值、方差、归一化
将 H 写入显存
```

这样就有机会减少中间结果 Z 的显存读写，同时减少一次 Kernel 启动。如果后续还需要使用 Z，则仍然需要保留相应的输出。这就是网站最后提到的 **Residual Add + LayerNorm 算子融合**。

<a id="sec-4-1-7"></a>

#### 7. 详解 Transformer Decoder Block

<a id="sec-4-1-7-1"></a>

##### ① 数据流图解

![image-20261212160322873](./assets/image-20261212160322873.png)

在一个Decoder Block内部究竟做了哪些计算呢，上图是一个当前大模型主流的Pre-Norm + Decoder-only架构

假设我们使用的是 LLaMA-2-7B 模型，它的整体结构可以简化为如下所示，LLaMA-2-7B 内部有 32 个 Decoder Block，每个 Block 的结构基本相同，但是拥有各自独立的训练参数。

```
输入文本：猫追狗
        ↓
     Tokenizer
        ↓
   Token Embedding
        ↓
┌─────────────────────┐
│  Decoder Block 1    │
└─────────────────────┘
        ↓
┌─────────────────────┐
│  Decoder Block 2    │
└─────────────────────┘
        ↓
       ...
        ↓
┌─────────────────────┐
│  Decoder Block 32   │
└─────────────────────┘
        ↓
    最终 RMSNorm
        ↓
      LM Head
        ↓
      Logits
        ↓
      Softmax
        ↓
   下一个 token 的概率分布v
```

<a id="sec-4-1-7-2"></a>

##### ② 因果掩码 Causal Mask ➡ Masked Self-Attention

因果掩码的作用就是希望每个token只能关注自己和自己之前的token

| 当前 token | 猫   | 追   | 狗   |
| ---------- | ---- | ---- | ---- |
| 猫         | ✅    | ❌    | ❌    |
| 追         | ✅    | ✅    | ❌    |
| 狗         | ✅    | ✅    | ✅    |

之前的 Attention 公式为

$$
A=\operatorname{Softmax} \left(\frac{QK^T}{\sqrt{d_k}}\right)
$$

加入因果掩码之后

$$
A=\operatorname{Softmax} \left(\frac{QK^T}{\sqrt{d_k}}+M\right)
$$

其中 $M$ 就是掩码矩阵。

$$
M=
\begin{bmatrix}
0 & -\infty & -\infty \\
0 & 0 & -\infty \\
0 & 0 & 0
\end{bmatrix}
$$

为什么要加负无穷呢？

还记得 Softmax 的计算公式吗？

$$
Softmax(x_i)=\frac{e^{x_i}}{\sum_j e^{x_j}}
$$

因为

$$
e^{-\infty}=0
$$

所以被掩码遮挡的位置，经过 Softmax 之后，注意力权重就会变成 0。

这也解释了为什么训练时，可以将整句话并行送入 GPU 计算，同时保证模型无法获取未来 token 的信息。

<a id="sec-4-1-7-3"></a>

##### ③ Decoder-only Block 的例子

最核心的公式就是这两个

$$
H=X+Attention(LayerNorm_1(X))
$$

$$
Y=H+FFN(LayerNorm_2(H))
$$

我们继续使用「猫追狗」的例子。这一次，我们从输入矩阵一直计算到整个 Block 的最终输出。

为了方便手算，采用以下配置。

| 参数                   | 取值 |
| ---------------------- | ---- |
| token 数量 $N$         | 3    |
| 隐藏维度 $d_{model}$   | 2    |
| 注意力头数             | 1    |
| 每个头的维度 $d_k$     | 2    |
| FFN 中间维度           | 3    |

Attention 的权重矩阵沿用之前的例子，FFN 的权重为本次演示设定。由于这次采用 Pre-Norm 并加入了因果掩码，计算结果会与之前有所不同。

###### 第一步：输入矩阵 X

$$
X=
\begin{bmatrix}
1 & 0 \\
1 & 1 \\
0 & 1
\end{bmatrix}
$$

```
猫 → [1,0]
追 → [1,1]
狗 → [0,1]
```

shape 为 `(3,2)`。

###### 第二步：第一次 RMSNorm

RMSNorm 是我们上一节学习的 LayerNorm 的一种相关变体。

它的公式为

$$
RMSNorm(x)= \gamma\odot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon}}
$$

与 LayerNorm 相比，它省略了减去均值的操作，直接使用均方根进行缩放。

为了方便计算，假设 $\gamma=[1,1]$，并忽略非常小的 $\epsilon$。

以「猫」为例。

$$
x=[1,0]
$$

计算均方根。

$$
RMS=\sqrt{\frac{1^2+0^2}{2}} =\sqrt{0.5} \approx0.7071
$$

进行归一化。

$$
\frac{[1,0]}{0.7071} \approx[1.4142,0]
$$

对三个 token 分别计算，得到

$$
U=RMSNorm(X)
$$

$$
U\approx
\begin{bmatrix}
1.4142 & 0 \\
1 & 1 \\
0 & 1.4142
\end{bmatrix}
$$

shape 仍然为 `(3,2)`。

注意，原始的 $X$ 仍然保留着，后面残差连接需要使用。

###### 第三步：计算 Masked Self-Attention

**① 计算 Q、K、V**

沿用之前的权重。

$$
W_Q=
\begin{bmatrix}
0 & 1 \\
1 & -1
\end{bmatrix}
\qquad W_K=
\begin{bmatrix}
0 & 1 \\
1 & 0
\end{bmatrix}
$$

$$
W_V=
\begin{bmatrix}
1 & 0 \\
0 & 1
\end{bmatrix}
$$

分别计算

$$
Q=UW_Q,\quad K=UW_K,\quad V=UW_V
$$

得到

| token | Q                  | K            | V            |
| ----- | ------------------ | ------------ | ------------ |
| 猫    | `[0,1.4142]`       | `[0,1.4142]` | `[1.4142,0]` |
| 追    | `[1,0]`            | `[1,1]`      | `[1,1]`      |
| 狗    | `[1.4142,-1.4142]` | `[1.4142,0]` | `[0,1.4142]` |

**② 对 Q、K 进行 RoPE 旋转**

和之前一样，特征维度为 2，因此只有一组特征。

$$
\theta_0=1
$$

三个 token 分别旋转 0、1、2 弧度。

得到

$$
Q'\approx
\begin{bmatrix}
0 & 1.4142 \\
0.5403 & 0.8415 \\
0.6974 & 1.8745
\end{bmatrix}
$$

$$
K'\approx
\begin{bmatrix}
0 & 1.4142 \\
-0.3012 & 1.3818 \\
-0.5885 & 1.2859
\end{bmatrix}
$$

V 保持不变。

**③ 计算匹配分数并进行缩放**

$$
S=\frac{Q'(K')^T}{\sqrt2}
$$

得到

$$
S\approx
\begin{bmatrix}
1.4142 & 1.3818 & 1.2859 \\
0.8415 & 0.7071 & 0.5403 \\
1.8745 & 1.6829 & 1.4142
\end{bmatrix}
$$

shape 从 `(3,2)` 变成了 `(3,3)`。

**④ 添加因果掩码**

$$
S'=S+M
$$

$$
=
\begin{bmatrix}
1.4142 & 1.3818 & 1.2859 \\
0.8415 & 0.7071 & 0.5403 \\
1.8745 & 1.6829 & 1.4142
\end{bmatrix}
+
\begin{bmatrix}
0 & -\infty & -\infty \\
0 & 0 & -\infty \\
0 & 0 & 0
\end{bmatrix}
$$

得到

$$
S'\approx
\begin{bmatrix}
1.4142 & -\infty & -\infty \\
0.8415 & 0.7071 & -\infty \\
1.8745 & 1.6829 & 1.4142
\end{bmatrix}
$$

**⑤ 进行 Softmax**

以「追」这一行为例。

$$
Softmax([0.8415,0.7071,-\infty])
$$

分别计算指数。

$$
\approx[2.3198,2.0281,0]
$$

归一化后得到

$$
[0.5335,0.4665,0]
$$

对所有行进行相同的计算，得到最终的注意力权重矩阵。

$$
A\approx
\begin{bmatrix}
1 & 0 & 0 \\
0.5335 & 0.4665 & 0 \\
0.4070 & 0.3361 & 0.2569
\end{bmatrix}
$$

| token | 关注猫 | 关注追 | 关注狗 |
| ----- | ------ | ------ | ------ |
| 猫    | 100%   | 0%     | 0%     |
| 追    | 53.35% | 46.65% | 0%     |
| 狗    | 40.70% | 33.61% | 25.69% |

现在，「追」已经完全无法获取「狗」的信息了。

**⑥ 加权求和**

$$
Z=AV
$$

$$
\approx
\begin{bmatrix}
1 & 0 & 0 \\
0.5335 & 0.4665 & 0 \\
0.4070 & 0.3361 & 0.2569
\end{bmatrix}
\begin{bmatrix}
1.4142 & 0 \\
1 & 1 \\
0 & 1.4142
\end{bmatrix}
$$

得到

$$
Z\approx
\begin{bmatrix}
1.4142 & 0 \\
1.2210 & 0.4665 \\
0.9117 & 0.6994
\end{bmatrix}
$$

**⑦ 输出投影**

继续沿用上次的输出权重矩阵。

$$
W_O=
\begin{bmatrix}
1 & 1 \\
0 & 1
\end{bmatrix}
$$

计算

$$
O=ZW_O
$$

$$
O\approx
\begin{bmatrix}
1.4142 & 1.4142 \\
1.2210 & 1.6875 \\
0.9117 & 1.6111
\end{bmatrix}
$$

至此，Attention 部分全部计算完成。

###### 第四步：第一次残差连接

还记得我们最开始保存的原始输入 $X$ 吗？

现在将它和 Attention 的输出相加。

$$
H=X+O
$$

$$
\approx
\begin{bmatrix}
1 & 0 \\
1 & 1 \\
0 & 1
\end{bmatrix}
+
\begin{bmatrix}
1.4142 & 1.4142 \\
1.2210 & 1.6875 \\
0.9117 & 1.6111
\end{bmatrix}
$$

得到

$$
\boxed{ H\approx
\begin{bmatrix}
2.4142 & 1.4142 \\
2.2210 & 2.6875 \\
0.9117 & 2.6111
\end{bmatrix}
}
$$

到这里，我们已经完成了整个 Decoder Block 的前半部分。

###### 第五步：第二次 RMSNorm

对刚才的 $H$ 再进行一次 RMSNorm。

$$
T=RMSNorm(H)
$$

以「追」为例。

$$
RMS= \sqrt{\frac{2.2210^2+2.6875^2}{2}} \approx2.4653
$$

$$
T_{\text{追}}= \frac{[2.2210,2.6875]}{2.4653}
$$

$$
\approx[0.9009,1.0901]
$$

对所有 token 计算后得到

$$
T\approx
\begin{bmatrix}
1.2203 & 0.7148 \\
0.9009 & 1.0901 \\
0.4662 & 1.3352
\end{bmatrix}
$$

接下来就正式进入 FFN 了。

###### 第六步：FFN（SwiGLU）

还记得第四节学习的 SwiGLU 公式吗？

$$
FFN(T)= \left( SiLU(TW_{gate})\odot(TW_{up}) \right)W_{down}
$$

为了方便演示，我们将特征维度从 2 维升到 3 维，最后再降回 2 维。

假设权重矩阵为

$$
W_{gate}=
\begin{bmatrix}
1 & 0 & 1 \\
0 & 1 & -1
\end{bmatrix}
$$

$$
W_{up}=
\begin{bmatrix}
1 & 0 & 1 \\
0 & 1 & 1
\end{bmatrix}
$$

$$
W_{down}=
\begin{bmatrix}
1 & 0 \\
0 & 1 \\
1 & 1
\end{bmatrix}
$$

我们单独拿「追」这一行进行完整计算。

$$
T_{\text{追}}=[0.9009,1.0901]
$$

**① Gate 分支**

$$
Gate=T_{\text{追}}W_{gate}
$$

$$
\approx[0.9009,1.0901,-0.1892]
$$

经过 SiLU 激活函数

$$
SiLU(x)=\frac{x}{1+e^{-x}}
$$

得到

$$
SiLU(Gate)\approx[0.6407,0.8159,-0.0857]
$$

**② Up 分支**

$$
Up=T_{\text{追}}W_{up}
$$

$$
\approx[0.9009,1.0901,1.9910]
$$

**③ 两个分支逐元素相乘**

$$
Mid=SiLU(Gate)\odot Up
$$

$$
\approx[0.5772,0.8894,-0.1706]
$$

**④ Down 投影降维**

$$
Down=Mid\cdot W_{down}
$$

$$
\approx [0.5772,0.8894,-0.1706]
\begin{bmatrix}
1 & 0 \\
0 & 1 \\
1 & 1
\end{bmatrix}
$$

$$
\approx[0.4066,0.7188]
$$

这就是「追」经过 FFN 后的输出结果。

另外两个 token 也是同样的计算方式，最终得到

$$
FFN(T)\approx
\begin{bmatrix}
1.7598 & 0.9532 \\
0.4066 & 0.7188 \\
-0.3290 & 0.9488
\end{bmatrix}
$$

###### 第七步：第二次残差连接

这里有一个非常值得注意的地方。

**第二次残差连接需要加回的，是第一次残差连接之后得到的 $H$。**

$$
Y=H+FFN(T)
$$

$$
\approx
\begin{bmatrix}
2.4142 & 1.4142 \\
2.2210 & 2.6875 \\
0.9117 & 2.6111
\end{bmatrix}
+
\begin{bmatrix}
1.7598 & 0.9532 \\
0.4066 & 0.7188 \\
-0.3290 & 0.9488
\end{bmatrix}
$$

得到整个 Decoder Block 的最终输出。

$$
\boxed{ Y\approx
\begin{bmatrix}
4.1740 & 2.3674 \\
2.6276 & 3.4062 \\
0.5828 & 3.5599
\end{bmatrix}
}
$$

以上中间结果均进行了四舍五入，最终结果使用未舍入的数值进行计算。

------

###### 第八步：回顾整个计算过程

| 计算阶段       | 猫                | 追                | 狗                 |
| -------------- | ----------------- | ----------------- | ------------------ |
| 原始输入 X     | `[1,0]`           | `[1,1]`           | `[0,1]`            |
| 第一次 RMSNorm | `[1.4142,0]`      | `[1,1]`           | `[0,1.4142]`       |
| Attention 输出 | `[1.4142,1.4142]` | `[1.2210,1.6875]` | `[0.9117,1.6111]`  |
| 第一次残差连接 | `[2.4142,1.4142]` | `[2.2210,2.6875]` | `[0.9117,2.6111]`  |
| 第二次 RMSNorm | `[1.2203,0.7148]` | `[0.9009,1.0901]` | `[0.4662,1.3352]`  |
| FFN 输出       | `[1.7598,0.9532]` | `[0.4066,0.7188]` | `[-0.3290,0.9488]` |
| 第二次残差连接 | `[4.1740,2.3674]` | `[2.6276,3.4062]` | `[0.5828,3.5599]`  |

可以看到，最开始输入的是一个 `(3,2)` 的矩阵，最终输出的也是一个 `(3,2)` 的矩阵。

这个输出矩阵可以直接作为下一个 Decoder Block 的输入。

<a id="sec-4-1-7-4"></a>

##### ④ 对于一个 LLaMA-2-7B 而言，模型的参数究竟哪里来呢

我们常说的B指的是Billion也就是十亿，对于7B的模型来说，也就是70亿个模型参数，这些参数从哪里来呢

你必须要知道模型参数量从而初步估算它需要多少显存

我们就以这个7B的模型为例，假如采用FP16进行存储权重，每个参数2Bytes，那么光模型权重就需要

$$
6.738\times10^9\times2
$$

$$
\approx13.48\ GB
$$

如果进行混合精度训练，使用网站中介绍的 Adam 配置，那么还需要存储梯度、FP32 主权重和优化器状态。

| 内容          | 每个参数占用 | 总显存           |
| ------------- | ------------ | ---------------- |
| FP16 模型权重 | 2 Bytes      | 13.48 GB         |
| FP16 梯度     | 2 Bytes      | 13.48 GB         |
| FP32 主权重   | 4 Bytes      | 26.95 GB         |
| Adam 一阶动量 | 4 Bytes      | 26.95 GB         |
| Adam 二阶动量 | 4 Bytes      | 26.95 GB         |
| **总计**      | **16 Bytes** | **约 107.81 GB** |

这还没有计算训练过程中需要保存的激活值等额外显存开销。

所以，学习 Transformer 的结构和张量维度，对于后续理解显存优化、算子优化和推理性能分析都非常重要。

<a id="sec-4-1-8"></a>

#### 8. 从 Transformer 到 LLM：自回归生成

前面我们已经学习了单个 Block 如何计算，那么 LLM 怎么利用这些计算结果一步步生成回答呢？终于开始接触推理（inference）的学习了。

<a id="sec-4-1-8-1"></a>

##### ① 自回归生成

**自回归（Autoregressive）生成：模型每生成一个新的 token，就将这个 token 添加到已有的输入序列中，然后继续预测下一个 token。**

用我们之前在数学基础中学习的概率链式法则来表示，就是

$$
P(x_1,x_2,\ldots,x_n) = \prod_{i=1}^{n}P(x_i\mid x_1,\ldots,x_{i-1})
$$

例如

$$
P(\text{猫},\text{追},\text{狗}) = P(\text{猫})\times P(\text{追}\mid\text{猫})\times P(\text{狗}\mid\text{猫},\text{追})
$$

这里的「已有内容」既包括用户输入的提示词（prompt），也包括模型刚刚生成的内容。例如输入「人工智能的」，若分词器把「核」和「心」分成两个 token，模型先根据「人工智能的」预测「核」，再根据「人工智能的核」预测「心」。一个 token 也可以包含多个字。

生成时每轮选出一个 token，直到选出结束符 `<EOS>`、达到长度上限或满足其他停止条件。

<a id="sec-4-1-8-2"></a>

##### ② LM Head，语言模型输出头，Decoder Block 的输出是怎么变成文字的

最后一个 Decoder Block 输出的仍然是隐藏特征。模型怎样用这些特征选出下一个 token 呢？

这里引入了 LM Head（语言模型输出头）。以 32 层的 LLaMA-2-7B 为例，生成流程如下。

```
输入文本
   ↓
Tokenizer
   ↓
Embedding
   ↓
Decoder Block 1
   ↓
Decoder Block 2
   ↓
  ...
   ↓
Decoder Block 32
   ↓
最终 RMSNorm
   ↓
LM Head
   ↓
Logits
   ↓
Softmax
   ↓
每个候选 token 的概率
   ↓
选择一个 token
   ↓
追加到输入序列，继续预测
```

LM Head 本质上就是一个线性层，也就是之前学习过的矩阵乘法。

$$
Logits=HW_{LM}
$$

其中

- $H$ 是经过所有 Decoder Block 和最终归一化后的隐藏向量。
- $W_{LM}$ 是模型训练得到的输出权重矩阵。

假设一个模型的隐藏维度为 4096，词表大小为 32000。取最后一个有效位置的隐藏向量预测下一个 token 时，LM Head 的权重矩阵形状为

$$
W_{LM}\in\mathbb R^{4096\times32000}
$$

矩阵乘法的维度变化为

$$
(1,4096)\times(4096,32000) =(1,32000)
$$

也就是说，模型将原本的 4096 个隐藏特征，转换成了 32000 个候选 token 的分数。

**这组分数就是我们之前学习过的 logits，词表中的每一个 token 都有一个对应的分数。**

###### 手算「猫追」如何续写成「猫追狗。」

沿用[第 7 节「猫追狗」的例子](#sec-4-1-7-3)。为了方便手算，这里只用一个 Decoder Block，隐藏维度是 2，词表按顺序只有 `猫`、`追`、`狗`、`。`、`<EOS>` 五个 token。Block 的权重保持不变，新增的 LM Head 权重和句号的 Embedding 都是为演示设定的。下文保留四位小数，计算时使用未舍入的数值。

**第一步，输入「猫追」，取最后一个位置的输出。**

$$
Y=
\begin{bmatrix}
4.1740 & 2.3674 \\
2.6276 & 3.4062
\end{bmatrix}
$$

为什么可以直接拿上一节「猫追狗」的前两行？因为有[因果掩码](#sec-4-1-7-2)，「猫」只看得到自己，「追」只看得到「猫」和「追」。后面是否追加「狗」，都不会改变这两行的结果。

- 第一行对应「猫」，用来预测「猫」之后是什么。
- 第二行对应「追」，用来预测「猫追」之后是什么。

**要续写当前输入，就取最后一个有效 token 对应的那一行。** 这一行已经包含了前文的信息。

**第二步，经过最终 RMSNorm，再用 LM Head 给词表里的每个 token 打分。**

沿用上一节的简化，令缩放系数为 1，忽略很小的 $\epsilon$。

$$
H=\frac{[2.6276,\,3.4062]}{\sqrt{(2.6276^2+3.4062^2)/2}}\approx[0.8638,\,1.1198]
$$

假设 $W_{LM}$ 如下，每一列对应一个候选 token，列的顺序与上面的词表一致。

$$
W_{LM}=
\begin{bmatrix}
0 & 3 & 2 & 0 & -2 \\
-1 & 0 & 1 & 2 & 0
\end{bmatrix}
$$

$$
z=HW_{LM}\approx[-1.1198,\ 2.5914,\ 2.8473,\ 2.2395,\ -1.7276]
$$

例如「狗」对应第三列 $[2,1]^\top$，它的分数就是 $2H_1+H_2\approx2.8473$。这一步的 shape 变化是 `(1, 2) × (2, 5) → (1, 5)`。

**第三步，沿词表维度做 Softmax，再选择下一个 token。**

$$
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}
$$

| 候选 token | 猫 | 追 | 狗 | 。 | `<EOS>` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logit | -1.1198 | 2.5914 | 2.8473 | 2.2395 | -1.7276 |
| 概率 | 0.81% | 32.97% | **42.59%** | 23.19% | 0.44% |

表里的 42.59% 就是这个小模型算出的 $P(\text{狗}\mid \text{猫},\text{追})$。

这里有两次容易混淆的 Softmax。Attention 里的 Softmax 沿着**可见的 token 位置**计算，决定从哪里汇总信息。LM Head 后的 Softmax 沿着**整个词表**计算，决定各个候选 token 的概率。

本例使用贪心解码（Greedy），每次选分数最高的 token，所以第一轮选出「狗」。如果只需要最大值对应的编号，直接对 logits 做 `argmax` 就能得到相同的选择。也可以用之前学过的温度、Top-k、Top-p 调整采样分布。

**第四步，把选出的 token 追加到序列，重复预测。**

下一轮处理「狗」时，查 Embedding 表得到 `[0, 1]`。经过同一个 Block，得到上一节最后一行的 `[0.5828, 3.5599]`，最终 RMSNorm 后约为 `[0.2285, 1.3956]`。乘同一个 $W_{LM}$，得到新的 logits。

$$
z\approx[-1.3956,\ 0.6854,\ 1.8526,\ 2.7913,\ -0.4569]
$$

这次最高分对应句号。设句号的 Embedding 为 `[-1, -1]`，再算一轮就选出了结束符。

| 轮次 | 当前已有文本 | 用哪个位置的输出预测 | 选出的 token | 对应概率 |
| --- | --- | --- | --- | ---: |
| 1 | 猫追 | 追 | 狗 | 42.59% |
| 2 | 猫追狗 | 狗 | 。 | 63.82% |
| 3 | 猫追狗。 | 。 | `<EOS>` | 68.75% |

用户输入的是「猫追」，模型续写的是「狗。」。**每一轮用的都是同一套模型参数，变化的是输入序列。**

<a id="sec-4-1-8-3"></a>

##### ③ Prefill 和 Decode

**Prefill（预填充）** 处理用户已经给出的全部 token。「猫」和「追」都已知，可以在每层并行计算这两个位置，用因果掩码限制可见范围。同时缓存每一层的 K、V，用「追」的输出选出第一个新 token「狗」。

**Decode（解码）** 每轮处理上一次选出的 token。使用 KV Cache 时，只把新增的位置送入各层，同时读出历史 K、V。处理「狗」得到「。」，再处理「。」得到 `<EOS>`。

| 阶段 | 模型能利用的上下文 | 这一轮新送入模型的 token | 本轮结束时缓存已有的位置 | 本轮选出 |
| --- | --- | --- | --- | --- |
| Prefill | 猫追 | 猫、追 | 猫、追 | 狗 |
| Decode 第 1 轮 | 猫追狗 | 狗 | 猫、追、狗 | 。 |
| Decode 第 2 轮 | 猫追狗。 | 。 | 猫、追、狗、。 | `<EOS>` |

注意「狗」出现了两次。**第一轮选出了「狗」的 token ID，第二轮才用这个 ID 查 Embedding，计算「狗」自己的 Q、K、V。** 生成结束符后就停止，无需再为它计算 K、V。

###### 为什么首个 token 的等待时间和后续生成速度要分开看？

- **TTFT（Time To First Token）** 指从发出请求到收到第一个输出 token 的时间。除了 Prefill 计算，还可能包括排队、分词和传输等时间。
- **TPOT（Time Per Output Token）** 衡量首个 token 之后平均每生成一个 token 要多久。比如平均间隔 20 ms，单请求的生成速度约为 $1000/20=50$ tokens/s。

结合之前学的[分块矩阵与 GEMM](#sec-3-3)，看同一层的权重矩阵 $W$，它的 shape 是 `(4096, 4096)`。

| 单请求场景 | 一次线性投影的形状 | 常见瓶颈 |
| --- | --- | --- |
| Prefill，输入 2048 个 token | `(2048, 4096) × (4096, 4096)` | 算力（Compute Bound） |
| Decode，每轮新增 1 个 token | `(1, 4096) × (4096, 4096)` | 显存带宽（Memory Bound） |

Prefill 时，读入的一块权重能被很多行输入复用。单请求 Decode 时，同样大的权重只用来算一行，Attention 还要读历史 K、V，每搬运一个字节能做的计算更少。多个请求一起解码时，权重复用会提高，实际瓶颈还取决于批量大小、上下文长度和硬件。

<a id="sec-4-1-8-4"></a>

##### ④ KV Cache

###### 哪些计算可以复用？

每一层的因果掩码都阻止旧位置看到后来追加的 token，RMSNorm 和 FFN 也都只处理当前行。固定模型参数和位置编码规则，在同一段前缀后继续生成时，历史位置在每一层的 K、V 都不会变。**KV Cache 就是把这些 K、V 按层保存下来，下一轮直接读取。**

为什么不用缓存 Q？处理「狗」时，需要拿 $Q_{\text{狗}}$ 去匹配「猫」「追」「狗」的 K，再用注意力权重汇总这三个位置的 V。历史的 $Q_{\text{猫}}$ 和 $Q_{\text{追}}$ 在这一步都用不到。

###### 只算「狗」这一行，能得到和第 7 节相同的结果吗？

Prefill 完成后，这一层已经存了前两行的 K 和 V。沿用第 7 节的记号，$K'$ 表示旋转后的 K。

$$
K'_{\mathrm{cache}}\approx
\begin{bmatrix}
0 & 1.4142 \\
-0.3012 & 1.3818
\end{bmatrix}
,\qquad V_{\mathrm{cache}}\approx
\begin{bmatrix}
1.4142 & 0 \\
1 & 1
\end{bmatrix}
$$

处理「狗」时，继续使用它在完整序列中的位置编号 2。只为这一行做投影，并对 Q、K 施加 RoPE。

$$
Q'_{\text{狗}}\approx[0.6974,1.8745],\quad K'_{\text{狗}}\approx[-0.5885,1.2859],\quad V_{\text{狗}}\approx[0,1.4142]
$$

把新的 K、V 分别追加到缓存末尾。此时「狗」能关注前面两个位置和自己，一共三个位置。

$$
S_{\text{狗}}=\frac{Q'_{\text{狗}}(K'_{\mathrm{cache}})^\top}{\sqrt{2}}\approx[1.8745,1.6829,1.4142]
$$

$$
A_{\text{狗}}=\operatorname{Softmax}(S_{\text{狗}})\approx[0.4070,0.3361,0.2569]
$$

$$
Z_{\text{狗}}=A_{\text{狗}}V_{\mathrm{cache}}\approx0.4070[1.4142,0]+0.3361[1,1]+0.2569[0,1.4142]\approx[0.9117,0.6994]
$$

这正好是第 7 节 $Z=AV$ 的最后一行。接下来只需对这一行做输出投影、残差连接、归一化和 FFN，就能得到「狗」的 Block 输出。

| 处理「猫追狗」时 | 每轮重算整个前缀 | 复用 KV Cache |
| --- | --- | --- |
| 本轮新计算的 Q、K、V 各自的 shape | `(3, 2)` | `(1, 2)` |
| 注意力使用的完整 K、V 各自的 shape | `(3, 2)` | `(3, 2)` |
| 注意力分数矩阵 | `(3, 3)` | `(1, 3)` |
| 加权求和结果 | `(3, 2)` | `(1, 2)` |

**KV Cache 省掉了历史位置的重复计算，但仍要读取历史 K、V。** 对单个头来说，当缓存追加后有 $n$ 个位置时，本轮只算 $1\times n$ 个匹配分数。上下文越长，这一行就越长。

###### 三轮生成一共省了多少次 K、V 投影？

把一层中一个位置的 K 和 V 记作一组。生成「狗」「。」和结束符的三轮里，重算整个前缀需要 $2+3+4=9$ 组，使用缓存只需要 $2+1+1=4$ 组。节省的是重复的投影次数，不能直接把 $9/4$ 当成端到端加速倍数。

再看注意力分数的计算量。假设提示词长度和头维度固定，连续生成 $N$ 步。若每步都重算完整的注意力矩阵，各步的分数个数按平方增长，总量为 $O(N^3)$。复用缓存后，每步只算最后一行，各步的分数个数按线性增长，总量为 $O(N^2)$。这里统计的是所有生成步骤的注意力分数计算量。

<a id="sec-4-1-8-5"></a>

##### ⑤ KV Cache 的显存开销

模型权重在多个请求之间共享，KV Cache 则随每个请求的上下文增长。假设各请求长度相同、互不共享缓存，忽略内存分配和管理开销，缓存占用的字节数为

$$
M_{\mathrm{KV}}=2\times L\times B\times N\times H_{\mathrm{KV}}\times D\times s
$$

- 开头的 $2$ 表示每个位置要同时保存 K 和 V。
- $L$ 是层数，$B$ 是请求数，$N$ 是每个请求已缓存的 token 数。
- $H_{\mathrm{KV}}$ 是每层的 KV 头数，$D$ 是每个头的维度，$s$ 是每个元素占用的字节数。

###### 以 LLaMA-2-7B 的 FP16 缓存为例

模型共有 32 层，每层 32 个 KV 头，每个头 128 维，每个 FP16 元素占 2 字节。每缓存一个 token，所有层合计需要

$$
2\times32\times32\times128\times2=524\,288\ \mathrm{Bytes}=512\ \mathrm{KiB}
$$

| 请求数 | 每个请求缓存的 token 数 | KV Cache 总占用 |
| ---: | ---: | ---: |
| 1 | 1 | 512 KiB |
| 1 | 1024 | 512 MiB |
| 1 | 4096 | 2 GiB |
| 16 | 4096 | 32 GiB |

这 32 GiB 只计算了 KV Cache，部署时还要为模型权重和计算过程中的临时张量预留显存。如果不同请求的长度不同，可把公式里的 $B\times N$ 换成各请求实际缓存长度之和。

从公式就能看出几种优化的区别。GQA 让多个查询头共用一组 K、V，减少 $H_{\mathrm{KV}}$。KV Cache 量化降低每个元素的存储成本 $s$。PagedAttention 把缓存分块管理，减少为变长请求预留却没有用上的显存。

回到笔记开头的[核心理念](#sec-1)，**KV Cache 用额外的显存换取更少的重复计算。** 上下文变长、并发请求变多时，还得考虑缓存能否放得下，以及每轮能多快地读出它。

<a id="sec-4-1-9"></a>

#### 9. 总结

输入「猫追」，模型是怎么接出「狗」的？

在每一层 Decoder Block 里，**Attention 让每个位置从可见的 token 中提取信息，FFN 再分别加工每个位置的特征**。残差连接把每次算出的结果加回原来的表示。经过所有层后，取「追」所在位置的隐藏向量，做最终归一化和词表投影，就能得到每个候选 token 的分数。

在[第 8 节的小模型](#sec-4-1-8-2)里，经过 Softmax 后，「狗」的概率为 **42.59%**，在五个候选中最高。因此贪心解码选出「狗」，把它接到「猫追」后面，再预测下一个 token。

从 AI Infra 的角度看，同一次生成里，有的步骤要做大量乘加，有的步骤要反复读写显存，还有些数据需要一直保存到生成结束。

| 模块 | 在计算或保存什么 | 可以怎样优化 |
| --- | --- | --- |
| [Self-Attention](#sec-4-1-2) | Q 和 K 做点积，经过 Softmax 得到权重，再对 V 加权求和 | FlashAttention 分块计算，减少中间矩阵的显存读写 |
| [多头注意力](#sec-4-1-3) | 各个头分别计算注意力，拼接后做输出投影 | 按头拆分计算，或用 GQA、MQA 让多个查询头共享 K、V |
| [FFN](#sec-4-1-4) | SwiGLU 的门控、升维和降维投影各做一次矩阵乘法 | 门控和升维投影的输入相同，可以拼接两个权重矩阵，一次算出两路结果 |
| [RoPE](#sec-4-1-5) | 按位置旋转 Q、K 中成对的特征 | 把旋转和相邻操作合并，减少中间结果的读写 |
| [归一化](#sec-4-1-6) | LayerNorm 按行计算均值和方差，RMSNorm 用均方根缩放，不减去均值 | 在一个 GPU 算子中完成统计、归一化和缩放 |
| [残差连接](#sec-4-1-6) | 把子层输入和输出逐元素相加 | 与后续归一化融合，减少一次中间结果的写回和读取 |
| [KV Cache](#sec-4-1-8-4) | 逐层保存历史位置的 K、V | PagedAttention 分块管理显存，量化减少每个元素的字节数，相同前缀可以复用缓存 |
| [自回归生成](#sec-4-1-8-3) | Prefill 处理提示词，Decode 逐步续写 | 两阶段可以分开调度，也可以用推测解码一次验证多个候选 token |

以注意力为例，**FlashAttention 减少一次计算过程中要搬运的中间数据，KV Cache 减少不同生成步骤之间的重复计算，GQA 减少需要保存和读取的 K、V。** 要判断哪种优化有用，得先知道时间和显存花在了哪里。

<a id="sec-4-1-10"></a>

#### 10. 自我检验清单

<a id="sec-4-1-10-1"></a>

##### ① 模型结构与注意力

###### 1. 能画出一个完整的 Decoder Block，并标出每一步的维度吗？

沿用[第 7 节的 Pre-Norm 结构](#sec-4-1-7-1)。以 LLaMA-2-7B 一次处理 2048 个 token 为例，省略 batch 维。隐藏维度为 4096，分成 32 个头，每个头有 `4096 ÷ 32 = 128` 个特征。

```text
输入 X                                             (2048, 4096)
  ↓ RMSNorm                                        (2048, 4096)
  ↓ 分别投影得到 Q、K、V                           各 (2048, 4096)
  ↓ 拆成 32 个头，对 Q、K 应用 RoPE                各 (2048, 32, 128)
  ↓ 每个头计算缩放点积，加因果掩码，做 Softmax      每头 (2048, 2048)
  ↓ 每个头用注意力权重对 V 加权求和                 每头 (2048, 128)
  ↓ 拼接 32 个头，做输出投影 W_O                   (2048, 4096)
  ↓ 加回 X，得到 H                                 (2048, 4096)
  ↓ RMSNorm                                        (2048, 4096)
  ↓ 分别做门控投影和升维投影，得到 gate 和 up       各 (2048, 11008)
  ↓ SiLU(gate) ⊙ up                                (2048, 11008)
  ↓ 降维投影                                       (2048, 4096)
  ↓ 加回 H，得到 Y                                 (2048, 4096)
```

检查这张图有个简单办法。两次残差相加时，两边的形状都要对得上。最终的 Y 和 X 形状也相同，所以 Y 可以直接交给下一个 Block。

###### 2. 三种 Transformer 架构有什么区别？为什么生成式大模型常用 Decoder-only？

| 架构 | 每个位置能看到什么 | 例子 |
| --- | --- | --- |
| Encoder-only | 同时看左右两边的输入 | BERT 读完整条评论，判断情感 |
| Encoder-Decoder | 编码器读完整段原文，解码器看已生成的译文，并通过交叉注意力读取原文信息 | T5 把英文翻译成中文 |
| Decoder-only | 在同一个序列中，每个位置只能看自己和前面的位置 | GPT、LLaMA 根据提示词接着生成回答 |

对于 Decoder-only，可以把问题和回答接在一起。训练时用前面的内容预测下一个 token，推理时把选中的 token 接回序列继续预测。问答、翻译、写代码都可以用这种方式来表示。

###### 3. Q、K、V 各自做什么？注意力矩阵里的一个数代表什么？

Q 表示当前位置想找什么，K 用来和 Q 匹配，V 提供实际参与加权求和的内容。第 $i$ 行第 $j$ 列对应的就是**位置 $i$ 对位置 $j$ 的关注**。

在[「猫追狗」的例子](#sec-4-1-7-3)里，Softmax 前的分数表示匹配程度，Softmax 后的第三行权重是 `[0.4070, 0.3361, 0.2569]`。因此这个头在「狗」的位置算出的结果是

$$
Z_{\text{狗}}\approx 0.4070V_{\text{猫}}+0.3361V_{\text{追}}+0.2569V_{\text{狗}}
$$

这里的 0.4070 是「猫」的 V 在这次加权求和中的系数。要知道下一个 token 是「猫」的概率，还要看最后的[词表投影和 Softmax](#sec-4-1-8-2)。

###### 4. 怎么写出注意力公式？为什么要除以头维度的平方根？

对单个头，令 $d_k$ 表示 Q、K 每一行的维度，$M$ 表示[因果掩码](#sec-4-1-7-2)。允许关注的位置加 0，未来位置加 $-\infty$，然后按行做 Softmax。

$$
A=\operatorname{Softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right),\qquad Z=AV
$$

一个点积要把 $d_k$ 个乘积相加。假设各分量相互独立、均值为 0、方差为 1，那么每个乘积的方差为 1，点积的方差为 $d_k$，标准差为 $\sqrt{d_k}$。

比如头维度是 128，点积的标准差就约为 11.3。除以 11.3 后，标准差回到 1 左右。这样可以避免仅仅因为头维度变大，就让 Softmax 的权重过早集中到一个位置，导致梯度很小。

<a id="sec-4-1-10-2"></a>

##### ② 计算量与参数量

###### 5. 为什么序列长度翻倍，注意力的计算量约为原来的四倍？FlashAttention 省了什么？

一次处理长度为 $N$ 的序列时，每个头有 $N$ 个 Q，每个 Q 要和 $N$ 个 K 做点积，一共有 $N^2$ 个分数。即使跳过所有被因果掩码挡住的位置，也要算 $1+2+\cdots+N=N(N+1)/2$ 个。每次点积需要处理 $d_k$ 个分量，所以计算量为 $O(N^2d_k)$，固定头维度后就是 $O(N^2)$。

如果把一个头的完整分数矩阵用 FP16 写入显存，每个元素占 2 字节。

| 序列长度 | 一个头的分数矩阵 | 占用显存 |
| ---: | ---: | ---: |
| 4096 | `4096 × 4096` | 32 MiB |
| 8192 | `8192 × 8192` | 128 MiB |

FlashAttention 把矩阵分成小块，边算边更新 Softmax 所需的统计量和加权求和结果。这样就不用把整张分数矩阵和权重矩阵写入显存再读回来。**省下的是中间数据的显存占用和搬运量，完整注意力的计算量仍随序列长度平方增长。**

###### 6. 为什么多头注意力适合按头切分？GQA 为什么能省 KV Cache？

在拼接和输出投影之前，各个查询头可以分别计算注意力。比如把 32 个头分给 4 张 GPU，每张卡计算 8 个头，再合并各自对输出的贡献。这是沿头切分的一种方式。

GQA 改变的是查询头与 KV 头的对应关系。假设查询头固定为 32 个，头维度、层数、序列长度、请求数和精度都相同。

| 方式 | KV 头数 | 每组 K、V 供几个查询头使用 | 缓存大小示例 |
| --- | ---: | ---: | ---: |
| MHA | 32 | 1 | 32 GiB |
| GQA | 8 | 4 | 8 GiB |
| MQA | 1 | 32 | 1 GiB |

GQA 仍然有 32 个查询头，但每个位置只用保存 8 组 K、V，缓存就是原来的 $8/32=1/4$。

###### 7. LLaMA-2-7B 的 7B 是怎么算出来的？Attention 和 FFN 各占多少？

先数一个 Block 里的权重。隐藏维度 $d=4096$，FFN 中间维度 $f=11008$，线性层不带偏置。

| 模块 | 权重从哪里来 | 单层参数量 |
| --- | --- | ---: |
| Attention | Q、K、V 和输出投影各有一个 $d\times d$ 的矩阵   | $4d^2=67\,108\,864$   |
| SwiGLU FFN | 两个 $d\times f$ 的矩阵和一个 $f\times d$ 的矩阵     | $3df=135\,266\,304$   |
| 两次 RMSNorm | 每次有一个长度为 $d$ 的缩放向量   | $2d=8\,192$   |
| **一个 Block 合计** | **以上三项相加** | **202,383,360** |

因此在一个 Block 里，**Attention 约占三分之一，FFN 约占三分之二**。虽然长序列的注意力计算很贵，但这个模型里 FFN 的参数更多。

全模型有 32 个 Block。词表大小为 32000，输入嵌入和 LM Head 各有一份独立的权重，最后还有一次 RMSNorm。总参数量为

$$
32\times202\,383\,360+2\times32000\times4096+4096=6\,738\,415\,616
$$

约为 **6.74B**，也就是通常说的 7B。再乘以每个参数的存储字节数，就能算出[模型权重的显存占用](#sec-4-1-7-4)。

<a id="sec-4-1-10-3"></a>

##### ③ 推理与显存

###### 8. Prefill 和 Decode 的瓶颈有什么不同？为什么能复用历史 K、V？

接着用[「猫追」生成「狗。」](#sec-4-1-8-3)的例子。

| 阶段 | 这一轮做什么 | 常见瓶颈 |
| --- | --- | --- |
| Prefill | 一次处理已知的「猫」「追」，逐层保存 K、V，用「追」的输出预测「狗」 | 输入较长时，很多位置可以一起做矩阵乘法，常受 GPU 算力限制 |
| Decode | 只处理新输入的「狗」，读出历史 K、V，预测「。」 | 小批量时，每步只算少数新位置，却仍要读取大量权重和缓存，常受显存带宽限制 |

因果掩码保证「猫」「追」在原来的计算中看不到后来追加的「狗」。因此在模型权重和已有位置编码不变的情况下，重新计算它们也会得到相同的 K、V。新位置只需用自己的 Q 去查询各位置的 K，再对 V 加权求和，旧位置的 Q 就用不到了。

Prefill 的速度影响多久看到第一个 token，Decode 的速度影响之后每个 token 要等多久。实际瓶颈还会随请求数、上下文长度和硬件变化。

###### 9. 16 个请求各缓存 4096 个 token，一共要多少显存？

用 LLaMA-2-7B 的 32 层、32 个 KV 头、每头 128 维来算。K 和 V 都用 FP16 存储，每个元素 2 字节。先算一个 token 在所有层的占用，再乘以总 token 数。

$$
\underbrace{2}_{K,V}\times32\times32\times128\times2=524\,288\ \mathrm{Bytes}=512\ \mathrm{KiB}
$$

$$
512\ \mathrm{KiB}\times4096=2\ \mathrm{GiB},\qquad 2\ \mathrm{GiB}\times16=32\ \mathrm{GiB}
$$

这里假设各请求独立保存缓存，**32 GiB 只包含 K、V**。模型权重、计算时的临时张量和缓存管理开销还要另外算。若换成 8 个 KV 头，按[同一个公式](#sec-4-1-8-5)就得到 8 GiB。

<a id="sec-4-1-10-4"></a>

##### ④ 用三个问题复盘一项优化

以后遇到一项新的 AI Infra 优化，可以用三个问题把它讲清楚。这里用 KV Cache 走一遍。

1. **它优化了 Transformer 的哪个计算环节？** 自回归生成时，每一层注意力都要用到历史位置的 K、V。
2. **原来的瓶颈在哪里？** 每生成一个 token 都重新处理整个前缀，会把结果不变的历史位置反复算一遍。生成「狗」「。」和结束符这三轮，每层要做 $2+3+4=9$ 组 K、V 投影。
3. **付出了什么代价，换来了什么收益？** 把历史 K、V 留在显存里，三轮只需做 $2+1+1=4$ 组投影。代价是上下文越长，缓存越大，每一步还要读出更多历史数据。

<a id="sec-4-2"></a>

### 4.2 Transformer 全貌以及代码实现

<a id="sec-4-2-1"></a>

#### 1. 词表、分词器、Embedding 和 LM Head

前面提到了很多次词表，我们的输入是怎么转换成向量的呢，最终的输出又怎么从输出的矩阵到LM Head再到最终的结果的呢？

<a id="sec-4-2-1-1"></a>

##### ① 词表

你可以将词表理解为大模型使用的一本字典，里面记录了每一个 token 以及它对应的唯一整数编号，也就是 Token ID

<a id="sec-4-2-1-2"></a>

##### ② 分词器 tokenizer

主要功能是将原始文本切成token，并且转换成对应的ID

<a id="sec-4-2-1-3"></a>

##### ③ Embedding 层

如何将我们划分好的token和对应的token ID转化为大模型的输入向量呢，这就是embedding层

我们还是举个例子来说明这个问题，以“翻译猫追狗”为例

| Token ID | Token     |
| -------- | --------- |
| 0        | 狗        |
| 1        | 猫        |
| 2        | ` chases` |
| 3        | 翻译      |
| 4        | `cat`     |
| 5        | ` dog`    |
| 6        | 追        |
| 7        | `<EOS>`   |

```python
tokens = ["翻译", "猫", "追", "狗"]

翻译     猫      追      狗
 ↓       ↓       ↓       ↓
 3       1       6       0
```

模型内部会有一个可训练的 Embedding 权重矩阵 $E$。

$$
E\in\mathbb{R}^{8\times2}
$$

假设它的具体数值如下。

| Token ID | Token     | 特征1 | 特征2 |
| -------- | --------- | ----- | ----- |
| 0        | 狗        | 0     | 1     |
| 1        | 猫        | 1     | 0     |
| 2        | ` chases` | 0     | -1    |
| 3        | 翻译      | 1     | 1     |
| 4        | `cat`     | 2     | 0     |
| 5        | ` dog`    | -1    | 0     |
| 6        | 追        | 1     | -1    |
| 7        | `<EOS>`   | -1    | 1     |

```python
vocab_size = 8
hidden_size = 2
input_ids = [3, 1, 6, 0]
X = E[input_ids]
E[3] = [1, 1]    # 翻译
E[1] = [1, 0]    # 猫
E[6] = [1, -1]   # 追
E[0] = [0, 1]    # 狗
```

<a id="sec-4-2-1-4"></a>

##### ④ LM Head 层

我们的隐藏维度为 2，词表大小为 8，所以输出投影矩阵的形状是：

$$
W_{LM}\in\mathbb{R}^{2\times8}
$$

假设这个训练得到的矩阵为：

$$
W_{LM}=
\begin{bmatrix}
0 & 1 & -1 & 0 & 2 & -2 & -1 & 1 \\
1 & 0 & 2 & -1 & 2 & -1 & 0 & -2
\end{bmatrix}
$$

这里有一个非常重要的设计，**输出投影矩阵的每一列，都对应词表中的一个 Token ID。**

$$
logits=h_{\text{狗}}W_{LM}
$$

代入数值：

$$
=[2,1]
\begin{bmatrix}
0 & 1 & -1 & 0 & 2 & -2 & -1 & 1 \\
1 & 0 & 2 & -1 & 2 & -1 & 0 & -2
\end{bmatrix}
$$

得到：

$$
\boxed{logits=[1,2,0,-1,6,-5,-2,0]}
$$

然后贪心算法查表得到4这个索引在此表中对应的是cat

一个重要的工程优化：**Weight Tying（权重共享）**。一些模型（如 GPT-2）让 LM Head 的权重直接复用 Token Embedding 的权重矩阵（转置后使用），即 $W_{\mathrm{lm}}=W_{\mathrm{emb}}^{\top}$。以 LLaMA-2-7B 的规模计算，这能减少 131M 参数（不过 LLaMA-2 本身并没有共享，两者是独立权重），而且从语义上也合理——“把向量映射回 token”和”把 token 映射为向量”应该是互逆操作。

<a id="sec-4-2-2"></a>

#### 2. Transformer 总体概述

<a id="sec-4-2-2-1"></a>

##### ① 传统的 Transformer 之中有三种不同的注意力机制

| 注意力类型                    | 所在位置   | Q 来自     | K、V 来自    | 作用                                          |
| :---------------------------- | :--------- | :--------- | :----------- | :-------------------------------------------- |
| Encoder Self-Attention        | Encoder 层 | 输入序列   | 输入序列     | 输入 token 之间互相交换信息                   |
| Masked Decoder Self-Attention | Decoder 层 | 已生成序列 | 已生成序列   | 已生成的 token 之间互相交换信息（不能看未来） |
| Cross-Attention               | Decoder 层 | 已生成序列 | Encoder 输出 | 生成过程中”回头查看”输入序列                  |

<a id="sec-4-2-2-2"></a>

##### ② 注意区分 RoPE 和原始 Transformer 的位置编码

原始 Transformer 使用的公式为：

$$
PE(pos,2i)= \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

$$
PE(pos,2i+1)= \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

其中：

- $pos$ 表示 token 的位置，从 0 开始。
- $i$ 表示第几对特征维度，从 0 开始。
- $d_{model}$ 表示隐藏维度。
- 偶数下标的特征使用 sin。
- 奇数下标的特征使用 cos。

我们现在的隐藏维度为 2，因此只有一对特征维度，即 $i=0$。

公式可以简化为：

$$
PE(pos)=[\sin(pos),\cos(pos)]
$$

分别计算三个位置的编码。

| 位置 | 计算过程           | 位置向量            |
| ---- | ------------------ | ------------------- |
| 0    | `[sin(0), cos(0)]` | `[0, 1]`            |
| 1    | `[sin(1), cos(1)]` | `[0.8415, 0.5403]`  |
| 2    | `[sin(2), cos(2)]` | `[0.9093, -0.4161]` |

于是我们得到了位置编码矩阵。

$$
PE=
\begin{bmatrix}
0 & 1 \\
0.8415 & 0.5403 \\
0.9093 & -0.4161
\end{bmatrix}
$$

注意，这个矩阵只和位置、隐藏维度有关，与具体输入的是「猫」还是「狗」无关。

<a id="sec-4-2-2-3"></a>

##### ③ Encoder Self-Attention

Encoder 中的 Self-Attention 是**双向的（Bidirectional）**——每个 token 可以关注序列中所有其他 token，包括它前面和后面的。

```
     t0  t1  t2  t3  t4
t0 [  1   1   1   1   1 ]
t1 [  1   1   1   1   1 ]
t2 [  1   1   1   1   1 ]
t3 [  1   1   1   1   1 ]
t4 [  1   1   1   1   1 ]

```

原始论文使用 6 层 Encoder 堆叠。关键设计是：**每层的输入和输出维度完全相同**。这使得各层可以像乐高积木一样自由堆叠——你可以用 6 层、12 层甚至 100 层，只要显存放得下。

直觉上理解多层堆叠的意义：每一层做一次”信息混合与加工”。浅层可能学到词法和句法关系（哪些词是搭配的、哪些词修饰哪些词），深层可能学到更抽象的语义关系（指代消解、隐含关系推理）。层数越多，模型捕捉复杂关系的能力越强，但计算成本也线性增长。

<a id="sec-4-2-2-4"></a>

##### ④ Decoder Block

![image-20261215193437496](./assets/image-20261215193437496.png)

这里主要介绍一下之前没学过的cross-attention——**连接encoder和decoder的桥梁**

![image-20261215193643653](./assets/image-20261215193643653.png)

<a id="sec-4-2-2-5"></a>

##### ⑤ 主要流程

```
用户输入: "什么是注意力机制"

Step 1: Tokenizer 分词
────────────────────
"什么是注意力机制" → [1234, 567, 89, 2345, 678]  (5 个 token ID)

Step 2: Token Embedding
────────────────────
[1234, 567, 89, 2345, 678]
    │
    ▼
W_embed: (vocab_size, d_model)   查表得到每个 token 的向量
    │
    ▼
X: (5, d_model)                  5 个 d_model 维向量

Step 3: L 层 Decoder Block
────────────────────
┌─ Block 1 ─────────────────────────────────────────────┐
│                                                       │
│  x_norm = RMSNorm(X)                                  │
│  attn_out = MaskedSelfAttention(x_norm)  ← 含 RoPE    │
│  H = X + attn_out                        ← 残差连接    │
│                                                       │
│  h_norm = RMSNorm(H)                                  │
│  ffn_out = SwiGLU_FFN(h_norm)                         │
│  X = H + ffn_out                         ← 残差连接    │
│                                                       │
└───────────────────────────────────────────────────────┘
    │                          维度始终保持 (5, d_model)
    ▼
┌─ Block 2 ─────────── ... ───────── Block L ────────────┐
│                                                        │
│  完全相同的结构，重复 L 次                                 │
│                                                        │
└────────────────────────────────────────────────────────┘
    │
    ▼
X_final: (5, d_model)

Step 4: Final LayerNorm
────────────────────
X_norm = RMSNorm(X_final)        (5, d_model)

Step 5: LM Head（语言模型头）
────────────────────
logits = X_norm @ W_lm_head      (5, d_model) × (d_model, vocab_size)
                                 = (5, vocab_size)

Step 6: 取最后一个位置，Softmax → 采样
────────────────────
logits[-1]: (vocab_size,)         最后一个 token 位置的输出
    │
    ▼
probabilities = Softmax(logits[-1])
    │
    ▼
next_token = Sample(probabilities)  → 比如采样到"注"

Step 7: 自回归循环
────────────────────
将新 token 拼接到输入末尾，重复 Step 2-6
"什么是注意力机制" + "注" → "什么是注意力机制注"
继续生成... "意" → "力" → "机" → "制" → "是" → ...

```

###### 注意：RMSNorm 同样会有参数的占用！

还记得我们之前学习的均方根归一化公式吗？

$$
\boxed{ RMSNorm(x)= \underbrace{\frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon}}}_{\text{均方根归一化}} \odot \underbrace{\gamma}_{\text{可训练参数}} }
$$

其中：

- $x$ 表示输入向量。
- $d$ 表示隐藏维度。
- $\epsilon$ 是防止除零的固定小常数。
- $\gamma$ 是一个可训练的缩放向量。
- $\odot$ 表示逐元素相乘。

你刚才理解的是公式的前半部分，忽略了后面的 $\gamma$。

<a id="sec-4-2-2-6"></a>

##### ⑥ 为什么 Decoder-only 对工程来说最友好呢

除了模型效果之外，Decoder-only 成为大模型主流还有深刻的工程原因：

**架构统一性**。整个模型只有一种 Block 结构反复堆叠，这意味着：

- CUDA kernel 只需要优化一套（同样的 Attention kernel、同样的 FFN kernel 复用 L 次）
- 并行策略只需要设计一次（不需要 Encoder/Decoder 分别调度）
- 性能分析和瓶颈定位更简单（任意一层的特性代表所有层）

**KV Cache 管理简单**。只有一套 KV Cache 需要管理，PagedAttention 等优化技术可以直接应用，不需要处理 Encoder 输出的缓存和 Decoder KV Cache 的两套数据。

**Scaling 路径清晰**。想要更大的模型？增加层数、增加宽度、增加头数——三个旋钮，效果可预测。不需要纠结 Encoder 和 Decoder 的比例分配。

**训练数据利用率高**。“预测下一个 token” 的训练目标意味着每个 token 都产生一个训练信号（loss），数据利用率接近 100%。而 Encoder-Decoder 的训练信号只在 Decoder 部分产生，Encoder 的梯度全靠 Decoder 的 loss 回传。

<a id="sec-5"></a>

## 5. PyTorch 框架

对应教程第四章 [PyTorch 框架快速入门篇](https://caomaolufei.github.io/AIInfraGuide/guides/模块一-前置知识/pyroch/pytorch框架入门/)。前面手写的 [Transformer](./code/transformer/transformer.py) 已经能输出 `(16, 50, 26)` 的 logits，表示 16 个样本、每个样本 50 个位置、每个位置对 26 个候选 token 的打分。接下来要让正确答案参与计算，用预测误差调整模型参数。

```text
取一批数据 → 前向传播 → 计算损失 → 反向传播 → 更新参数
    ↑                                           │
    └────────────── 继续取下一批数据 ─────────────┘
```

<a id="sec-5-1"></a>

### 5.1 Tensor 的形状、设备和数据类型

<a id="sec-5-1-1"></a>

#### 1. 创建张量和变换形状

看一个张量时，先确认 `shape`（各维的大小）、`dtype`（每个元素的类型）和 `device`（存在哪个设备上）。分析数据搬运时再看 `stride()` 和 `is_contiguous()`。

```python
import torch

x = torch.arange(6).reshape(2, 3)
print(x.shape, x.dtype, x.device)  # torch.Size([2, 3]) torch.int64 cpu
print(x.stride())                  # (3, 1)
```

| 写法 | 用途 |
|---|---|
| `torch.tensor([1., 2.])` | 从已有数值创建张量 |
| `torch.zeros(2, 3)`、`torch.ones(2, 3)` | 创建全零、全一张量 |
| `torch.randn(2, 3)` | 从标准正态分布采样 |
| `torch.zeros_like(x)` | 沿用 `x` 的形状、类型和设备创建全零张量 |
| `torch.from_numpy(a)` | 从兼容的 NumPy 数组创建共享底层内存的 CPU 张量 |

下面两种操作都能得到 `(3, 2)`，读出的元素顺序却不同。

```text
x                  x.reshape(3, 2)       x.permute(1, 0)
[[0, 1, 2],        [[0, 1],              [[0, 3],
 [3, 4, 5]]         [2, 3],               [1, 4],
                    [4, 5]]               [2, 5]]
```

- `view` 要求原有的形状和步长与新形状兼容。`reshape` 能共享存储时就共享，必要时会复制。
- `permute` 重新排列各维，`transpose` 交换指定的两个维度。转置后如果要连续存储，可以调用 `contiguous()`。
- `x.unsqueeze(0)` 把形状变成 `(1, 2, 3)`。再调用 `squeeze(0)` 就移除了第 0 维。指定维度可以避免意外删掉大小为 1 的 batch 维。

<a id="sec-5-1-2"></a>

#### 2. 从 seq_len 理解位置索引和设备

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X = torch.randn(2, 3, 512, device=device)
seq_len = X.size(1)
positions = torch.arange(seq_len, device=X.device)
print(positions.tolist())  # [0, 1, 2]
```

`X` 的三维依次是 batch 大小、序列长度和特征维度。`seq_len` 取第 1 维的大小，等于 3。假如两个样本的有效长度 `X_lens` 是 `[3, 2]`，第二条样本的最后一个位置就是补齐的位置。语音 Encoder 中这里数的是特征帧，文本 Decoder 中数的是 token。

`positions` 只存三个行号。把它传给 `self.pos_emb(positions)`，位置编码表会取出三行，每行 512 个数，得到 `(3, 512)`。再和 `X` 相加时，两个样本共享这份位置编码。

`device=X.device` 让索引直接创建在输入所在的设备上。已有张量可以用 `x = x.to(device)` 转移，回到主机内存用 `x = x.cpu()`。

<a id="sec-5-1-3"></a>

#### 3. dtype 和占用空间

| 数据类型 | 每个元素占用 | 常见用途 |
|---|---:|---|
| FP32 | 4 字节 | 常规训练参数、精度要求较高的运算 |
| FP16 | 2 字节 | 低精度计算，数值范围相对较小 |
| BF16 | 2 字节 | 指数位数与 FP32 相同，有效精度较低 |
| INT64 | 8 字节 | token ID、位置索引和类别编号 |

按元素计算，张量的数据量是 `x.numel() * x.element_size()` 字节。70 亿个权重使用 FP32 需要 28 GB，使用 BF16 需要 14 GB。这里仅算权重，训练还要为梯度、优化器状态和中间结果留出空间。

<a id="sec-5-2"></a>

### 5.2 自动微分和梯度

<a id="sec-5-2-1"></a>

#### 1. 有确定数值的 w 为什么还能求导

`w = torch.tensor(1.0, requires_grad=True)` 创建的是**零维张量**，形状为 `()`。1.0 是参数当前的取值。求导时关心的是，在这个位置附近稍微改变 $w$，损失会怎么变。`torch.tensor([1.0])` 则是一维张量，形状为 `(1,)`。

设输入 $x=2$，真实答案 $t=5$，参数从 $w=1$、$b=0$ 开始。

$$
\hat y=wx+b=2,\qquad L=(\hat y-t)^2=9
$$

前向传播时，PyTorch 把参与求导的运算及其依赖关系记录成计算图。反向传播时沿图使用链式法则。令 $u=wx+b-t$，则 $L=u^2$。对 $w$ 求偏导时，$x$、$b$ 和 $t$ 都视为常数。

$$
\frac{\partial L}{\partial w}
=\frac{\partial L}{\partial u}\frac{\partial u}{\partial w}
=2u\cdot x
=2(2-5)\times 2=-12
$$

$$
\frac{\partial L}{\partial b}
=2u\cdot 1=2(2-5)=-6
$$

**对 $w$ 求导时最后多乘的 $x$，来自内层函数 $wx+b-t$ 对 $w$ 的导数。** 两个偏导数组成梯度 $\nabla L=(-12,-6)$。沿负梯度走一小步可以降低损失。

```python
import torch

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
loss = (w * 2 + b - 5) ** 2
loss.backward()
print(w.grad, b.grad)  # tensor(-12.) tensor(-6.)

with torch.no_grad():
    w -= 0.01 * w.grad
    b -= 0.01 * b.grad
```

更新时用 `torch.no_grad()`，避免记录这次手动修改参数的运算。更新后 $w=1.12$、$b=0.06$，预测值从 2 变成 2.3，损失从 9 降到 7.29。

<a id="sec-5-2-2"></a>

#### 2. 向量和矩阵的梯度是什么形状

```python
import torch

w = torch.tensor([1.0, 0.0], requires_grad=True)
x = torch.tensor([2.0, 3.0])
pred = w @ x               # 点积，1 × 2 + 0 × 3 = 2
loss = (pred - 5) ** 2
loss.backward()
print(w.grad)              # tensor([-12., -18.])
```

此时 $\hat y=w_1x_1+w_2x_2$。两个分量的梯度分别为 $2(2-5)\times2=-12$ 和 $2(2-5)\times3=-18$。

**参数的梯度与该参数形状相同。** 多头注意力中若 `W_Q.weight` 的形状为 `(512, 512)`，反向传播后它的梯度也有 262144 个元素。每个位置都表示损失对相应权重的偏导数。

默认情况下，需要梯度的叶子张量会把梯度累积到 `.grad`。单元素的浮点损失可直接调用 `backward()`。对多元素输出反向传播时，需要提供上游梯度，或先按目标用 `mean()`、`sum()` 等归约。

<a id="sec-5-2-3"></a>

#### 3. 梯度为什么要清零

```python
import torch

x = torch.tensor(1.0, requires_grad=True)
(x * 2).backward()
print(x.grad)  # 2
(x * 3).backward()
print(x.grad)  # 5，前一次的 2 加上这一次的 3
x.grad.zero_()
```

通常每次独立更新前用 `optimizer.zero_grad()` 清除旧梯度。如果显存一次只容纳 16 条样本，想用 64 条的平均梯度更新一次，可以在开始时清零，然后连续计算 4 批梯度，最后执行一次 `optimizer.step()`。四批等大且各自的 loss 都是样本均值时，每批执行 `(loss / 4).backward()`。若每批有效 token 数不同，需要按各批有效 token 数加权。

<a id="sec-5-2-4"></a>

#### 4. 从四条样本学出一条直线

用均方误差衡量整批预测偏差。下面用最基础的随机梯度下降优化器 SGD 实现与手动更新相同的计算。

```python
import torch

xs = torch.tensor([1., 2., 3., 4.])
ys = torch.tensor([3., 5., 7., 9.])
w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
opt = torch.optim.SGD([w, b], lr=0.01)

for step in range(2000):
    opt.zero_grad()
    pred = w * xs + b
    loss = ((pred - ys) ** 2).mean()
    loss.backward()
    opt.step()

print(w.item(), b.item())  # 约 2.0002 和 0.9993
```

| 已更新次数 | $w$ | $b$ | 用当前参数计算的均方误差 |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 41 |
| 1 | 0.35 | 0.12 | 28.4532 |
| 100 | 2.0722 | 0.7876 | 0.00753 |
| 2000 | 2.0002 | 0.9993 | 约 $8.6\times10^{-8}$ |

循环里的 `loss` 记录的是本次更新**之前**的误差。要看新参数的误差，需要再计算一次预测和损失。

<a id="sec-5-3"></a>

### 5.3 nn.Module 如何组织模型

<a id="sec-5-3-1"></a>

#### 1. 用两层 MLP 识别手写数字

MNIST 的每张灰度图有 $28\times28=784$ 个像素。下面这个多层感知机（MLP）为每张图输出 10 个分数，依次对应数字 0 到 9。后面训练、评估和性能分析沿用这个模型。

```python
import torch
from torch import nn

class DigitMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(784, 256)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, images):
        x = self.flatten(images)       # (B, 1, 28, 28) → (B, 784)
        x = self.relu(self.fc1(x))     # (B, 256)
        return self.fc2(self.dropout(x))  # (B, 10)

model = DigitMLP()
print(model(torch.randn(32, 1, 28, 28)).shape)  # torch.Size([32, 10])
```

`__init__` 在创建模型时建立各层，`forward` 描述每批输入怎么经过这些层。调用 `model(images)` 时，`nn.Module` 会调用 `forward` 并处理已注册的钩子。同一批 32 张图片共享同一套参数。

<a id="sec-5-3-2"></a>

#### 2. 参数量、常用层和模型状态

```python
for name, p in model.named_parameters():
    print(name, tuple(p.shape))

total = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(total)                     # 203530 个可训练参数
print(model.state_dict().keys())
```

| 参数 | 形状 | 元素数 |
|---|---|---:|
| `fc1.weight` | `(256, 784)` | 200704 |
| `fc1.bias` | `(256,)` | 256 |
| `fc2.weight` | `(10, 256)` | 2560 |
| `fc2.bias` | `(10,)` | 10 |

`nn.Linear` 计算 $XW^\top+b$，每个输出特征对应一个偏置。偏置沿 batch 维广播，因此参数量与 batch 大小无关。`parameters()` 把参数交给优化器，`named_parameters()` 适合逐个检查名称、形状和梯度，`state_dict()` 包含参数及需要持久保存的缓冲区。

回到 Transformer，`nn.Embedding` 按 ID 查表，`nn.Linear` 负责 Q/K/V 投影，`nn.LayerNorm` 对指定特征维归一化，`nn.Dropout` 在训练时随机将部分元素置零。`nn.ModuleList` 注册多层 Encoder，具体怎么调用由 `forward` 决定。各层只需依次传递一个输出时，可以用 `nn.Sequential`。

<a id="sec-5-4"></a>

### 5.4 完整训练循环

<a id="sec-5-4-1"></a>

#### 1. Dataset、DataLoader、Batch 和 Epoch

`Dataset` 描述数据集中有哪些样本。按下标取样的数据集通常用 `__len__` 返回样本数，`__getitem__(i)` 返回第 $i$ 条数据和标签。`DataLoader` 负责打乱顺序、取样和组批。

以下 MNIST 示例需要安装与 PyTorch 兼容的 `torchvision`，首次运行会把数据集下载到 `./data`。按顺序运行 5.3 的模型定义和本节代码即可。

```python
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])
train_set = datasets.MNIST("./data", train=True, transform=transform, download=True)
test_set = datasets.MNIST("./data", train=False, transform=transform, download=True)
train_loader = DataLoader(train_set, batch_size=128, shuffle=True,
                          num_workers=2, pin_memory=device.type == "cuda")
test_loader = DataLoader(test_set, batch_size=128, shuffle=False)
```

- **Batch** 是一次送进模型的数据。满批时，图片形状为 `(128, 1, 28, 28)`，标签形状为 `(128,)`。
- **Step** 在这里指一次优化器更新。梯度累积时，多批数据可以只更新一次。
- **Epoch** 是完整遍历一轮训练集。1000 条样本按每批 128 条分组，可以得到 7 批 128 条和最后 1 批 104 条。设置 `drop_last=True` 会丢弃最后不足一批的样本。
- `num_workers` 控制取数据的子进程数。`pin_memory=True` 使用页锁定主机内存，配合 `non_blocking=True` 有助于更高效地向 GPU 传输数据。

<a id="sec-5-4-2"></a>

#### 2. 从预测分数到参数更新

```python
model = DigitMLP().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
epochs = 5
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

def train_step(images, labels):
    optimizer.zero_grad()
    logits = model(images)            # 每张图片对应 10 个分数
    loss = criterion(logits, labels)  # 默认对这批样本的损失取平均
    loss.backward()                   # 计算并累积梯度
    optimizer.step()                  # 使用梯度更新参数
    return loss.detach()
```

例如真实数字是 7，模型给数字 7 的概率是 0.8，这张图片的交叉熵就是 $-\ln(0.8)\approx0.223$。`CrossEntropyLoss` 接收未归一化的 logits 和真实类别编号，内部会计算所需的对数概率，调用前无需再做 Softmax。

**`backward()` 结束时权重还没变，`step()` 才会修改权重。** 基础 SGD 按 $w\leftarrow w-\eta\,\partial L/\partial w$ 更新。AdamW 还会利用历史梯度信息调整更新幅度，并单独处理权重衰减。`detach()` 让返回的损失数值脱离计算图，方便记录。

<a id="sec-5-4-3"></a>

#### 3. 评估、学习率调度和断点恢复

```python
def accuracy(loader):
    model.eval()
    correct = torch.zeros((), device=device, dtype=torch.long)
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            predicted = model(images).argmax(dim=1)
            correct += (predicted == labels).sum()
    return correct.item() / len(loader.dataset)

for epoch in range(epochs):
    model.train()
    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        loss = train_step(images, labels)

    scheduler.step()
    print(f"第 {epoch + 1} 轮，准确率 {accuracy(test_loader):.2%}")
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }, "checkpoint.pt")
```

- `model.train()` 启用训练模式。`model.eval()` 切换到评估模式，关闭 Dropout 等层的训练行为。`torch.no_grad()` 单独控制是否记录梯度计算图。
- `argmax(dim=1)` 从每张图片的 10 个分数里取最大值的下标，再与真实标签逐个比较。
- 学习率决定更新步幅。这里每轮结束调用一次余弦调度器。另一种选择 `StepLR(optimizer, step_size=10, gamma=0.1)` 在每轮调用一次的情况下，每 10 轮将学习率乘以 0.1。

要在某一轮结束后恢复训练，先按原配置创建模型、优化器和调度器，再加载同一个检查点的状态。

```python
ckpt = torch.load("checkpoint.pt", map_location=device, weights_only=True)
model.load_state_dict(ckpt["model"])
optimizer.load_state_dict(ckpt["optimizer"])
scheduler.load_state_dict(ckpt["scheduler"])
start_epoch = ckpt["epoch"] + 1
# 续训时将外层循环改为 for epoch in range(start_epoch, epochs):
```

只保存模型权重就能用于推理。续训还需要知道此前的学习率、优化器的历史状态和进度。如果要精确复现中断前的数据顺序及随机操作，还要保存相应的采样器和随机数状态。

<a id="sec-5-5"></a>

### 5.5 GPU 训练、混合精度和显存

<a id="sec-5-5-1"></a>

#### 1. 模型和数据放在哪里

```text
硬盘中的数据 → CPU 内存中的 batch → GPU 显存中的输入和标签
                                         ↓
                             前向传播、反向传播、更新参数
```

模型通常在训练循环外用 `model.to(device)` 搬到 GPU，再创建优化器。训练时按批搬运输入和标签。遇到设备不匹配，先检查 `next(model.parameters()).device`、`images.device` 和 `labels.device`，再检查 `forward` 中临时创建的索引和掩码。

<a id="sec-5-5-2"></a>

#### 2. autocast 和 GradScaler

自动混合精度（AMP）按算子的特点选择计算精度。矩阵乘法适合用 BF16 或 FP16 加速，部分对精度敏感的运算仍使用 FP32。下面两种写法都是单次训练更新的示例，任选一种替换常规更新。假设已经执行 `model.train()`，模型、输入和标签都在 CUDA 设备上。

在 RTX 5090 上可以先用 BF16。将前向传播和损失计算放进 `autocast`，反向传播放在上下文外。

```python
optimizer.zero_grad()
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = criterion(model(images), labels)
loss.backward()
optimizer.step()
```

FP16 的数值范围较小，$10^{-8}$ 这样的小梯度转换成 FP16 时可能变成 0。`GradScaler` 先放大损失，使反向传播中的梯度也按比例放大，再在更新前还原梯度尺度。如果检测到无穷大或 NaN，它会跳过这次更新并调整缩放系数。BF16 通常不需要这一步。

```python
scaler = torch.amp.GradScaler("cuda")  # 在整个训练循环开始前创建一次

# 下面的操作每批执行一次
optimizer.zero_grad()
with torch.autocast("cuda", dtype=torch.float16):
    loss = criterion(model(images), labels)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

<a id="sec-5-5-3"></a>

#### 3. 如何统计显存

显存里除了参数，还有梯度、优化器状态、为反向传播保存的中间激活和临时计算空间。混合精度可以减少部分激活的占用，训练峰值显存未必减半。

```python
torch.cuda.reset_peak_memory_stats()
loss = train_step(images, labels)
current = torch.cuda.memory_allocated() / 1024**2
peak = torch.cuda.max_memory_allocated() / 1024**2
print(f"当前 {current:.1f} MiB，峰值 {peak:.1f} MiB")
print(torch.cuda.memory_summary(abbreviated=True))
```

`memory_allocated()` 统计当前张量占用，`memory_reserved()` 还包含 PyTorch 缓存分配器保留的空间。重置峰值统计不会释放已占用的显存。比较 FP32 和 BF16 时，用相同模型、批大小和预热步骤，分别在独立进程中测量，避免上一组模型和优化器占用影响下一组。遇到显存不足（OOM），可以先减小单批大小，再用梯度累积维持每次更新的样本数。

<a id="sec-5-6"></a>

### 5.6 用 Profiler 找训练瓶颈

<a id="sec-5-6-1"></a>

#### 1. 测量一次训练更新

先预热几次，避免把第一次调用的初始化开销当成稳定的每步耗时。沿用 5.4 的模型和训练数据，在 GPU 上分别标记取数据、搬运、前向、反向和参数更新。预热和测量都会更新模型参数。

```python
from torch.profiler import ProfilerActivity, profile, record_function

model.train()
batches = iter(train_loader)
for _ in range(3):
    images, labels = next(batches)
    train_step(images.to(device), labels.to(device))

torch.cuda.synchronize()
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
) as prof:
    with record_function("get_batch"):
        images, labels = next(batches)
    with record_function("to_gpu"):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
    optimizer.zero_grad()
    with record_function("forward"):
        loss = criterion(model(images), labels)
    with record_function("backward"):
        loss.backward()
    with record_function("update"):
        optimizer.step()

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
prof.export_chrome_trace("trace.json")
```

<a id="sec-5-6-2"></a>

#### 2. 读懂结果并定位瓶颈

`CPU total` 和 `CUDA total` 分别统计主机侧和设备侧的耗时，`Self CUDA` 排除子操作的耗时，`Calls` 记录调用次数。父子操作会嵌套，CPU 和 GPU 也可以并行工作，不能简单把各行时间相加。结合 `trace.json` 的时间线确认 GPU 在哪个阶段空等。

| 观察到的现象 | 下一步检查 |
|---|---|
| GPU 在取下一批数据时空闲 | 测试不同的 `num_workers` 和预取量，检查解码与预处理速度 |
| CPU 和 GPU 之间频繁拷贝 | 检查循环内的 `.cpu()`、`.to(device)`，尽量让中间结果留在 GPU 上 |
| 每步输出损失时出现等待 | 对 CUDA 张量执行 `loss.item()` 可能需要 CPU 等待结果，降低日志频率后再测 |
| 很多耗时短、调用频繁的 Kernel | 检查启动开销和中间结果读写，尝试算子融合或 `torch.compile` 后复测 |

例如先乘 2、再加 1、再做 ReLU，分开执行时可能将中间张量反复写入和读出显存。融合后有机会让中间值留在寄存器中。这和 [融合交叉熵](#sec-3-8) 减少中间结果读写的思路相同。

<a id="sec-5-7"></a>

### 5.7 把训练循环接到手写 Transformer 上

<a id="sec-5-7-1"></a>

#### 1. 为什么 Decoder 输入和答案要错开一位

以翻译“猫追狗”为例。`BOS` 表示开始，`EOS` 表示结束。为便于说明，假设每个英文单词各对应一个 token。

```text
完整目标序列     <BOS>    cat    chases    dog    <EOS>
Decoder 输入     <BOS>    cat    chases    dog
监督目标          cat     chases   dog     <EOS>
```

第一个位置只能看到 Decoder 输入中的 `<BOS>`，同时通过交叉注意力读取有效的 Encoder 输出，从而预测 `cat`。第二个位置还能看到 `cat`，再预测 `chases`。训练时所有位置可以并行计算，因果掩码限制每个位置能读取的范围。

<a id="sec-5-7-2"></a>

#### 2. 三种注意力掩码和损失里的 PAD

| 机制 | 解决的问题 |
|---|---|
| Encoder 自注意力的长度掩码 | 让有效输入帧忽略补齐的帧 |
| Decoder 自注意力的因果掩码 | 防止当前位置读到后面的目标 token |
| 交叉注意力的长度掩码 | 让 Decoder 查询 Encoder 时忽略补齐的帧 |
| `ignore_index=pad_id` | 计算损失时跳过正确答案为 PAD 的位置 |

之前随机生成的 `(16, 50)` 标签没有预留 PAD 编号。真实数据若在右侧补齐，因果掩码已经挡住有效位置右边的 PAD，仍要在损失中忽略补齐的目标。若在左侧或中间补齐，还需要显式屏蔽 Decoder 中的 PAD 键。`ignore_index` 只影响损失计算。

下面的函数适用于仓库里的 `Transformer`。假设 `tokens` 是包含 BOS、EOS 并在右侧补齐的整数 ID，`pad_id` 是词表中预留的合法编号。调用前先将模型和输入放在同一设备上，用该模型的参数创建优化器。

```python
import torch.nn.functional as F

def train_transformer_step(model, optimizer, features, feat_lens, tokens, pad_id):
    model.train()
    decoder_input = tokens[:, :-1]  # 去掉最后一列
    target = tokens[:, 1:]          # 去掉第一列
    optimizer.zero_grad()
    logits = model(features, feat_lens, decoder_input)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target.reshape(-1),
        ignore_index=pad_id,
    )
    loss.backward()
    optimizer.step()
    return loss.detach()
```

假设整批目标序列为 `(16, 51)`，错位后两份序列都是 `(16, 50)`。词表有 26 项时，模型给出 `(16, 50, 26)` 的 logits。将前两维合并成 `(800, 26)`，对应 `(800,)` 的目标编号。每行做一次 26 分类，最后只对有效目标求平均。

<a id="sec-5-8"></a>

### 5.8 总结和自我检验

| 问题 | 复习要点 |
|---|---|
| `seq_len`、`X_lens` 和隐藏维度如何区分？ | 补齐后的统一长度、每个样本的有效长度、每个位置的特征数 |
| 为什么 `w` 取值为 1 还能求导？ | 1 是当前取值，求导描述在这一点附近改变参数时损失的变化 |
| 怎么知道某层是否参与了损失计算？ | 清空梯度后反向传播，检查 `named_parameters()` 中预期参与训练的参数，区分 `grad is None` 和数值为零的梯度 |
| 训练时最关键的三步是什么？ | `zero_grad()` 清除旧梯度，`backward()` 计算梯度，`step()` 更新参数 |
| 评估时为什么同时用 `eval()` 和 `no_grad()`？ | 前者切换层的运行模式，后者关闭梯度记录 |
| 如何恢复训练？ | 恢复模型、优化器、调度器和训练进度 |
| GPU 显存不足或训练速度慢怎么查？ | 先测峰值显存，用 Profiler 区分加载、传输、计算和同步开销 |
| 如何用已知的整句答案训练下一词预测？ | 输入和目标错开一位，使用因果掩码，损失忽略 PAD |

参考资料包括 [自动微分](https://docs.pytorch.org/docs/stable/notes/autograd.html)、[自动混合精度](https://docs.pytorch.org/docs/stable/amp.html) 和 [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html)。
