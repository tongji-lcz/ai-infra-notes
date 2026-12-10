## 一.前置基础

### 1.核心理念

明确一个观点，所有的优化都是在计算、通信和显存的不可能三角中做取舍，学习时候始终要记住，这个技术牺牲了什么，换取了什么

### 2.编程语言基础

#### 2.1 三层语言

编排层Python、Shell，系统层C/C++，设备层CUDA C++，Triton，AI infra工程师最重要的语言能力是沿调用链跨层追踪问题

#### 2.2 常见命令工具箱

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

#### 2.3 python脚本到工程

1.Python 变量更准确的说法是“**名字绑定到对象**”，写函数时自问一句：我这个函数是“改造了传进来的东西”，还是“做了个新东西返回出去”？这两者的语义完全不同，接口设计时要想清楚

2.常见不可变对象包括 `int`、`float`、`bool`、`str`、`bytes` 和元素均不可变时的 `tuple`；常见可变对象包括 `list`、`dict`、`set` 和大多数自定义实例。

3.|表示联合类型，int|string表达的是，int和string类型都可以

4.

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

5.深拷贝和浅拷贝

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

6.Python 按 LEGB 顺序查找名字：Local（当前函数内部，函数参数、函数里赋值的变量）→ Enclosing（外层函数，闭包，内层函数看到外层函数的变量）→ Global（模块）→ Builtins（内置）。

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

7.Python 的特殊方法让对象接入语言协议。例如，实现 `__len__` 后可调用 `len(obj)`，实现 `__iter__` 后可被 `for` 遍历。

8.@表示装饰器，@dataclass是类装饰器，@classmethod是方法装饰器，让方法的第一个参数变成类本身

**`@dataclass` 是「自动写代码」的机器**（省掉手写 `__init__`/`__repr__`/`__eq__`）； **`@classmethod` 是「把第一个参数换成类」的开关**（省掉先造实例才能调用的麻烦）。

9.迭代器和生成器：按需生产数据

yield是生成器函数，iterator是迭代器，生成器函数是编写迭代器的简介方式，**函数体内只要出现 `yield`，整个函数就变成生成器函数**——不管你调多少次，它都不会像普通函数那样直接跑完返回结果。

10.**装饰器就是一个普通函数：接收一个可调用对象，返回另一个可调用对象。** `@` 只是语法糖。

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

11.上下文管理器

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

12.@dataclass是类装饰器，给类嵌入了三个特殊函数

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

#### 2.4 python并发与性能分析 

1.并发并行

**并发（concurrency）**：多个任务在同一时间段内推进；

**并行（parallelism）**：多个任务在同一时刻真正执行。

2.GIL是一个进程级别的互斥锁，CPython用来保护自己内部状态，同一进程中，通常只有一个线程能同时执行 Python 字节码，字节码是编译之后的给python虚拟机看的指令序列，CPython 是这门语言最主流的实现

```
进程（独立内存）
├── 线程 A ──┐
├── 线程 B ──┼──→ 抢同一把 GIL ──→ 同一时刻只有一个能执行字节码
└── 线程 C ──┘
```

Python CPU 密集是说时间花在 CPython 虚拟机**逐条 dispatch 字节码**上。GIL 全程被占着 → 多线程 = 0 加速

GIL并不是让多线程没用，脑子里需要知道，什么情况下线程会失效、什么情况下不会

判断一个 Python 程序能不能靠多线程提速，只需要问一句：这段时间里，线程是在“跑 Python 字节码”，还是在“等”或者“跑 C 代码”？ 前者不能并行，后两者可以。

3.多进程：绕开GIL，但是数据搬运有成本

多进程的本质是花钱购买真正的并行能力： GIL 收的是“并行税”（同进程内线程没法同时跑 Python 代码），多进程免了这笔税；但每次跨进程都要付“搬运费”。 只有当“计算量 ≫ 搬运量”时，多进程才划算。

多进程的主要成本包括：

- 创建进程和独立解释器
- 参数与返回值的序列化/反序列化；
- 复制或映射内存
- 进程间通信与同步

`if __name__ == "__main__":` 对使用 `spawn` 启动子进程的平台尤其重要，可避免子进程重新导入模块时递归创建新进程，守卫，避免再次执行创建进程池

4.asyncio：协作式I/O并发，用事件循环调度协程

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

5.正确做基准测试

**性能数字只有在测量方法正确时才有意义**，别只测一次、别把初始化算进去、别在异步系统上用 CPU 计时器直接当执行时间——**先定义清楚你测的是什么，再让测量方式配得上这个定义**

6.从慢定位到具体代码的顺序

建议按由粗到细的顺序：

1. **端到端计时**：确认回归真实存在；
2. **阶段计时**：区分数据、计算、通信和保存；
3. **函数级 profiling**：用 `cProfile` 找累计耗时高的函数；
4. **行级/采样 profiling**：进一步定位热点行或原生调用栈；
5. **内存 profiling**：用 `tracemalloc` 等工具找 Python 分配增长；
6. **GPU profiling**：进入 PyTorch Profiler、Nsight Systems/Compute 等专用工具。

7.python性能优化的优先级

①先改算法复杂度和数据结构；

②减少不必要的 I/O、复制和序列化；

③把细粒度 Python 循环改成批处理/向量化原生算子；

④减少 Python 与 C++/GPU 边界的频繁往返；

⑤确认热点后，再写 C++、CUDA 或 Triton 扩展。

#### 2.5 C/C++：内存、生命周期与资源管理

1.值、地址、指针与引用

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

2.数组、指针与连续内存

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

3.矩阵，内存是一维的，"二维矩阵"只是我们脑补出来的形状。矩阵在内存里实际是一行接一行平铺存储的（行主序，row-major，C/C++/NumPy/PyTorch 默认）

![image-20261127003742559](./assets/image-20261127003742559.png)

**`offset = row × N + col` 把二维坐标换算成一维内存地址**；记住两件事就够了：① CUDA 里只有扁平指针，必须手算它；② 按行连续访问快、跨列跳跃访问慢，这条规律贯穿缓存、合并访存和 tensor 布局。

GEMM、卷积、Attention 的 kernel 里，全都在做 `row * N + col` 这类地址计算，以及更一般的形式 `row * ld + col`（`ld` = leading dimension，因为矩阵可能只是大矩阵里切出来的一块子矩阵）

4.RAII，资源获取就是初始化，在构造时获取资源，在析构时释放资源 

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

5.智能指针和所有权

```c++
auto unique = std::make_unique<Buffer>(1024);
// 完全等价于：
std::unique_ptr<Buffer> unique = std::make_unique<Buffer>(1024);

//auto的作用是让编译器在编译期从初始化表达式推出类型，然后当成你手写了这个类型
```

C++中所有权必须显示表达出来，如果所有权没有共享需求，不要使用 `shared_ptr`。“避免思考所有权”不是共享所有权的合理理由。

6.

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

7. undefined behavior，UB

```c++
std::vector<int> values(4);
values[4] = 1;  // 越界，未定义行为，指向了第五个元素，然后赋值为1

//和java巨大的差异
std::vector<int> a(4);          // size=4,  4 个元素，下标 0~3
std::vector<int> b; b.reserve(4); // size=0,  一个元素都没有，容量 4
//java 中 new ArrayList<>(4) 是“容量 4、元素 0 个”，reserve(n) 表示“先申请能放下 n 个元素的内存，但一个元素都还没创建
```

#### 2.6 C++编译、链接、模板与构建系统

1.从源代码到可执行文件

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

2.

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

3.模板：编译期的代码生成器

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

4.举个例子说明一下编译和链接的区别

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

5.STL容器与迭代器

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

6.最小CMake项目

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

7.高性能并发优化前，首先保证正确性，并使用 ThreadSanitizer 等工具检查数据竞争。

互斥锁保证临界区互斥，原子类型适合简单共享状态，条件变量用于等待状态变化。不要把 `volatile` 当作线程同步工具；它不提供原子性或线程间 happens-before 关系。

原子性就是说一个操作要么全部完成，要么完全没发生，中间状态别人看不见

#### 2.7 Python与C++互操作

1.跨语言并不自动变快。一次调用要做参数检查、类型/布局转换、可能的数据复制和异常翻译。如果每个元素都跨一次边界，绑定开销可能完全吞掉原生计算收益。理想接口通常传递一个批次或连续缓冲区。

2.核心原则是跨语言边界不要转移所有权，谁分配，谁释放

3.`pybind11`：自然地绑定 C++ 接口

绑定可以写得很自然，但边界上要核对的事反而更多了

|              | 6.2 `ctypes`                | 6.3 `pybind11`                          |
| ------------ | --------------------------- | --------------------------------------- |
| 干什么       | **调用别人已经编好的 C 库** | **把你自己的 C++ 变成一个 Python 模块** |
| 需要编译吗   | ❌ 直接加载 `.so`            | ✅ 要编译扩展                            |
| 能暴露什么   | 只有 C ABI（函数、POD）     | **函数、类、方法、异常、STL、numpy**    |
| 谁做类型转换 | 你手写 `argtypes`（运行时） | 编译器（**编译期**生成转换代码）        |

4.什么是零拷贝

零拷贝指的是“传地址、不传数据”：共享同一块内存，而非复制一份，让两个组件看同一块内存，而不是各存一份

它要求双方对以下契约达成一致：

```c++
地址 + 元素类型 + 形状 + 步长 + 设备 + 生命周期 + 可变性
```

#### 2.8 linux基础

1.文件目录文本流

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

2.引号、变量与退出码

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

3.权限模型

```bash
ls -l script.sh
# -rwxr-x---  owner group ... script.sh

chmod u+x script.sh          # 给所有者增加执行权限
chmod 640 config.yaml        # owner: rw, group: r, other: none

# u+x是chmod的符号模式，含义是给user增加execute权限，u代表所有者，+代表增加，x代表执行

# 640 chmod的八进制数字模式，三位分别对应所有者/组/其他，r=4 w=2 x=1，6=4+2，所以权限分别是读+写，只读和无权限
```

r/w/x 对文件分别表示读、写、执行；对目录则表示列出名称、修改目录项、穿越目录。权限问题先用 ls -l、id 和父目录权限定位，不要习惯性 chmod 777

4.linux进程的处理原则：

①优先使用 `SIGTERM`，让程序有机会保存 checkpoint、释放共享资源和刷新日志。`SIGKILL` 无法被捕获或清理

②长期远程任务可使用 `tmux` 或集群调度系统，而不是仅依赖 SSH 终端：

```bash
tmux new -s train
# Ctrl-b d：退出但保持会话
tmux attach -t train
```

③常见的命令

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

5.环境变量：环境变量由父进程传给子进程。修改 `~/.bashrc` 不会神奇地改变已经运行的终端、IDE 或服务。环境变量在进程创建的那一刻被“快照”复制，之后父进程再改，子进程也看不到。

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

6.调试原生程序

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

#### 2.9 环境隔离和GPU软件栈

1.环境隔离就是让每个项目用自己的依赖。 比如项目 A 需要某个库的旧版，项目 B 需要新版。两个项目各用一个环境，就可以各自安装所需版本，切换项目时激活对应的环境。`venv`、conda 和容器的区别在于，它们能管到哪一层。

**补充**：

1. pip是python的包安装工具，负责安装不同的包，例如 python -m pip install numpy，始终用 `python -m pip` 可以减少“运行的是 A 环境的 Python，却调用 B 环境的 pip”这类混淆。
2. 解释器自始至终都只有一个，虚拟环境调用的也是外部的解释器，当我们用本地的py 3.12创建多个虚拟环境时，即使他们的第三方库不同，但是解释器也是一个
3. `-m` 让前面的 `python` 找到指定的模块，并把它当作程序执行。你看到的两条命令用的是同一个规则，例如python -m pip install numpy的含义是运行 pip，把 install numpy 交给它处理。
4. `venv` 从你已有的 Python 出发，conda 可以把 Python 本身作为依赖装进环境。

2.容器不是虚拟机

**Docker 容器可以带着自己的应用和依赖运行，同时借用宿主机的内核和 GPU 驱动**，GPU 容器通常仍使用**宿主机 NVIDIA 驱动**，再通过 NVIDIA Container Toolkit 把设备和驱动库暴露给容器

把宿主机的当前目录挂载到容器里的 `/workspace` 后，**在容器里改这个目录里的文件，宿主机上的文件也会跟着改**。这和 GPU 的例子一样，都是在说明容器可以访问启动时明确提供给它的宿主机资源。

3.GPU软件栈，四个层级

 **GPU 工作、运行现成的 PyTorch 算子、编译自己写的 CUDA 代码，分别靠哪一层软件。** 平时这几层都容易被笼统地叫作「CUDA」，但是要学会区分

| 组件                      | 它负责什么                                                   |
| ------------------------- | ------------------------------------------------------------ |
| **NVIDIA Driver**         | 让操作系统和应用能使用 GPU。上一节容器借用的就是宿主机上的这套驱动。 |
| **CUDA Toolkit**          | 写和编译 CUDA 程序用的开发工具包。里面有 `nvcc`、头文件、调试和性能分析工具。 |
| **CUDA Runtime 和数学库** | 程序运行时用到的组件。比如 `cudart` 提供分配显存、启动 GPU kernel 的接口，cuBLAS 提供矩阵乘法等运算。 |
| **cuDNN**                 | 面向深度学习算子的独立加速库，比如提供卷积实现。             |

4.GPU环境诊断顺序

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

#### 2.10实战案例：给python添加一个C++算子

下面用 `pybind11` 实现逐元素缩放，完整走过源码、构建、导入和验证。这个例子只为了展示跨语言链路；真正的数值计算应优先使用成熟向量化库。

**这一小节回答的是，怎样把一个 C++ 函数做成 Python 可以 `import` 并调用的模块？**



------

一些记录问题

1. CMake 是什么？`CMakeLists.txt` 每行在做什么？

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

2. `PYBIND11_MODULE` 这段在做什么？

**它把已经写好的 C++ 函数 `scale` 注册成 Python 能调用的 `fast_scale.scale`。**

- **`PYBIND11_MODULE(fast_scale, module)`** 是 `pybind11` 提供的 C++ 宏。第一个参数 `fast_scale` 是 Python 里的模块名。第二个参数 `module` 是大括号里可以使用的 C++ 变量，代表正在初始化的 Python 模块。
- **`module.def("scale", &scale, ...)`** 在模块里注册一个函数。`"scale"` 是给 Python 用户看的函数名，`&scale` 是 C++ 函数 `scale` 的地址，告诉绑定代码实际该调用哪个函数。
- **`pybind11::arg("input")` 和 `pybind11::arg("factor")`** 给第一个和第二个参数取名字。这样 Python 里除了按位置传参，还可以写 `input=` 和 `factor=`。

所以，Python 加载模块时会先完成注册。等你调用下面这行时，才会执行 C++ 里的乘法循环。

```
import fast_scale

fast_scale.scale(input=[1.0, 2.0], factor=2.0)  # [2.0, 4.0]
```

3. NumPy 是什么？

**NumPy 是 Python 的数值计算库。** 它的核心类型 `ndarray` 可以表示一维向量、二维矩阵和更高维的数组。比如把一组数全部乘以 2，可以直接写 `np.array([1.0, 2.0, 3.0]) * 2`。

教程提到 NumPy，是因为它的数值数组有明确的元素类型和数据布局。将来如果把接口改成接收一块连续的 NumPy 数组，C++ 可以直接读取这块数据，省下把 Python 列表逐个转换成 `std::vector` 的开销。

5. `sys.path.insert(0, "build")` 在做什么，build来自于哪里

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



### 3.数学基础

#### 3.1 前置

看到公式能立刻回答三个工程问题，**张量是什么形状、需要多少计算和存储（代价）、怎样实现才稳定**。

#### 3.2 线性代数

1.什么是张量，shape，索引，stride

在 AI Infra 里，可以先把**张量理解成按若干个轴排列的一组数**。有几个轴，就是几维张量。每个轴的长度合起来，就是它的形状 `shape`，标量、向量和矩阵都可以看作张量，举例说明

一个2*3矩阵 `[[1, 2, 3], [4, 5, 6]]`，这个就是一个二维的张量，只是写成了一行，他就是一个2行3列的矩阵

**`stride`（步长）说的是：某个轴的索引加 1，内存位置要移动多少。** `shape` 告诉你每个轴有多长，`stride` 告诉你沿着那个轴怎么找下一个元素，这里的stride是（3，1），行的步长是3，列的步长是1

2.什么是广播

广播：做逐元素运算时，两个张量怎么把元素配对。 形状相同时，相同位置的元素直接配对。形状不同时，如果**满足对齐规则**，就可以广播，也就是在计算中重复使用较短轴上的数据

从尾部维度向前对齐时，每对维度必须满足：

1. 两者大小相等；或
2. 至少一个大小为 1；或
3. 某一方不存在该维度。

3.点积

Attention 用 Query 与 Key 的点积衡量匹配程度；Embedding 检索常用归一化后的点积近似余弦相似度

------

如果向量范数接近 0，分母会不稳定，工程实现通常加一个很小的 ϵ

什么是范数，**范数是衡量向量大小的一种方式**。这里用的 **L2 范数**就是箭头的长度。比如 \(y=(3,4)\)，

![image-20261205175201859](./assets/image-20261205175201859.png)

4.Batched Matrix Multiplication

![image-20261205174028969](./assets/image-20261205174028969.png)

前两维 是 batch 维，每个 `(batch, head)` 独立执行一个矩阵乘法。不要把“高阶张量乘法”想得过于神秘，它通常只是对最后两维做矩阵乘法，前面的维度负责批处理和广播。

5.**仿射变换就是先做线性变换，再加一个固定的偏移。** 神经网络里常写成 \(y=Wx+b\)。

6.**低秩近似**：如果一个大矩阵的主要信息集中在少数几个独立方向上，就有机会用两个更小的矩阵相乘来近似它，从而减少存储和计算

![image-20261205174848415](./assets/image-20261205174848415.png)

7.SVD 奇异值分解

![image-20261208215830345](./assets/image-20261208215830345.png)

------

理解一下这句话：SVD 本身也有计算和内存成本。大型模型权重的实际压缩通常使用截断、随机化算法或直接训练低秩因子，而不是对所有巨大矩阵做完整 SVD。

这句话在讲：**如果最后只想保留最重要的 10 个方向，可以把计算集中在这 10 个方向上。** 完整 SVD 会先把大矩阵的所有奇异值和对应方向都算出来。矩阵越大，这一步花的时间和内存就越多。

假设有一个 \(1000\times1000\) 的权重矩阵 \(W\)，你想把它近似成秩为 10 的矩阵。这句话提到三种做法：

- **截断**。用能直接求前 10 个奇异分量的算法，只算最重要的那部分。
- **随机化**。用少量随机向量去探测 \(W\)，估计它最重要的方向，再在一个小得多的矩阵上做分解。它可以和截断一起用。
- **直接训练低秩因子**。从训练设置上就把这层权重写成两个小矩阵的乘积 \(W\approx PQ\)，然后直接训练 \(P\) 和 \(Q\)。

第三种可以具体算一下。原来的 \(W\) 有 **100 万个数**。如果用 \(1000\times10\) 的 \(P\) 和 \(10\times1000\) 的 \(Q\) 来近似它，只需要保存 **2 万个数**。这就是「低秩」能省存储的原因。至于保留 10 个方向够不够，就看这个近似在模型上会损失多少效果。

8.LoRA（低秩适配）的低秩更新

**微调大模型时，可以只训练两个小矩阵，用它们给原来的权重加上一份修正。** 这个方法叫 **LoRA（低秩适配）**

![image-20261205182306029](./assets/image-20261205182306029.png)

4096 维输入 → A → 16 维 → B → 4096 维修正

修正分支要经过中间这 16 维，所以 \(BA\) 的秩最多是 16，这里里的 \(r=16\) 就是中间维数，\(\alpha/r\) 是调节修正幅度的系数。如果让这层的全部权重参与微调，需要训练 \(4096^2\) 个数。用 LoRA，只需训练两个小矩阵里的 \(2\times4096\times16\) 个数，约是前者的 0.78%。这个比例说的是这一层的可训练参数。原权重 \(W_0\) 仍然要存放，也仍然参与前向计算。

#### 3.3分块矩阵与GEMM

1.归约维K就是矩阵乘法中间维度，也就是算出矩阵乘法最后的结果中的一个元素，最少需要多少对元素相乘后相加，把K个乘积加成一个数，就是归约

比如 A 的第一行是 `[1, 2, 3]`，B 的第一列也是 `[1, 2, 3]`。这里 \(K=3\)，所以输出左上角是：

\[ C_{00}=1\times1+2\times2+3\times3=14 \]

把刚才的 \(K=3\) 切成「前两个」和「最后一个」，就可以先算 \(1\times1+2\times2=5\)，再算 \(3\times3=9\)，最后把它们加成 \(14\)。

放到整个矩阵上也是一样。**沿 \(M\) 或 \(N\) 切，是把输出划成不同的块。沿 \(K\) 切，是把同一个输出块的计算分成几段来累加。** 这样 GPU 就可以每次搬入一小块 A 和 B，在片上重复使用这些数据，等所有 \(K\) 段都加完，再把输出块写回显存。

2.GEMM

GEMM就是通用矩阵乘法，如果 \(A\) 的形状是 \((M,K)\)，\(B\) 的形状是 \((K,N)\)，结果 \(C\) 就有 \(M\times N\) 个元素。**每个输出元素都要沿 \(K\) 做一次点积**。按每一步一乘一加计，整个 GEMM 大约需要 \(2MKN\) 次浮点运算。

**矩阵乘法的速度既取决于做多少次乘加，也取决于要从显存搬多少次数据。**

比如算 \(C[0,0]\) 和 \(C[0,1]\) 时，两次都要用 **A 的第 0 行**。算 \(C[0,0]\) 和 \(C[1,0]\) 时，两次都要用 **B 的第 0 列**。如果每次算一个输出都回显存重新取数据，相同的数就会被反复搬运。

所以上一小节讲了分块，**把一小块 A 和 B 搬到 GPU 片上，让多个输出元素共用它们**。每个输出的中间和可以留在寄存器里，等 \(K\) 方向全部累加完，再把结果写回显存。要算的乘加仍然是那些，省下来的是重复搬数据的开销

3.算数强度，理想情况下FP16 GEMM 每个输入矩阵只从 HBM 读一次，输出写一次

**FP16 是一种用 16 个二进制位存储一个数的浮点格式**，也叫半精度浮点数。因为 8 位等于 1 字节，**每个 FP16 元素占 2 字节**。这就是 3.3 算显存读写量时，分母里那个 `2` 的来源。

沿用前面的例子，\(A\) 是 \(2\times3\)，\(B\) 是 \(3\times2\)，算出的 \(C\) 是 \(2\times2\)。如果三个矩阵都用 FP16 存储，并假设 **A、B 各读一遍，C 写一遍**：

- **计算量**约是 \(2\times2\times3\times2=24\) 次浮点运算。第一个 `2` 来自每一步一乘一加。
- **显存读写量**是 \((6+6+4)\times2=32\) 字节。这里的 `2` 来自每个 FP16 元素占 2 字节。

所以这个例子估算出的算术强度是 **\(24/32=0.75\) FLOP/字节**。实际运行还要看数据被重复读了多少次。

4.

GEMM 分块时，一块矩阵数据该切多大。 块大一些，搬进 GPU 片上的数据往往能被更多输出元素复用。块太大，又可能占用太多共享内存和寄存器，导致 GPU 同时能处理的线程组变少。

![image-20261206130830704](./assets/image-20261206130830704.png)比如，假设用一个 thread block 算一块 \(16\times16\) 的输出 tile，每个线程负责一个输出元素。那这个 block 就有 **256 个线程**，分成 **8 个 warp**，由同一个 SM 调度执行。资源够用时，一个 SM 还能同时容纳多个 block

tile 选择是在数据复用、占用率、指令效率和形状适配之间折中。假设把输出 tile 加大，一批搬进来的 A、B 数据就可能供更多输出元素使用，省下重复读显存的时间。同时，每个 block 可能要占用更多共享内存，保存更多中间结果。假如一个 SM 原本能容纳四个这样的 block，改大后只能容纳两个，那么有线程在等数据时，SM 可切换去执行的其他 warp 就可能更少。

5.**矩阵尺寸除不尽 tile 大小时，最后那块该怎么处理。** 这块装不满的 tile 就叫**尾块**。

比如输出矩阵有 **10 列**，每个 tile 负责 **4 列**。前两块各算 4 列，最后一块只剩 2 列。

```
输出列编号  [0  1  2  3]  [4  5  6  7]  [8  9  ·  ·]
                                         └── 尾块 ──┘
```

有两种常见处理方式：

- **加边界判断或掩码（mask）**。最后一块只读写第 `8`、`9` 列对应的有效位置，防止访问越界。
- **补齐（padding）**。把右侧输入矩阵 \(B\) 从 10 列补到 12 列，新加的两列填 `0`。这样每块都可以照常算 4 列，最后取输出的前 10 列。

**掩码多了边界处理，补齐多了存储和计算。** 所以有的 GEMM 实现会给尺寸刚好对齐的输入走快路径，遇到尾块再用能处理边界的通用路径。

6.同一个矩阵乘法，换一种分块或累加顺序，浮点结果可能会有差异，浮点加法不严格满足结合律，回到 GEMM，每个输出元素都要沿 \(K\) 把许多乘积加起来。**改变 tile 的大小，可能就改变了哪些乘积先加、哪些后加**。因此，验证优化版 GEMM 时，通常会用与数据精度相匹配的**误差容限**来判断结果是否足够接近。

#### 3.4概率论

1.链式法则

![image-20261206132510022](./assets/image-20261206132510022.png)

2.方差衡量一组数围绕着平均数有多分散，期望就是按概率加权取平均，对任意随机变量 \(Y\)，它的方差是「它与**自己的期望**之差的平方

![image-20261206133446541](./assets/image-20261206133446541.png)

![image-20261206151215332](./assets/image-20261206151215332.png)

协方差衡量两个变量共同变化，**协方差看两个变量怎么一起偏离各自的均值**

3.无偏样本方差

大大大前提是什么，抽样的均值不是整体所有元素的真实均值，因为你只抽了一部分，所以当我们用样本的均值代替了真实的均值之后，平方差总和的期望从 \(n\sigma^2\) 降到了 \((n-1)\sigma^2\)，这也就是无偏样本方差

**补充**：需要充分理解推导过程

![image-20261206152119528](./assets/image-20261206152119528.png)

4.最大似然和负对数似然

怎么把「模型应该给正确答案更高的概率」写成一个训练目标

①什么是最大似然

沿用 4.2 的例子，假设训练数据告诉我们，前文是 `我 想`，正确的下一个 token 是 `吃饭`。一组模型参数给 `吃饭` 的概率是 `0.8`，另一组只给了 `0.2`。对这条训练数据来说，前一组参数让真实答案更可能出现。

有很多条训练样本时，就把模型给每条真实答案的概率乘起来。最大似然就是找一组参数 \(\theta\)，让这个乘积尽可能大，**数据是给定的，我们在比较不同的模型参数。**

②为什么训练时写成「负对数似然」？

许多个小于 `1` 的概率相乘，结果容易小到计算机表示不了。取对数可以把连乘变成相加，而且原来概率乘积越大，取完对数也越大。再加一个负号，就把「越大越好」变成了训练里常写的「损失越小越好」：

\[ \mathcal L_{\mathrm{NLL}}=-\sum_i\log p_\theta(y_i\mid x_i). \]

回到 `吃饭` 的例子，给正确答案 `0.8` 的概率，损失是 \(-\log 0.8\approx0.22\)。只给 `0.2`，损失就是 \(-\log 0.2\approx1.61\)。给真实答案的概率越高，这条样本产生的损失越小。

#### 3.5 Softmax、交叉熵和KL散度

1.什么是logits，logits就是模型给每一个候选token打的原始分数，可以为负，也不要求和为1，Softmax 负责把这些分数转成加起来等于1的概率。

Softmax先对每个分数取指数，再除以所有指数的和。这样分数最高的候选仍排第一，所有候选的概率加起来是1，Softmax 对统一平移不敏感，因为分子分母都会乘以相同的指数，这个性质正是稳定实现的依据

![image-20261206155107225](./assets/image-20261206155107225.png)

![image-20261206155127269](./assets/image-20261206155127269.png)

`log_softmax` 用稳定的方式直接算这个结果，能避免极小的概率先被舍入成 `0`，再遇到 \(\log 0\)

2.温度参数决定了概率有多集中，温度改变的是采样分布，不等于修改模型权重，工程实现应先缩放 logits，再应用稳定 Softmax，并谨慎处理非常小的温度

3.交叉熵、信息熵和KL散度

①交叉熵计算，交叉熵看模型给目标答案分配了多少概率，举个例子来说明这个计算

![image-20261206160133529](./assets/image-20261206160133529.png)

![image-20261206160228958](./assets/image-20261206160228958.png)

②信息熵，信息熵看一个分布自身有多不确定。如果三个候选都是 \(1/3\)，熵比较高。如果概率几乎都集中在 `吃饭`，熵就低。

![image-20261206160453433](./assets/image-20261206160453433.png)

③KL散度，KL 散度比较两个分布。\(D_{\mathrm{KL}}(q\|p)\) 衡量用模型分布 \(p\) 描述目标分布 \(q\) 时，多出来的代价。两个分布相同时 KL 为 `0`，**交换顺序通常会得到不同的值**

\[ D_{\mathrm{KL}}(q\|p)=\sum_i q_i\bigl(\log q_i-\log p_i\bigr) \]

![image-20261206160739111](./assets/image-20261206160739111.png)

训练数据给出的 \(q\) 固定，所以降低交叉熵，也就是在降低这部分 KL 散度。

4.困惑度PPL-Perplexity

把一段文本里每个真实 token 的 NLL （负对数似然，用于衡量损失）取平均，再取指数，就是困惑度

假设给定前文「我想」，真实后续有两个 token，分别是 `吃饭` 和 `。`。

| 预测时给定的前文 | 真实的下一个 token | 模型给它的概率 | 这一 token 的 NLL          |
| ---------------- | ------------------ | -------------- | -------------------------- |
| `我想`           | `吃饭`             | \(0.5\)        | \(-\ln 0.5\approx0.693\)   |
| `我想吃饭`       | `。`               | \(0.125\)      | \(-\ln 0.125\approx2.079\) |

整段的 NLL 是两步相加。算困惑度时，先除以 token 数得到平均 NLL，再取指数：

\[ \text{平均 NLL}=\frac{\ln 2+\ln 8}{2}=\ln 4, \qquad \text{困惑度}=e^{\ln 4}=4. \]

困惑度为 4，可以直观理解为：模型在这段文本上的平均预测难度，相当于每一步都在 4 个等概率的候选里猜

5.Top-k和Top-p采样

模型输出分布之后，解码策略决定了如何选择token

还是用 `[66.5%, 24.5%, 9.0%]` 这组概率：

- **Greedy** 直接选概率最大的 `吃饭`。
- **Top-k** 按**候选数量**筛选。比如 \(k=2\)，就保留 `吃饭` 和 `睡觉`。
- **Top-p** 按**累计概率**筛选。比如阈值设成 `90%`，从高到低累加。`吃饭` 一项只有 `66.5%`，加上 `睡觉` 后达到 `91.0%`，于是保留这两个。

Top-k 和 Top-p 保留候选后，会把剩余概率重新归一化到和为 `1`，再从中抽出下一个 token

#### 3.6微积分与反向传播

1.jacobian和hessian

首先明确一个概念，在当前位置走同样长的一小步，沿负梯度走，损失降得最快

如果同一个模型一次处理输入 `2` 和 `3`，就有两个预测值 \((2w+b,\ 3w+b)\)。**Jacobian 把「每个输出对每个参数的偏导」排成一张表**：

\[ J=\begin{bmatrix}2&1\\3&1\end{bmatrix}. \]

行对应两个输出，列对应 \(w,b\)。比如左下角的 `3` 表示，第二个输出对 \(w\) 的变化率是 `3`。

------

**梯度告诉你函数现在的斜率，Hessian 告诉你这些斜率本身会怎么变。** 「标量函数」指的是**输出只有一个数**，输入可以有多个。

换一个例子，设 \(f(u,v)=u^2+uv+3v^2\)。先分别对 \(u\) 和 \(v\) 求一次偏导，得到梯度：

\[ \nabla f=(2u+v,\ u+6v). \]

现在把**这两个斜率**分别再对 \(u\) 和 \(v\) 求导，得到 Hessian：

\[ H= \begin{bmatrix} \frac{\partial(2u+v)}{\partial u} & \frac{\partial(2u+v)}{\partial v}\\[4pt] \frac{\partial(u+6v)}{\partial u} & \frac{\partial(u+6v)}{\partial v} \end{bmatrix} = \begin{bmatrix} 2&1\\ 1&6 \end{bmatrix}. \]

挑右上角的 `1` 来看。它回答的是**改变 \(v\) 时，\(u\) 方向的斜率怎么变**。比如固定 \(u=1\)，把 \(v\) 从 `2` 调到 `2.1`，那么 \(u\) 方向的斜率 \(2u+v\) 就从 `4` 变成 `4.1`。输入 \(v\) 增加 `0.1`，斜率也增加 `0.1`，变化率就是 `1`。这就是 Hessian 里一项二阶偏导的具体含义。

2.理解一下前向和反向，不同路径梯度相加的概念

①网站的例子是 \(a=xy,\ b=a+x,\ L=b^2\)。

- **前向算数值**。从已经知道的 \(x,y\) 出发，依次算 \(a,b,L\)。例如 \(x=1,\ y=2\)，就得到 \(a=2,\ b=3,\ L=9\)。
- **反向算梯度**。从最后的损失 \(L\) 往回算，问「\(b\)、\(a\)、\(x\)、\(y\) 各动一点，最终的 \(L\) 会怎么变？」第一步是 \(\partial L/\partial b=2b\)，因为 \(L=b^2\)。

②梯度相加![image-20261206173514222](./assets/image-20261206173514222.png)

3.线性层的反向传播

把标量例子换成批量矩阵，就是 \(Y=XW+b\)。假设后面的计算已经传回了损失对 \(Y\) 的梯度 \(G\)，这一层可以算出：

| 要算的梯度        | 怎么算                     | 用在哪                       |
| ----------------- | -------------------------- | ---------------------------- |
| 输入 \(X\) 的梯度 | \(GW^\top\)                | 继续传给前一层               |
| 权重 \(W\) 的梯度 | \(X^\top G\)               | 交给优化器更新权重           |
| 偏置 \(b\) 的梯度 | 沿 batch 维把 \(G\) 加起来 | 因为每条样本都用了同一个偏置 |

------

**沿 batch 维把 \(G\) 加起来，就是把不同样本的梯度按列相加。** 每一行是一条样本，每一列对应一个输出特征。加完后，每个输出特征留下一个数，正好对应一个偏置。

沿用之前的输入 `2` 和 `3`。现在让同一个线性层对每条输入都输出 **3 个数**：

\[ X=\begin{bmatrix}2\\3\end{bmatrix},\qquad W=\begin{bmatrix}4&1&2\end{bmatrix},\qquad b=\begin{bmatrix}1&2&3\end{bmatrix}. \]

算 \(Y=XW+b\) 时，**两行都加同一个偏置 \(b\)**：

\[ Y= \begin{bmatrix} 2\times4+1 & 2\times1+2 & 2\times2+3\\ 3\times4+1 & 3\times1+2 & 3\times2+3 \end{bmatrix} = \begin{bmatrix}9&4&7\\13&5&9\end{bmatrix}. \]

假设后面的计算已经传回了损失对 \(Y\) 的梯度：

\[ G=\frac{\partial L}{\partial Y} =\begin{bmatrix} 1&2&3\\ 4&5&6 \end{bmatrix}. \]

看第一列。第一个偏置 \(b_1\) 同时加到了两条样本的第一个输出上。**\(b_1\) 增加一点，这两个输出就各增加同样多**。第一条样本给 \(b_1\) 的梯度贡献是 `1`，第二条是 `4`，所以 \(b_1\) 的梯度就是 `5`。这和 6.5 一样，**同一个变量通过多条路径影响损失，各条路径的贡献要相加**。

三列分别这样算，就得到：

\[ \frac{\partial L}{\partial b} =\begin{bmatrix}1+4 & 2+5 & 3+6\end{bmatrix} =\begin{bmatrix}5&7&9\end{bmatrix}. \]

**权重梯度** \(X^\top G=[14,19,24]\) 交给优化器，**输入梯度** \(GW^\top=[12,33]^\top\) 则可以继续传给上一层。

4.Softmax + 交叉熵的简洁梯度

损失有很多的表达方式，这里介绍非常重要的交叉熵损失

**交叉熵损失 \(L\) 对每个 logit \(z_i\) 的梯度**。结果 \(p_i-y_i\) 里的两项，分别来自 Softmax 的归一化和正确答案的标签。

设正确类别是第 \(t\) 个，\(z_i\) 是第 \(i\) 个候选的 logit。Softmax 给正确类别的概率是：

\[ p_t=\frac{e^{z_t}}{\sum_j e^{z_j}}. \]

因为标签是 one-hot，交叉熵只留下正确类别那一项。用「商的对数等于对数之差」展开：

\[ L=-\log p_t =-\log\frac{e^{z_t}}{\sum_j e^{z_j}} =\underbrace{-z_t}_{\text{只涉及正确类别}} +\underbrace{\log\sum_j e^{z_j}}_{\text{涉及所有类别}}. \]

**第一项 \(-z_t\)**。如果你动的就是正确类别的分数 \(z_t\)，导数是 \(-1\)。如果你动的是其他类别的分数，这一项的导数是 \(0\)。用 one-hot 标签表示，正好是 \(-y_i\)。

**第二项 \(\log\sum_j e^{z_j}\)**。设 \(S=\sum_j e^{z_j}\)。只动 \(z_i\) 时，\(S\) 里面只有 \(e^{z_i}\) 这一项会变。用链式法则：

\[ \frac{\partial\log S}{\partial z_i} =\frac{1}{S}\cdot e^{z_i} =\frac{e^{z_i}}{\sum_j e^{z_j}} =p_i. \]

两项加起来，就得到 **\(\displaystyle\frac{\partial L}{\partial z_i}=p_i-y_i\)**。

这是深度学习最重要的简化之一，对正确类别，梯度是 py−1；对其他类别，梯度是pi。预测越错，推动 logits 修正的力度越大。

5.梯度检查（中心差分思想）

举个例子来说明一下梯度检查的方法

假设模型预测 \(\hat y=2w\)，正确答案是 `4`，损失是 \(L=(\hat y-4)^2\)。现在 \(w=1\)。

\[ \frac{dL}{dw} =\frac{dL}{d\hat y}\frac{d\hat y}{dw} =2(\hat y-4)\times2 =-8. \]

反向传播说 \(w=1\) 时梯度是 `−8`。可以固定 \(b=0\)，把 \(w\) 向两边各拨 `0.01`，重算两次损失：

\[ \frac{L(1.01)-L(0.99)}{0.02} =\frac{3.9204-4.0804}{0.02} =-8. \]

这叫**中心差分**。它用实际算出来的损失变化来估计斜率，再和反向传播的结果对照。写自己的算子时，这是一种检查反向公式有没有写错的方法。

#### 3.7优化、梯度稳定性与归一化

1.全量梯度、SGD和mini batch

用同一组模型参数，分别算每条数据的损失，再求每条损失对这些参数的梯度。 每条数据的输入和正确答案不同，所以它们可能希望模型往不同方向调整。批次小，每步用的数据少，但梯度波动往往更大。批次大，梯度通常更稳定，也更容易让 GPU 并行处理多条数据，但要为更多中间结果留出显存。

| 方法                    | 做一次参数更新时，用多少条数据？                             |
| ----------------------- | ------------------------------------------------------------ |
| **全量梯度下降**        | 用全部 \(N\) 条数据，取它们的平均梯度。                      |
| **SGD（最基本的形式）** | 随机用 1 条数据，用它的梯度更新。                            |
| **Mini-batch SGD**      | 每次取一小批 \(B\) 条数据，取这批的平均梯度。平时说的 SGD 也常指这种做法。 |

2.动量

SGD 是 Stochastic Gradient Descent 的缩写，中文叫随机梯度下降

和前面的权力梯度或小批次梯度类比看，动量想解决的是如果某一批数据算出的梯度突然反向了，可以将这一步的梯度和过去几步积累下来的梯度做加权平均，再用这个均值更新参数，上一小节是指在同一步里面，对多条样本的梯度取平均，动量是指在多步之间，对每一步算出来的梯度做加权平均。

3.Adam的尺度自适应

模型里每个参数的梯度大小可能差很多，Adam 会根据每个参数自己的梯度历史调整步长，对于每个参数Adam会分别维护

- \(m\) 是梯度的加权平均，保留正负号，用来判断参数往哪边调。
- \(v\) 是梯度平方的加权平均，开根号后得到梯度的典型大小。比如 \(+4\) 和 \(-4\) 平均后是 \(0\)，但平方都是 \(16\)，所以 \(v\) 仍然能记录到这两次梯度都不小。

更新规则是用 \(m\) 除以 \(\sqrt v\)，再乘学习率。

4.梯度消失和爆炸

反向传播时，梯度每经过一层都要做一次乘法。层数一多，原本不大的缩小或放大，就会被反复累积，这就是为什么深层网络中，靠近输入的层有时很难训练

------

深入理解一下雅可比矩阵，Jacobian 矩阵（雅可比矩阵）就是一张偏导数表。 每一行对应一个输出，每一列对应一个输入。表里的一个格子回答的是：只动这一列的变量，固定其他变量，这一行的输出会以多快的速度变化

假设一层收到两个数 \((x_1,x_2)\)，算出两个数 \((y_1,y_2)\)。\(x_1,x_2\) 各是一个**输入分量**，\(y_1,y_2\) 各是一个**输出分量**。假设这一层的计算规则是：

\[ y_1=2x_1+x_2,\qquad y_2=3x_1+4x_2 \]

| 观察哪个输出？ | 只动 \(x_1\) | 只动 \(x_2\) |
| -------------- | ------------ | ------------ |
| \(y_1\)        | \(2\)        | \(1\)        |
| \(y_2\)        | \(3\)        | **\(4\)**    |

拿右下角的 \(4\) 来看。它所在的列是 \(x_2\)，所以只动 \(x_2\)，固定 \(x_1\)。它所在的行是 \(y_2\)，所以观察 \(y_2\)。比如让 \(x_2\) 增加 \(0.1\)，\(y_2\) 就增加 \(4\times0.1=0.4\)。这个「输入动一点，输出跟着动多少」的比例，就是这里说的变化率。

- **竖着看一列**：只动一个输入，看看它分别怎样影响所有输出。
- **横着看一行**：盯住一个输出，看看各个输入分别怎样影响它。

上一例里，我们关心预测值怎样随 \(w,b\) 变化，所以列写的是 \(w,b\)。7.4 里，我们关心梯度怎样传回上一层，所以**固定这一层的权重**，把这一层收到的 \(x_1,x_2\) 写成列。

------

这也引出了后面两种做法：**梯度裁剪**限制已经过大的梯度，**残差连接**给梯度提供一条更直接的传播路径。

5.非常重要的残差连接

残差连接的标准形式：

\[
\mathbf{y}=\mathbf{x}+F(\mathbf{x})
\]

它对输入求导：

\[
\frac{\partial \mathbf{y}}{\partial \mathbf{x}}
=
\mathbf{I}+\frac{\partial F}{\partial \mathbf{x}}
\]

关键是单位矩阵 \(\mathbf{I}\)：反向传播时梯度里始终有一项不依赖 \(F\) 的雅可比，相当于给梯度提供了一条“恒等高速公路”，缓解深层网络的梯度消失/爆炸。但残差连接不绝对保证稳定，还要配合归一化、初始化、梯度裁剪等。它是连接“梯度消失/爆炸”和“归一化”的桥梁：**残差解决梯度能不能传回去，归一化解决传回去是否数值稳定**。

**##举个例子说明这个问题**

最典型的实例就是 **ResNet 的基本残差块**：输入 \(\mathbf{x}\) 走两条路——一条直接短路到输出，另一条经过两层卷积/全连接得到 \(F(\mathbf{x})\)，最后逐元素相加：

\[
\mathbf{y}=\mathbf{x}+F(\mathbf{x})
\]

设输入是一个 2 维向量：

\[
\mathbf{x}=\begin{bmatrix}1\\2\end{bmatrix}
\]

残差分支 \(F\) 是一个小 MLP：

\[
F(\mathbf{x})=W_2\,\mathrm{ReLU}(W_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2
\]

取：

\[
W_1=I,\quad \mathbf{b}_1=\begin{bmatrix}-1\\-1\end{bmatrix},\quad
W_2=\begin{bmatrix}0.5&0\\0&0.5\end{bmatrix},\quad \mathbf{b}_2=\mathbf{0}
\]

先算隐藏层：

\[
W_1\mathbf{x}+\mathbf{b}_1=
\begin{bmatrix}1\\2\end{bmatrix}+
\begin{bmatrix}-1\\-1\end{bmatrix}
=
\begin{bmatrix}0\\1\end{bmatrix}
\]

经过 ReLU：

\[
\mathrm{ReLU}\left(\begin{bmatrix}0\\1\end{bmatrix}\right)
=
\begin{bmatrix}0\\1\end{bmatrix}
\]

再乘 \(W_2\)：

\[
F(\mathbf{x})=
\begin{bmatrix}0.5&0\\0&0.5\end{bmatrix}
\begin{bmatrix}0\\1\end{bmatrix}
=
\begin{bmatrix}0\\0.5\end{bmatrix}
\]

于是残差块输出：

\[
\mathbf{y}=\mathbf{x}+F(\mathbf{x})
=
\begin{bmatrix}1\\2\end{bmatrix}
+
\begin{bmatrix}0\\0.5\end{bmatrix}
=
\begin{bmatrix}1\\2.5\end{bmatrix}
\]

这里 \(\mathbf{y}\) 的第一个元素直接保留了 \(x_1=1\)，第二个元素是 \(x_2=2\) 加上修正量 \(0.5\)。

对 \(\mathbf{y}=\mathbf{x}+F(\mathbf{x})\) 求导：

\[
\frac{\partial \mathbf{y}}{\partial \mathbf{x}}
=
I+\frac{\partial F}{\partial \mathbf{x}}
\]

在这个例子里，\(F_1=0.5\,\mathrm{ReLU}(x_1-1)\)，\(F_2=0.5\,\mathrm{ReLU}(x_2-1)\)。在 \(\mathbf{x}=[1,2]^T\) 附近：

\[
\frac{\partial F}{\partial \mathbf{x}}
=
\begin{bmatrix}
0 & 0\\
0 & 0.5
\end{bmatrix}
\]

所以：

\[
\frac{\partial \mathbf{y}}{\partial \mathbf{x}}
=
\begin{bmatrix}
1 & 0\\
0 & 1
\end{bmatrix}
+
\begin{bmatrix}
0 & 0\\
0 & 0.5
\end{bmatrix}
=
\begin{bmatrix}
1 & 0\\
0 & 1.5
\end{bmatrix}
\]

梯度里始终有单位矩阵 \(I\) 这一项。即使 \(F\) 的某一路梯度很小甚至为 0，\(\mathbf{x}\) 仍有一条直接通路把梯度传回去。

6.初始化和方差传播

**有一个最基本的概念，我们需要让各层前向方差大致稳定，让输入方差和输出方差接近**

神经网络刚开始训练时，权重该初始化到多大。 权重的尺度会影响数据每经过一层后波动有多大。层数一多，每层的一点放大或缩小都可能累积起来，从简单直觉上想一想，输入项多了，每项的权重就要初始化的小一点，把权重的方差设在 \(1/n\) 的量级，就能抵消求和带来的那个 \(n\)，让输出方差和输入方差接近。

**方差传播要看的事：数据通过一层后，波动有没有被明显放大或缩小**。Xavier 和 Kaiming 初始化都在控制这个尺度，让信号在多层网络里传得更稳定

7.LayerNorm

怎么把一个 token 的隐藏特征调整到合适的尺度，这个操作叫 LayerNorm（层归一化）。它用这组特征自己的均值把数据移到 `0` 附近，再用标准差控制波动大小，首先要理解层归一化的操作

假设一个 token 的隐藏向量是 `[2, 6]`。LayerNorm 先做两步：

1. **减去均值**。均值是 `4`，减完得到 `[-2, 2]`。
2. **按标准差缩放**。方差是 \(((-2)^2+2^2)/2=4\)，所以标准差是 `2`，除完约得到 `[-1, 1]`。

这里的方差除以 `2`，因为当前有 **2 个特征**。这正是你在 4.8 问过的 LayerNorm 用 \(n\) 作分母的情况。

完整公式还包括两个可学习参数：

\[ y_i=\gamma_i\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_i. \]

\(\epsilon\) 是一个很小的数，避免方差为 `0` 时除以 `0`。\(\gamma_i\) 和 \(\beta_i\) 分别让模型学习每个特征需要的缩放和平移。

**##目的：**

**LayerNorm 的主要作用是，让下一层收到的输入尺度更稳定。** 这样，上一层输出的特征即使整体偏大、偏小，下一层也更容易在相近的数值范围里处理它们。

比如两个 token 的隐藏特征分别是 `[2, 4, 6]` 和 `[100, 110, 120]`。它们的整体大小差很多，但**相对各自均值的模式一样**：第一个偏低，第二个居中，第三个偏高。经过 LayerNorm 的标准化步骤以后，两组都约为 `[-1.22, 0, 1.22]`。这样，下一层可以在相近的尺度下处理这个特征模式。

**这对训练也有用。** 回想之前讲的线性层的反向传播，线性层的权重梯度是 \(X^\top G\)。在传回来的梯度 \(G\) 相同的情况下，输入 \(X\) 整体放大十倍，权重梯度也会放大十倍。让输入尺度更稳定，就能减少这类由输入幅度变化带来的梯度波动。

**所以，初始化和方差传播讲的是，初始化控制的是训练刚开始时的尺度，LayerNorm 则在每次前向时，根据当前 token 的特征重新调整尺度。**

8.RMSNorm

RMSNorm均方根归一化，对一个 token 的隐藏向量，它先算出这组特征值整体有多大，再用这个数去除每个特征值，这样的话，即使输入整体放大了，传给下一层的数值也能保持相近的尺度

![image-20261207234714196](assets/image-20261207234714196.png)

假设一个 token 只有两个特征，组成向量 \(x=[1,7]\)。先把可学习的缩放系数都设为 \(1\)，为了手算方便，暂时忽略公式里的小量 \(\epsilon\)。

1. **算均方根。** 把两个数分别平方，取平均，再开根号，得到 \(\sqrt{(1^2+7^2)/2}=\sqrt{25}=5\)。
2. **用同一个数缩放每个特征。** 两个分量都除以 \(5\)，得到 \([0.2,\,1.4]\)。

现在把输入整体放大十倍，变成 \([10,70]\)。它的均方根也放大十倍，变成 \(50\)。两项除以 \(50\)，结果还是 **\([0.2,\,1.4]\)**。这就是 RMSNorm 的作用：输入整体放大的倍数被约掉了，而第二个特征仍是第一个的 7 倍。完整公式会在根号内加上 \(\epsilon\) 以避免除零，并让归一化后的每个特征再乘自己的可学习系数 \(\gamma_i\)。

9.梯度裁剪

如果某一步算出来的梯度特别大，怎样在交给优化器之前限制它的大小，同时保留它的方向

假设模型只有两个参数，这一步算出的梯度是 \(g=[3,4]\)。把它看成一个向量，它的长度就是 **L2 范数**：

\[ \|g\|_2=\sqrt{3^2+4^2}=5 \]

如果我们规定梯度长度最多为 \(2\)，就把**整个向量**缩小到原来的 \(2/5\)：

\[ [3,4]\times\frac25=[1.2,1.6] \]

新梯度的长度恰好是 \(2\)，两个分量的比例仍是 \(3:4\)，所以方向保持一致。如果原来的长度已经小于等于 \(2\)，就直接使用原梯度。**阈值管的是整个梯度向量的长度**，这就是教程里「全局 L2 范数裁剪」的含义。

这节还有一个 AI Infra 要点。假设梯度分片存在两张 GPU 上，第一张只存 `3`，第二张只存 `4`。它们要先分别算出平方和 `9` 和 `16`，再跨卡求和得到 `25`。这样两张卡才能算出同一个全局长度 `5`，并对各自的梯度乘同一个系数 `2/5`。所以，梯度裁剪在分布式训练里也可能需要一次跨卡通信，因此看似简单的数学操作也会引入集合通信。

#### 3.8数值计算和混合精度

1.浮点数只能精确表示一部分数值，需要明白不同类型的浮点数他的符号位、指数位、尾数字段分别代表什么

把浮点数想成**用二进制写的科学计数法**。对于 FP16 的正规数，公式是

\[ \text{数值}=(-1)^s\times\underbrace{(1.f_1f_2\ldots f_{10})_2}_{\text{significand，有效数}}\times 2^e \]

举一个例子FP16怎么存-6.5

因为 \(6.5=4+2+0.5\)，所以它的二进制是 \(110.1_2\)。把小数点向左移两位，就得到科学计数法：

\[ -6.5=-1.101_2\times 2^2 \]

```
符号位    指数位    尾数字段
   1      10001     1010000000
```

- **符号位 `1`** 给出负号。
- **指数位 `10001`** 是十进制的 17，减去 15，得到实际指数 \(2\)。
- **尾数字段 `1010000000`** 补上 `1.`，得到有效数 \(1.101_2=1+\tfrac12+\tfrac18=1.625\)。

把三部分合起来就是 \(-1.625\times 2^2=-6.5\)。

2.浮点格式有两种不同的能力：动态范围决定它能覆盖多大、多小的数，精度决定它在某个数附近能分得多细。

举个例子来说明这个问题

从 `1024` 往上，FP16 能表示的下一个数是 `1025`，BF16 能表示的下一个数是 `1032`。所以同样存入 `1025`，FP16 能精确保存，BF16 按最接近值舍入后得到 `1024`。这就是在同一数量级上，FP16 的精度更高。

动态范围看的是能覆盖哪些数量级。例如 \(131072=2^{17}\)，它的二进制有效数就是 `1.0`，但它需要指数 \(17\)。BF16 可以精确表示它，而 FP16 的最大有限值是 `65504`，装不下这个数。这就是动态范围问题。往接近零的方向看，BF16 也能表示比 FP16 更小的非零数。

有些正数非常接近 0，小到用 FP16 存下来会变成 0，但用 BF16 还能保留这个非零值，假设要存的是 \(2^{-30}\)，大约是 `0.00000000093`：

- **用 FP16 存**，从 0 往右，第一个能表示的正数是 \(2^{-24}\)。你要存的 \(2^{-30}\) 只有它的 \(1/64\)，离 0 更近，所以按最接近值舍入就得到 **0**。
- **用 BF16 存**，它能直接写成 \(1.0\times 2^{-30}\)，所以保存下来仍然是 **\(2^{-30}\)**。

这里说的「更小」，指的是**离 0 更近**。放到训练里，如果某个梯度恰好是 \(2^{-30}\)，用 FP16 存这次梯度会丢掉它，用 BF16 则能把它保留下来

3.舍入和机器精度

数学基础的 8.3 讲的是，浮点数只能表示有限的一些值，计算结果落在这些值之间时，就需要舍入。 这会影响小数运算，也可能让训练中很小的权重更新被舍掉。

可以先看 `1` 和它右边下一个可表示的数隔多远。在 FP16 里，这两个数是 `1` 和 `1.0009765625`。如果你想把权重从 `1` 更新到 `1.0001`，按最接近的 FP16 值舍入后，存回去的还是 `1`。梯度算出来了，但这一步的更新太小，存回权重时被舍掉了。

而且，数值的量级越大，附近可表示的浮点数通常也隔得越远。这就是混合精度训练常保留一份 **FP32 主权重**的原因。学习得到的小更新可以先累积在精度更高的权重上，再按需转换成低精度参与计算

4.非结合性和归约顺序

同一组数求和，换一种分组顺序，浮点结果可能不同，舍入会怎么影响总和，这就是浮点加法的非结合性

假设每次加法都用 FP16，要求和的数据是 `[4096, 1, 1, 1, 1]`。在 FP16 中，`4096` 右边下一个能表示的数是 `4100`。

- **把四个 `1` 依次加到 `4096` 上**。每次算 `4096 + 1` 都会舍入回 `4096`，最后得到 **`4096`**。
- **先把四个 `1` 加到一起**。小数先累积成 `4`，再算 `4096 + 4`，就能得到 **`4100`**。

GPU 求和时，通常会让不同线程或 block 先各自算部分和，再合并。改变线程数或分块方式，就可能改变哪些数先加、哪些数后加，工程上常用更高精度累加，比如用 FP32 累加 FP16 数据，来减少中间结果的舍入误差。比较两个实现时，也会用与数据精度相匹配的误差容限来判断结果是否足够接近。

5.溢出、下溢和非有限制

当我们在浮点运算时碰到了表示范围的边界时会发生什么，以及训练里的 `inf` 和 `NaN` 应该从哪一步查起

| 情况                  | 意思                                                         | 例子                                                         |
| --------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **溢出（overflow）**  | 结果的绝对值太大，超出了浮点格式能表示的范围。               | FP16 最大有限值是 `65504`。如果用 FP16 保存 \(60000\times2\) 的结果，就会得到 `+inf`。 |
| **下溢（underflow）** | 结果的绝对值太小，接近 `0`，只能用精度更低的数表示，再小就会舍入成 `0`。 | \(0.0001\times0.0001\) 大约是 \(10^{-8}\)，用 FP16 保存时会舍入成 `0`。 |
| **`NaN`**             | 运算产生了无定义的结果。                                     | 在浮点张量运算里，`0/0`、`inf - inf` 都会产生 `NaN`。        |

它们可以接着发生，比如在第 5 节的 Softmax 里，直接算很大的指数，某个 \(e^{z_i}\) 可能先溢出成 `inf`。接下来归一化时，`inf / inf` 就变成了 `NaN`。最终虽然是在 loss 里看到 `NaN`，最早出问题的却是取指数的那一步。

**沿计算过程找第一个出现 `inf` 或 `NaN` 的中间结果**，而下溢更隐蔽，小梯度可能直接变成 `0`，表面上仍然是个正常数字。

6.灾难性消减

灾难性消减：两个很接近的数相减时，差值可能比这两个数原有的舍入误差还小。这节想让你记住的是，**数学上等价的公式，在浮点计算里可以有很不同的精度**，这也是实现 LayerNorm 这类需要算方差的算子时，要关心具体怎么计算的原因。

假设数据是 `[10000, 10002]`，均值是 `10001`。用「平方的平均减去平均的平方」来算方差：

\[ \operatorname{Var}(X) =\mathbb E[X^2]-\mathbb E[X]^2 =100\,020\,002-100\,020\,001 =1. \]

**公式在数学上是对的。** 但用 FP32 分别保存这两个中间结果时，在这个量级，相邻浮点数的间隔是 `8`。这两个数都会被舍入成 `100020000`，再相减就得到 **`0`**。真正要找的差是 `1`，它被前面的舍入盖掉了。

7.条件数：输入误差会被放大多少

条件数是指一个问题对于输入误差有多敏感，有的问题的输入只变一点点，算出来的答案就会变很多，这就是病态问题

假设我们在解 \(Ax=b\)，其中：

\[ A=\begin{bmatrix}1&0\\0&0.001\end{bmatrix}. \]

这个方程的第二行就是 \(0.001x_2=b_2\)，所以求解时要用 \(b_2\) **除以 \(0.001\)**。

| 给定的 \(b\)  | 算出的 \(x\) |
| ------------- | ------------ |
| \((1,0)\)     | \((1,0)\)    |
| \((1,0.001)\) | \((1,1)\)    |

输入只变了 \(0.001\)，答案却变了 \(1\)。这个方向上的误差被放大了 1000 倍。接回你学过的 SVD，这个矩阵最大的奇异值是 `1`，最小的是 `0.001`，所以它的 2-范数条件数就是 \(1/0.001=1000\)。

灾难性消减的方差例子里，误差来自怎么算，可以换成更稳定的两遍法。条件数这里，即使两次方程都精确求解，答案也会因为输入本身变了一点而差很多。提高计算精度可以减少舍入误差，条件数描述的是这个问题本身的敏感程度。

8.混合精度训练的基本模式

**这一节讲的是混合精度训练：算量大的地方用低精度加速，容易受舍入误差影响的地方用更高精度。 同一个算子的输入、内部累加和输出，都可以用不同的精度。**

| 训练里的操作                 | 常见的精度安排                                               |
| ---------------------------- | ------------------------------------------------------------ |
| **大型矩阵乘法**             | 输入用 FP16 或 BF16，减少数据搬运，并利用 GPU 的 Tensor Core 加速。许多实现用 FP32 累加乘积，最后按需要选择输出类型。 |
| **归约、LayerNorm、Softmax** | 求和、均值、方差等中间计算常提升到 FP32，减少反复舍入带来的误差。 |
| **更新权重**                 | 一些实现保留 FP32 主权重或优化器状态，让很小的参数更新也能累积起来。 |

拿 8.4 的 `[4096, 1, 1, 1, 1]` 来看。**这些输入都能用 FP16 存储**。但如果每次相加都把中间结果存回 FP16，四个 `1` 会依次被舍掉，得到 `4096`。如果**输入还是 FP16，中间改用 FP32 累加**，就能得到 `4100`。最后即使转回 FP16，`4100` 也能保留下来。

这就是混合的具体意思。**存进来用什么精度、计算途中用什么精度、写出去用什么精度，可以分别决定。** 所以看一个算子的精度时，这三个地方要分别看。

9.Loss Scaling为什么有用

Loss Scaling（损失缩放），它主要用来防止 FP16 反向传播中的小梯度被舍入成 `0`。 做法是先把损失乘大一点，再做反向传播，最后把算出的梯度除回去。Loss Scaling 主要解决小梯度下溢，scale 过大反而会造成溢出。BF16 动态范围更大，通常不依赖 Loss Scaling，但仍可能因模型本身不稳定产生非有限值。

**##为什么放大损失也能放大梯度？**

假设原来的损失是 \(L\)，乘上常数 \(S\) 后得到 \(L'=SL\)。求导时，这个常数会保留下来：

\[ \frac{\partial L'}{\partial w} =S\frac{\partial L}{\partial w}. \]

比如某个权重的真实梯度约是 `0.00000001`，存成 FP16 时会舍入成 `0`。如果在反向传播**之前**把损失乘以 `16384`，反向算出的梯度就会放大到约 `0.00016384`，FP16 可以保留它。反向结束后，再用更高精度把梯度除以 `16384`，就能用接近原来的 `0.00000001` 更新权重。

**##缩放倍数怎么选**

**倍数太小，小梯度仍可能下溢。倍数太大，较大的梯度又可能溢出。** 所以实际训练常用**动态 Loss Scaling**。如果检测到梯度有 `inf` 或 `NaN`，就跳过这次参数更新，把倍数调小。连续多步都稳定，再尝试把倍数调大。

10.稳定算法通常也更适合融合

这一小节讲的是，一种更稳定的计算写法，有时也能让 GPU 少搬数据。 融合指的是把原本分开执行的几个步骤放进同一个 GPU kernel，让中间结果尽量留在片上，减少写回显存再读进来的开销。

你在 6.8 推导过，正确类别是 \(y\) 时，交叉熵可以写成：

\[ L=(m-z_y)+\log\sum_j e^{z_j-m}, \qquad m=\max_j z_j. \]

比如 logits 是 `[1002, 1001, 1000]`，正确答案是第一项。先减最大值，指数的输入就变成 `[0, -1, -2]`，所以能稳定地算出 \(L=\log(1+e^{-1}+e^{-2})\approx0.408\)。

这套写法同时解决了两件事：

- **数值更稳定**。指数的输入最大是 `0`，避开了直接算 \(e^{1002}\) 带来的溢出。
- **显存搬运更少**。分开算时，可以先让 `log_softmax` 把所有候选的对数概率写出，再让 NLL 读取正确类别的那一项。融合后，kernel 可以直接用最大值、指数和、正确类别的分数算出损失，省掉整份中间张量的写回。

------

**##为什么可以省显存呢，看一个 token 的前向计算：**

| 实现方式                      | GPU 要写出什么？                                             |
| ----------------------------- | ------------------------------------------------------------ |
| 分开执行 `log_softmax` 和 NLL | 第一个 kernel 写出整行词表的对数概率。第二个 kernel 再读取正确类别那一项，取负号得到损失。 |
| 融合交叉熵                    | 用全部 logits 算出最大值 \(m\) 和指数和，取出正确类别的 \(z_y\)，直接算出损失。整行对数概率可以省去写回。 |

比如词表有 5 万个候选，中间对数概率用 FP32 存储。分开执行时，仅那一行中间结果就要写出 \(50{,}000\times4=200{,}000\) 字节。融合后这笔中间写出可以省掉。所有 logits 仍然参与归一化，因为分母要考虑所有候选。节省来自中间结果的搬运，具体读几遍 logits 则取决于 GPU 实现。

融合交叉熵的前向**可以直接跳过生成整行对数概率**。GPU 仍会读取所有 logits，用它们算最大值 \(m\) 和指数和 \(S=\sum_j e^{z_j-m}\)，再取出正确类别的分数 \(z_y\)。有了这三个量，就可以直接算 \(L=(m-z_y)+\log S\)，把损失写出去。

所以，片上暂存和传递的主要是**当前处理的数据块、部分和等统计量**，NLL 要用的正确类别的对数概率，可以从这些量直接得到。

#### 3.9从数学公式到GPU Kernel的固定检查表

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

### **4.Transformer**

#### 4.1快速入门

1.理解一下Self-Attention

**Attention 就是让句子中的每个词去”关注”其他所有词，然后根据关注程度加权汇总信息，从而得到一个融合了上下文的”新含义”。**

在 Self-Attention 中，序列里的每个 token 都**同时**扮演这三种角色：它既是提问者（生成 Q），也是被查询的索引（生成 K），还是信息的提供者（生成 V）。通过 Q 和 K 的匹配来计算”注意力权重”，再用这些权重对 V 做加权求和，就完成了信息的聚合。

2.从输入到输出的完整流程

用 `river bank`（河岸）做一次 **Self-Attention**。我们重点看第二个 token `bank`，它怎样把 `river` 的信息加进自己的输出向量。下面用手设的二维向量和权重，按教程 3.2 的六步算一遍。两个位置都可以关注彼此。

①把输入投影成 Q、K、V

假设两个 token 的输入向量分别是 `river = [1, 0]`、`bank = [1, 1]`。把它们按行堆成 \(X\)，再用同一组参数 \(W_Q,W_K,W_V\) 处理两个 token：

\[ X=\begin{bmatrix}1&0\\1&1\end{bmatrix},\qquad W_Q=\begin{bmatrix}1&0\\0&1\end{bmatrix},\qquad W_K=\begin{bmatrix}1&1\\0&-1\end{bmatrix},\qquad W_V=\begin{bmatrix}2&0\\-2&1\end{bmatrix}. \]

分别计算 \(Q=XW_Q,\ K=XW_K,\ V=XW_V\)，得到：

| token   | \(Q\) 用于发起匹配 | \(K\) 用于接受匹配 | \(V\) 用于提供信息 |
| ------- | ------------------ | ------------------ | ------------------ |
| `river` | `[1, 0]`           | `[1, 1]`           | `[2, 0]`           |
| `bank`  | `[1, 1]`           | `[1, 0]`           | `[0, 1]`           |

比如 `bank` 的 \(V\) 就是 \([1,1]W_V=[0,1]\)。这里的三次投影，都是前面学过的矩阵乘法。

②用 Q 和 K 算匹配分数

拿 `bank` 的 \(Q=[1,1]\) 和两个 token 的 \(K\) 分别做点积：

- 对 `river` 的分数是 \([1,1]\cdot[1,1]=2\)。
- 对自己的分数是 \([1,1]\cdot[1,0]=1\)。

对两个 token 都这样算，就得到 \(QK^\top=\begin{bmatrix}1&1\\2&1\end{bmatrix}\)。**每一行表示「这个 token 要关注谁」**。第二行 `[2, 1]` 就是 `bank` 给 `river` 和自己打的分。

③④ 缩放分数，再逐行做 Softmax

这里每个 \(K\) 有两个分量，所以把分数除以 \(\sqrt{2}\)，再对**每一行**做 Softmax。`bank` 那一行的变化是：

\[ [2,1]\;\longrightarrow\;[2/\sqrt2,\ 1/\sqrt2] \;\xrightarrow{\mathrm{Softmax}}\;[0.670,\ 0.330]. \]

也就是说，在这次计算里，`bank` 给 `river` 约 **67%** 的注意力权重，给自己约 **33%**。

⑤用权重汇总 V

分数决定拿多少，\(V\) 决定拿到什么。`bank` 用刚算出的权重，把两个 \(V\) 向量加权相加：

\[ 0.670\underbrace{[2,0]}_{V_{\text{river}}} +0.330\underbrace{[0,1]}_{V_{\text{bank}}} \approx[1.34,\ 0.33]. \]

这一步就是 \(AV\)。`bank` 的新向量里，已经有了来自 `river` 的贡献。

⑥做输出投影

最后乘上输出权重 \(W_O=\begin{bmatrix}1&1\\0&1\end{bmatrix}\)。它把每一行 \([a,b]\) 变成 \([a,a+b]\)。因此 `bank` 的最终输出约为 **`[1.34, 1.67]`**，`river` 的最终输出是 **`[1, 1.5]`**。输出仍然是一行对应一个输入 token，可以交给模型的下一步计算。

 **##补充：**

**①隐藏维度：**隐藏维度就是模型内部用多少个数来表示一个 token。 上一个例子里，`bank` 经过注意力后得到 `[1.34, 1.67]`，这个向量有 2 个分量，所以例子的隐藏维度是 `2`。

整个输出矩阵的形状是 `(2, 2)`。**第一个 `2` 是有两个 token，第二个 `2` 是每个 token 用两个数表示。** 如果一个模型的隐藏维度设为 `4096`，那它每个 token 的隐藏向量就有 4096 个分量。「隐藏」说的是这些向量在模型的中间层之间传递，供下一步计算使用。

**②什么是输出权重 \(W_O=\begin{bmatrix}1&1\\0&1\end{bmatrix}\)，这里的输出权重是哪里来的，为什么要乘以输出权重呢**

\(W_O\) 是注意力层里的可训练参数，和你之前学过的线性层权重 \(W\) 属于一类。 模型结构先确定它的形状，训练再学出里面每个数的值。

拿刚才的例子来说，注意力汇总后每个 token 有 2 个特征，模型也需要输出 2 个隐藏特征，所以 \(W_O\) 是一个 \(2\times2\) 的矩阵。例子里的具体数字是为了手算设定的。 实际训练时，先初始化 \(W_O\)，再通过反向传播算出损失对它的梯度，由优化器更新。推理时加载训练好的矩阵，这一层的所有 token 都用它来做输出投影。

\(AV\) 负责从其他 token 汇总信息，\(W_O\) 负责把汇总得到的特征重新组合。 \(W_O\) 是模型训练学到的权重，每个 token 都用同一组权重做这一步。

沿用刚才的例子，`bank` 汇总 Value 后得到 `[1.34, 0.33]`。乘上我们设定的 \(W_O\)：

\[ [1.34,\ 0.33] \begin{bmatrix}1&1\\0&1\end{bmatrix} =[1.34,\ 1.34+0.33]=[1.34,\ 1.67]. \]

输入和输出都是 2 维，这次乘法的作用体现在**第二个输出特征用了前面两个特征的信息**。多头注意力也是这个思路。先把同一个 token 在各个头里的结果拼起来，再用 \(W_O\) 把**不同头的特征组合起来**，映射回模型使用的隐藏维度。

**③输出矩阵里的每个数代表什么**

| 对应的 token | 隐藏特征 1 | 隐藏特征 2 |
| ------------ | ---------- | ---------- |
| `river`      | 1.00       | 1.50       |
| `bank`       | 1.34       | 1.67       |

**行表示哪个 token，列表示它的哪个隐藏特征。** 比如 `1.67` 是 `bank` 在这次注意力计算后，**第 2 个隐藏特征的值**。在这个手算例子里，我们能追到它具体来自 `1.34 + 0.33`。在训练好的模型里，通常要把 `[1.34, 1.67]` **整行**看成 `bank` 在当前上下文里的表示，后续层会继续用这整组特征计算。

3.MHA，Multi-Head Attention，多头注意力机制

**白话解释：**一个头只能关注一种”关系模式”（比如语法依赖），多个头就能同时关注多种关系（语法、语义、位置关系等），就像多个人从不同角度看同一个问题，最后综合意见。

![image-20261210205836029](./assets/image-20261210205836029.png)

![image-20261210205758280](./assets/image-20261210205758280.png)

因此，一次大矩阵乘法 + 一次 reshape，就等价于 32 次独立投影，32 个 head 是从同一个输入 X 中学习到 32 个不同的表示子空间——而不是简单地把一个 Q 切成 32 段。

**关键点：**reshape 不是把一个统一的 Q简单切成 32 段，而是把32 个 head 并行投影后被 GEMM 合并存放在一起的结果重新拆开，数学上是 32 个独立投影，工程上合并成一次 GEMM——两者完全等价

------

![image-20261210210637324](./assets/image-20261210210637324.png)

**AI Infra 关联：**多头结构天然适合**张量并行（Tensor Parallelism）**。32 个头可以均匀分配到多张 GPU 上——比如 4 张卡各处理 8 个头，每张卡只需要 1/4 的 QKV 权重和计算量。这就是 Megatron-LM 张量并行的核心思想：沿着”头”的维度切分 Attention 模块。切分之后只需要一次 AllReduce 通信就能将各卡的部分结果汇总。

此外，Attention 头数的变种——**MQA（Multi-Query Attention）** 让所有头共享一组 KV、**GQA（Grouped-Query Attention）** 让若干头共享一组 KV——直接影响 KV Cache 的大小和张量并行的切分方式，是推理优化中的核心概念。

4.前馈网络FFN
