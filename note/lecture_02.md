## Napkin Math

快速评估一个大模型训练任务的资源成本和硬件可行性。

### 算力维度 : 通过计算总运算量（FLOPs）来推估时间  

评估模型训练的大概时间

**计算公式**
- $6 \times P \times N$   
    - $P$ (Parameters): 模型参数量（如 70B = 700 亿）。
    - $N$ (Tokens): 训练数据量（如 15T = 15 万亿）。

**硬件效率**
- 理论算力: H100 的峰值算力（代码中取约 1000 TFLOPS）。
- MFU (Model Flops Utilization): 实际利用率。代码设定为 0.5 (50%)。因为硬件之间有通信延迟，且显卡不可能时刻满载，50% 是一个非常理想的工程指标。

天数 = 总运算量 / (单卡算力 * 利用率 * 卡数)

### 显存维度

**Example** 

AdamW 优化器进行训练，每个参数不仅占用它本身的存储空间，还需要额外的空间：

| 占用项 | 字节数 (per Param) | 精度类型 | 备注 |
| :--- | :---: | :--- | :--- |
| **模型参数 (Weights)** | 2 Bytes | BF16 | 用于计算的权重 |
| **梯度 (Gradients)** | 2 Bytes | BF16 | 存储梯度的临时变量 |
| **一阶动量 (Momentum)** | 4 Bytes | FP32 | AdamW 状态变量 1 |
| **二阶动量 (Variance)** | 4 Bytes | FP32 | AdamW 状态变量 2 |
| **主权重副本 (Master)** | 4 Bytes | FP32 | 用于更新的高精度权重副本 |
| **总计** | **16 Bytes** | - | **1B 参数训练约需 16GB 显存** |

## Tensor

### 张量基础 (Tensor Basics)

You can create tensors in multiple ways:

```python
x = torch.tensor([[1., 2, 3], [4, 5, 6]])  # @inspect x
x = torch.zeros(4, 8)  # 4x8 matrix of all zeros @inspect x
x = torch.ones(4, 8)  # 4x8 matrix of all ones @inspect x
x = torch.randn(4, 8)  # 4x8 matrix of iid Normal(0, 1) samples @inspect x

#  Allocate but don't initialize the values:"
x = torch.empty(4, 8)  # 4x8 matrix of uninitialized values @inspect x
# because you want to use some custom logic to set the values later"
nn.init.trunc_normal_(x, mean=0, std=1, a=-2, b=2)  # @inspect x
```

### Tensors Memory

Almost everything (parameters, gradients, activations, optimizer states) are stored as floating point numbers.


#### float32 

The float32 data type (also known as fp32 or single precision) is the default.")    
Traditionally, in scientific computing, float32 is the baseline; you could use double precision (float64) in some cases.    
In deep learning, you can be a lot sloppier.    

**Example** 

Memory is determined by the (i) number of values and (ii) data type of each value.

```python
x = torch.zeros(4, 8)  # @inspect x
assert x.dtype == torch.float32  # Default type
assert x.numel() == 4 * 8
assert x.element_size() == 4  # Float is 4 bytes
assert get_memory_usage(x) == 4 * 8 * 4  # 128 bytes
```

#### bfloat16

#### fp8

Implications on training:
- Training with float32 works, but requires lots of memory.

- Training with fp8, float16 and even bfloat16 is risky, and you can get instability.

- Solution (later): use mixed precision training, see 

## Compute accounting

### tensors_on_gpus

By default, tensors are stored in CPU memory.   
However, in order to take advantage of the massive parallelism of GPUs, we need to move them to GPU memory.

```python
x = torch.zeros(32, 32)
assert x.device == torch.device("cpu")

# Let's first see if we have any GPUs.
if not torch.cuda.is_available():
    return

num_gpus = torch.cuda.device_count()  # @inspect num_gpus
for i in range(num_gpus):
    properties = torch.cuda.get_device_properties(i)  # @inspect properties

memory_allocated = torch.cuda.memory_allocated()  # @inspect memory_allocated

# Move the tensor to GPU memory (device 0).
y = x.to("cuda:0")
assert y.device == torch.device("cuda", 0)

# Or create a tensor directly on the GPU:
z = torch.zeros(32, 32, device="cuda:0")

new_memory_allocated = torch.cuda.memory_allocated()  # @inspect new_memory_allocated
memory_used = new_memory_allocated - memory_allocated  # @inspect memory_used
assert memory_used == 2 * (32 * 32 * 4)  # 2 32x32 matrices of 4-byte floats 
```

### tensors_operation

Most tensors are created from performing operations on other tensors.   
Each operation has some memory and compute consequence. 

#### tensor_storage

PyTorch 张量本质上是指向已分配内存块的指针

```python
x = torch.tensor([
        [0., 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11],
        [12, 13, 14, 15],
    ])

# To go to the next row (dim 0), skip 4 elements in storage.
assert x.stride(0) == 4

# To go to the next column (dim 1), skip 1 element in storage.
assert x.stride(1) == 1

# To find an element:
r, c = 1, 2
index = r * x.stride(0) + c * x.stride(1)  # @inspect index
assert index == 6
```

#### tensor_slicing

Many operations simply provide a different **view** of the tensor.  
This does not make a copy, and therefore mutations in one tensor affects the other.

```python
# Get column 1:
y = x[:, 1]  # @inspect y
assert torch.equal(y, torch.tensor([2, 5]))
assert same_storage(x, y)

# View 2x3 matrix as 3x2 matrix:
y = x.view(3, 2)  # @inspect y
assert torch.equal(y, torch.tensor([[1, 2], [3, 4], [5, 6]]))
assert same_storage(x, y)

# "Transpose the matrix:
y = x.transpose(1, 0)  # @inspect y
assert torch.equal(y, torch.tensor([[1, 4], [2, 5], [3, 6]]))
assert same_storage(x, y)

# "Check that mutating x also mutates y.
x[0][0] = 100  # @inspect x, @inspect y
assert y[0][0] == 100

# Note that some views are non-contiguous entries, which means that further views aren't possible.
x = torch.tensor([[1., 2, 3], [4, 5, 6]])  # @inspect x
y = x.transpose(1, 0)  # @inspect y
assert not y.is_contiguous()
try:
    y.view(2, 3)
    assert False
except RuntimeError as e:
    assert "view size is not compatible with input tensor's size and stride" in str(e)

# One can enforce a tensor to be contiguous first:
y = x.transpose(1, 0).contiguous().view(2, 3)  # @inspect y
assert not same_storage(x, y)
# Views are free, copying take both (additional) memory and compute.
```

#### tensor_elementwise

These operations apply some operation to `each element` of the tensor,and return a (new) tensor of the same shape.

``` python
    x = torch.tensor([1, 4, 9])
    assert torch.equal(x.pow(2), torch.tensor([1, 16, 81]))
    assert torch.equal(x.sqrt(), torch.tensor([1, 2, 3]))
    assert torch.equal(x.rsqrt(), torch.tensor([1, 1 / 2, 1 / 3]))  # i -> 1/sqrt(x_i)

    assert torch.equal(x + x, torch.tensor([2, 8, 18]))
    assert torch.equal(x * 2, torch.tensor([2, 8, 18]))
    assert torch.equal(x / 0.5, torch.tensor([2, 8, 18]))

    text("`triu` takes the upper triangular part of a matrix.")
    x = torch.ones(3, 3).triu()  # @inspect x
    assert torch.equal(x, torch.tensor([
        [1, 1, 1],
        [0, 1, 1],
        [0, 0, 1]],
    ))
    text("This is useful for computing an causal attention mask, where M[i, j] is the contribution of i to j.")

```

#### tensor_matmul 矩阵乘法

The bread and butter of deep learning: matrix multiplication.

```python
    x = torch.ones(16, 32)
    w = torch.ones(32, 2)
    y = x @ w
    assert y.size() == torch.Size([16, 2])

    # In general, we perform operations for every example in a batch and token in a sequence.
    x = torch.ones(4, 8, 16, 32)
    w = torch.ones(32, 2)
    y = x @ w
    assert y.size() == torch.Size([4, 8, 16, 2])
    # In this case, we iterate over values of the first 2 dimensions of `x` and multiply by `w`.
```

### tensors_einops

在处理 VLA 模型或复杂 Transformer 架构时，推荐使用以下四个语义化模块来替代传统的 PyTorch 索引操作。

#### 模块 1：维度追踪 (jaxtyping_basics)
**核心逻辑**：利用 `jaxtyping` 在定义时显式声明维度的语义名称，解决“维度黑盒”问题。

* **传统方式**：使用注释 `x = torch.ones(2, 2, 1, 3) # batch seq heads hidden`
* **现代方式**：
    ```python
    from jaxtyping import Float
    import torch

    # 定义包含语义维度的张量类型
    x: Float[torch.Tensor, "batch seq heads hidden"] = torch.ones(2, 2, 1, 3)
    
    # 注意：这目前主要作为文档和 IDE 提示，并不在运行时强制校验
    ```

---

#### 模块 2：广义矩阵乘法 (einops_einsum)
**核心逻辑**：通过爱因斯坦求和约定进行点积计算。输出表达式中未出现的维度（如 `hidden`）会被自动求和。

* **逻辑对比**：
    ```python
    from einops import einsum

    # 定义两个张量
    x: Float[torch.Tensor, "batch seq1 hidden"] = torch.ones(2, 3, 4)
    y: Float[torch.Tensor, "batch seq2 hidden"] = torch.ones(2, 3, 4)

    # 传统方式：需要手动转置最后两维，且不直观
    z_old = x @ y.transpose(-2, -1) 

    # Einops 方式：明确描述 hidden 维度被消解，生成 seq1 与 seq2 的注意力图
    z_new = einsum(x, y, "batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2")

    # 广播支持：使用 `...` 代表任意数量的前置维度
    z_broadcast = einsum(x, y, "... seq1 hidden, ... seq2 hidden -> ... seq1 seq2")
    ```

---

#### 模块 3：语义化维度归约 (einops_reduce)
**核心逻辑**：通过字符串指令（sum, mean, max 等）代替 `dim` 索引，增强代码可读性。

* **代码实现**：
    ```python
    from einops import reduce

    x: Float[torch.Tensor, "batch seq hidden"] = torch.ones(2, 3, 4)

    # 传统方式：y = x.sum(dim=-1)
    
    # Einops 方式：语义化表达“消除最后一位 hidden 维度”
    y = reduce(x, "... hidden -> ...", "sum")
    ```

---

#### 模块 4：维度拆解与重排 (einops_rearrange)
**核心逻辑**：专门用于处理“复合维度”。例如将展平的特征向量拆分为多头注意力的维度，或反向合并。

* **实战流程**：
    ```python
    from einops import rearrange, einsum

    # 初始：total_hidden (8) 代表了 2 heads * 4 hidden1
    x: Float[torch.Tensor, "batch seq total_hidden"] = torch.ones(2, 3, 8)
    w: Float[torch.Tensor, "hidden1 hidden2"] = torch.ones(4, 4)

    # 1. 拆分维度 (Unflatten)：显式指定 heads 数量
    x = rearrange(x, "... (heads hidden1) -> ... heads hidden1", heads=2)

    # 2. 变换计算：对拆分后的维度执行矩阵乘法
    x = einsum(x, w, "... hidden1, hidden1 hidden2 -> ... hidden2")

    # 3. 合并维度 (Flatten)：将 heads 与变换后的维度重新组合
    x = rearrange(x, "... heads hidden2 -> ... (heads hidden2)")
    ```

---

### tensor_operation_flops  Computational Cost

在训练大规模模型（如具身智能中的 VLA 模型）时，理解计算量（FLOPs）与硬件峰值性能（FLOP/s）的关系是评估训练周期和成本的核心。

#### 1. 核心概念辨析：FLOPs vs. FLOPS
这两个缩写发音相同，但含义完全不同：
* **FLOPs (Floating-point Operations)**：浮点运算次数，是衡量**计算量**的单位（如一次加法或一次乘法）。
* **FLOPS (FLOP/s)**：每秒浮点运算次数，是衡量**硬件速度**的单位。

##### **量级直觉 (Intuitions)**
* **GPT-3 (2020)**：训练约耗费 $3.14 \times 10^{23}$ FLOPs。
* **GPT-4 (2023)**：推测耗费约 $2 \times 10^{25}$ FLOPs。
* **监管基准**：美国 2024 年行政命令规定，超过 $10^{26}$ FLOPs 的模型需向政府备案。

---

#### 2. 矩阵乘法的算力估算 (Matrix Multiplication)

在线性模型或 Transformer 架构中，矩阵乘法（MatMul）占据了绝大部分计算量。

##### **计算公式**
假设一个线性变换：$y = xW$，其中 $x \in \mathbb{R}^{B \times D}$，$W \in \mathbb{R}^{D \times K}$：
* **计算量**：对于输出矩阵中的每一个元素，都需要执行 $D$ 次乘法和 $D$ 次加法。
* **总 FLOPs** $\approx 2 \times B \times D \times K$。

##### **通用近似规则**
对于 Transformer 模型的单次前向传播：
$$\text{FLOPs} \approx 2 \times (\text{Token 数}) \times (\text{参数量})$$
> **结论**：在大规模深度学习中，除了矩阵乘法，其他操作（如 Element-wise 加法、归一化）的计算开销在量级上基本可以忽略不计。

---

#### 3. 硬件性能与利用率 (MFU)

不同型号的 GPU 和不同的数据类型对计算速度影响巨大。

##### **硬件峰值对比 (Peak Performance)**
| GPU 型号 | 数据类型 | 峰值性能 (TeraFLOP/s) |
| :--- | :--- | :--- |
| **A100** | TF32 | 312 |
| **H100** | BF16 (无稀疏) | 989.5 |
| **H100** | BF16 (有稀疏) | 1979 |

##### **模型算力利用率 (MFU)**
**MFU (Model FLOPs Utilization)** 是衡量工程实现效率的关键指标：
$$\text{MFU} = \frac{\text{实际测试的 FLOP/s}}{\text{硬件厂商标称的峰值 FLOP/s}}$$

* **经验值**：MFU $\ge 0.5$（50%）通常被认为是非常优秀的工程实现。
* **数据类型影响**：使用 `bfloat16` 相比 `float32` 不仅能减少内存占用，还能显著提升实际的 FLOP/s。
---

### 梯度计算：自动微分与反向传播算力 (Gradients & Backward FLOPs)

在完成前向传播（Forward Pass）后，我们需要通过反向传播（Backward Pass）计算梯度，以更新模型参数。

#### 1. 自动微分基础 (Gradients Basics)

PyTorch 通过计算图自动处理链式法则。只有设置了 `requires_grad=True` 的张量才会存储梯度。

##### **简单线性模型案例**
公式：$loss = 0.5 \times (x \cdot w - 5)^2$

```python
x = torch.tensor([1., 2, 3])
w = torch.tensor([1., 1, 1], requires_grad=True)

# Forward Pass
pred_y = x @ w          # 1*1 + 2*1 + 3*1 = 6
loss = 0.5 * (pred_y - 5).pow(2)  # 0.5 * (6-5)^2 = 0.5

# Backward Pass
loss.backward()

# 结果分析
# d(loss)/dw = d(loss)/d(pred_y) * d(pred_y)/dw
#            = (pred_y - 5) * x = (6 - 5) * [1, 2, 3] = [1, 2, 3]
assert torch.equal(w.grad, torch.tensor([1., 2, 3]))
```

#### 梯度计算算力深度拆解 (The FLOPs Calculus of Gradients)

在前向传播之后，计算梯度的反向传播（Backward Pass）在算力开销上占据了更重要的位置。我们通过一个两层线性模型来精确计算其 FLOPs。

##### 1. 模型设定 (Model Setup)

**路径**：$x \xrightarrow{W_1} h_1 \xrightarrow{W_2} h_2 \rightarrow \text{Loss}$
* **输入 $x$**: $[B, D]$
* **权重 $W_1$**: $[D, D]$，**权重 $W_2$**: $[D, K]$
* **中间层 $h_1$**: $[B, D]$，**输出 $h_2$**: $[B, K]$

###### **前向传播 (Forward Pass) FLOPs**
1. $h_1 = x \cdot W_1$: 需要 $2 \cdot B \cdot D \cdot D$ FLOPs
2. $h_2 = h_1 \cdot W_2$: 需要 $2 \cdot B \cdot D \cdot K$ FLOPs
* **总计**：$2 B D^2 + 2 B D K$

---

##### 2. 反向传播 (Backward Pass) 算力推导

反向传播本质上是多次矩阵乘法的组合。以 $W_2$ 这一层为例：

###### **步骤 A：计算参数梯度 ($W_2.grad$)**
为了更新 $W_2$，我们需要计算 $\frac{\partial \mathcal{L}}{\partial W_2}$：
$$\text{w2.grad}[j,k] = \sum_i h_1[i,j] \cdot h_2.grad[i,k]$$
* **参与量**：$h_1$ $[B, D]$ 与 $h_2.grad$ $[B, K]$
* **算力**：$2 \cdot B \cdot D \cdot K$ FLOPs

###### **步骤 B：计算激活值梯度 ($h_1.grad$)**
为了将梯度传回前一层，我们需要计算 $\frac{\partial \mathcal{L}}{\partial h_1}$：
$$\text{h1.grad}[i,j] = \sum_k w_2[j,k] \cdot h_2.grad[i,k]$$
* **参与量**：$W_2$ $[D, K]$ 与 $h_2.grad$ $[B, K]$
* **算力**：$2 \cdot B \cdot D \cdot K$ FLOPs

###### **步骤 C：前层梯度计算 ($W_1.grad$)**
同理，针对 $W_1$ 这一层：
1. 计算 $W_1.grad$: $2 \cdot B \cdot D \cdot D$ FLOPs
2. 计算输入梯度 (若需要): $2 \cdot B \cdot D \cdot D$ FLOPs
* **算力**：$(2 + 2) \cdot B \cdot D^2$ FLOPs

---

##### 3. 算力总量总结：6N 法则 (Total Training Cost)

将所有阶段合并，我们发现了一个跨越大多数深度学习结构的黄金比例：

| 阶段 (Stage) | 算力计算逻辑 | 简化的 FLOPs 估算 |
| :--- | :--- | :--- |
| **Forward** | 1 次矩阵乘法 | **2 * (# Data) * (# Params)** |
| **Backward** | 2 次矩阵乘法 ($W.grad$ + $X.grad$) | **4 * (# Data) * (# Params)** |
| **Total** | **Forward + Backward** | **6 * (# Data) * (# Params)** |

---

## Model

## module_parameters

### 1. PyTorch 参数对象 (nn.Parameter)

模型参数在 PyTorch 中存储为 `nn.Parameter` 对象。
* **特性**：它本质上是一个张量（Tensor），但会被自动注册
* **访问**：可以通过 `.data` 访问其底层的原始张量。

```python
input_dim = 16384
output_dim = 32

# 创建参数对象
w = nn.Parameter(torch.randn(input_dim, output_dim))
assert isinstance(w, torch.Tensor)
```

### 2. 参数初始化：从数值爆炸到工业级稳定 (Parameter Initialization)

```python
x = nn.Parameter(torch.randn(input_dim))
output = x @ w  # 执行矩阵乘法
```

output 的每个元素量级大约会按 $\sqrt{input\_dim}$ 倍进行缩放。  
为了使输出量级不随输入维度（Width）的变化而改变，我们需要实现**维度无关（Invariant）**的初始化。

```python
w = nn.Parameter(torch.randn(input_dim, output_dim) / np.sqrt(input_dim))
output = x @ w  # @inspect output   
```

#### 截断正态分布 (Truncated Normal)

将权重限制在 $[-3, 3]$ 个标准差范围内，剔除那些可能导致数值不稳定的极端大值。

```python
w = nn.Parameter(nn.init.trunc_normal_(torch.empty(input_dim, output_dim), std=1 / np.sqrt(input_dim), a=-3, b=3))
```

## Training loop and best practices

### note_about_randomness

在深度学习开发中，随机性（Randomness）无处不在：参数初始化、Dropout 掩码、数据打乱（Shuffle）等。为了确保实验结果的可复现性，特别是在排查 Bug（Debugging）时，必须严格控制随机数种子。

### 1. 为什么需要确定性？ (Why Determinism?)

* **调试需求**：如果每次运行的结果都不一样，你将很难追踪到一个偶发的 Bug。
* **公平对比**：在对比不同模型架构或超参数时，确保它们从相同的随机起点开始，是保证评估公正的前提。
* **结果对齐**：在分布式训练或模型迁移时，确保不同设备上的初始化逻辑一致。

---

### 2. 三位一体：设置随机种子的标准做法

在 Python 环境下，随机性主要来源于三个库：**PyTorch**、**NumPy** 和 **Python 原生随机库**。为了确保万无一失，必须同时设置这三者的种子。

```python
def set_seed(seed: int = 0):
    # 1. PyTorch 随机种子 (影响参数初始化、采样等)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 2. NumPy 随机种子 (影响数据处理中的随机操作)
    import numpy as np
    np.random.seed(seed)

    # 3. Python 原生随机种子 (影响内置 random 库的操作)
    import random
    random.seed(seed)

    # (可选) 针对 CUDA 卷积算子的进一步确定性设置
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
```

### data_loading

在语言模型（Language Modeling）中，原始文本会被转化为整数序列（Tokens）。当数据集规模达到 TB 级（如 LLaMA 的 2.8TB 预训练数据）时，传统的内存加载方式将彻底失效。

### 1. 数据序列化 (Serialization)

通常我们将 Token 序列存储为二进制格式（如 NumPy 数组），以便快速读取。

```python
import numpy as np

# 假设这是分词器（Tokenizer）输出的 Token 序列
orig_data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.int32)

# 将数据持久化为二进制文件
orig_data.tofile("data.npy")
```

### 2. 惰性加载 NumPy Memmap

Don't want to load the entire data into memory at once (LLaMA data is 2.8TB).
Use memmap to lazily load only the accessed parts into memory.  
memmap 允许我们将磁盘上的文件映射到内存地址空间，但并不立即读取。只有当代码真正访问某个索引（如 data[100:200]）时，操作系统才会将对应的磁盘分页加载到内存中。

```python
# 使用 memmap 惰性加载数据
data = np.memmap("data.npy", dtype=np.int32, mode='r')

# 验证数据一致性，此时仅读取了必要的部分
assert np.array_equal(data[:10], orig_data)
```

### 数据加载器：批处理生成 (Data Loader)

数据加载器（Data Loader）的任务是从海量序列中随机采样，构建用于训练的 Batch。

**核心参数：**
- B (Batch Size)：训练批次大小。
- L (Sequence Length)：上下文窗口长度（如 GPT-3 的 2048）。

### optimizer

在定义好模型结构与数据加载后，优化器（Optimizer）负责根据梯度更新参数。同时，我们需要精确计算训练过程中的内存（Memory）与算力（FLOPs）开销。

### 1. 优化器算法演进逻辑 (Optimization Algorithms)

常见的现代优化器可以看作是在基础随机梯度下降（SGD）上的功能叠加：

* **Momentum (动量)**：$SGD$ + 梯度的**指数加权平均**（用于平滑更新，抑制震荡）。
* **AdaGrad**：$SGD$ + 梯度的**平方累积归一化**（为不同参数提供自适应学习率）。
* **RMSProp**：$AdaGrad$ + 梯度的**平方指数加权平均**（解决 AdaGrad 学习率后期过快衰减的问题）。
* **Adam**：$RMSProp$ + $Momentum$（目前大模型训练的主流选择）。

### 2. Memory

训练时的总显存占用主要由四个部分组成。假设我们使用 **Float32** 数据类型（每个元素占用 4 字节）：

| 显存类别 | 计算逻辑 (基于 Cruncher 模型) | 元素数量 (Counts) |
| :--- | :--- | :--- |
| **Parameters (参数)** | $(D^2 \times \text{layers}) + D$ | `num_parameters` |
| **Gradients (梯度)** | 等于参数数量 | `num_gradients` |
| **Activations (激活值)** | $B \times D \times \text{layers}$ | `num_activations` |
| **Optimizer States (优化器状态)** | 视算法而定（AdaGrad 为参数量的 1 倍） | `num_optimizer_states` |

#### **总显存估算公式 (Float32)**
$$Total\_Memory = 4 \times (num\_parameters + num\_activations + num\_gradients + num\_optimizer\_states)$$

> **核心洞察**：
> * **激活值 (Activations)** 是唯一随 Batch Size ($B$) 线性增长的项。如果遇到显存溢出（OOM），减小 $B$ 是最直接的手段。
> * **优化器状态**：Adam 等复杂优化器通常需要 $2 \times$ 参数量的额外空间（用于存储动量和方差）。

---

### 2. 算力开销审计 (Compute Accounting)

衡量单步（One Step）训练的计算量通常使用 FLOPs（浮点运算次数）。

#### **6N 法则 (The 6N Rule)**
对于线性层占主导的模型，单步训练的算力消耗遵循以下一阶近似：
$$\text{FLOPs} \approx 6 \times B \times \text{num\_parameters}$$

* **前向传播 (Forward)**: $2 \times B \times P$
* **反向传播 (Backward)**: $4 \times B \times P$

---

### 3. Transformer 的复杂性 (Scaling to Transformers)

虽然 Transformer 的计算逻辑（由于 Self-Attention 的 $O(L^2)$ 复杂度）比线性模型更复杂，但基本的审计思路是一致的：
1. **Attention 显存**：随序列长度 $L$ 的平方增长。
2. **算力估算**：在大规模参数下，MatMul 依然占据了绝大部分 FLOPs。

### checkpoint

大规模语言模型的训练往往需要数周甚至数月，过程中难免遇到系统崩溃、任务中断或硬件故障。为了防止前功尽弃，定期将训练状态保存到磁盘（Checkpoints）是工业界的核心规范。

### 1. 为什么需要 Checkpointing？

* **容错性 (Fault Tolerance)**：训练过程中由于显存溢出 (OOM) 或机器宕机导致中断时，可以从最近的检查点恢复。
* **状态对齐**：不仅要保存模型参数（Model Weights），还必须保存优化器状态（Optimizer States，如 AdaGrad 的梯度平方累积），否则续训时的学习率波动会破坏训练稳定性。

---

### 2. 状态字典与保存逻辑 (Saving State)

在 PyTorch 中，我们通过 `state_dict` 提取所有需要持久化的张量，并打包成一个字典进行保存。

```python
model = Cruncher(dim=64, num_layers=3).to(get_device())
optimizer = torch.optim.Adagrad(model.parameters(), lr=0.01)

# 构造检查点字典
checkpoint = {
    "model": model.state_dict(),        # 模型权重
    "optimizer": optimizer.state_dict(), # 优化器状态
    # 通常还会记录当前的 Epoch 或 Iteration
}

# 序列化到磁盘
torch.save(checkpoint, "model_checkpoint.pt")

# Load the checkpoint:
loaded_checkpoint = torch.load("model_checkpoint.pt")
```