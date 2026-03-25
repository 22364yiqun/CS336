## 归一化与稳定性架构演进 (Normalization & Stability Evolution)

在 Transformer 的演进中，归一化层（LayerNorm/RMSNorm）的位置与实现方式直接决定了模型能否在深层结构下稳定收敛。

### 1. 经典布局：Pre-LN vs. Post-LN

这是 2024 年前全行业达成的基本共识，核心在于对“主残差路径”的保护。

| 架构类型 | 结构特点 | 训练稳定性 | 代表模型 |
| :--- | :--- | :--- | :--- |
| **Post-LN** | LN 位于残差相加之后。 | 梯度极易不稳定，对学习率极其敏感。 | BERT, OPT-350M |
| **Pre-LN** | LN 位于子层内部，在残差相加之前。 | **主流选择**。保护了主残差路径信号，支持深层训练。 | GPT-2/3, LLaMA |

> **核心逻辑**：设置 LayerNorm 使其不影响主要的**残差信号路径（Identity Path）**。在 [Xiong 2020] 的研究中证明，Pre-LN 保证了信号在深层网络中的直达性，是模型收敛的关键。

---

### 2. 现代标准：RMSNorm 与硬件效率

现代 SOTA 模型已普遍从 LayerNorm 转向 **RMSNorm**，并全面弃用偏置项（Bias）。

#### **数学定义的简化**
* **LayerNorm**：计算均值与方差。
  $$y = \frac{x - \mathrm{E}[x]}{\sqrt{\mathrm{Var}[x] + \epsilon}} * \gamma + \beta$$
* **RMSNorm**：不减均值，仅按均方根缩放。
  $$y = \frac{x}{\sqrt{||x||^2_2 + \epsilon}} * \gamma$$

#### **为什么选择 RMSNorm？**
* **更高效**：去掉了均值计算和偏置项 $\beta$，减少了参数量。
* **瓶颈优化**：归一化是 **Element-wise** 操作，受限于内存带宽而非算力。尽管它仅占 FLOPs 的 0.17%，却占用了约 25% 的运行时长。RMSNorm 通过减少内存读写，显著提升了吞吐量。
* **全面 No-Bias**：现代模型（如 LLaMA）在 FFN 和注意力层中几乎不再使用偏置项，以换取更好的内存效率和优化稳定性。

---

### 3. 前沿趋势：双重归一化 (Double Norm)

在确定了 Pre-norm 的稳定性后，最新的模型（如 **Gemma 2**, **OLMo 2**）开始引入非残差路径的 Post-norm。

#### **Double Norm 结构逻辑**
1. **Pre-norm**：子层入口处的常规归一化，负责梯度稳定。
2. **Non-residual Post-norm**：在子层计算后、**与主残差路径相加前**再次归一化。
   * **公式**：$x_{l+1} = x_l + \text{Norm}_{out}(\text{Sublayer}(\text{Norm}_{in}(x_l)))$



#### **设计哲学**
* **保护纯净性**：归一化仅在分支（Branch）上进行，**主残差流（Main Stream）始终保持纯净**，不被反复的缩放操作干扰。
* **性能增益**：Gemma 2 等实践证明，这种设计能提供更健康的输出分布，使模型在超大规模参数下依然保持极佳的性能表现。

---

## Activations

### 1. 标准前馈层 (Standard ReLU FFN)
传统的 Transformer（如 GPT-2）使用简单的 **ReLU** 激活函数。其数学表达式为：

$$\text{FF}(x) = \max(0, xW_1)W_2$$

* **核心逻辑**：
    * **第一部分 $\max(0, xW_1)$**：输入 $x$ 经过线性变换 $W_1$ 后，通过 ReLU 函数。ReLU 会将所有负值归零，只保留正值信号。
    * **第二部分 $W_2$**：将激活后的特征投影回模型的原始维度。
* **直觉理解**：这是一种“硬开关”机制，神经元要么处于激活状态（正值），要么完全关闭（零）。

---
### 2. 标准 GELU 前馈层 (Standard GELU FFN)
在 GPT 系列（GPT-1/2/3）中，最常用的激活函数是 **GELU** (Gaussian Error Linear Unit)。

$$\text{FF}(x) = \text{GELU}(xW_1)W_2$$
$$\text{GELU}(x) \coloneqq x \Phi(x)$$

* **$\Phi(x)$**：标准正态分布的累积分布函数（CDF）。
* **直觉理解**：GELU 可以看作是 ReLU 的“平滑版本”。它根据输入值 $x$ 的大小，按概率决定是否保留该值。与 ReLU 不同，它在 $x$ 为负值时仍保留微小的梯度，这有助于深层网络的训练稳定性。

### 3. ReGLU 变体 (ReLU Gated Linear Unit)
**GLU (Gated Linear Unit)** 的核心思想是引入一个“门控路径”来动态控制信息的流动。ReGLU 是其基于 ReLU 的具体实现：

$$\text{FF}_{\text{ReGLU}}(x) = (\max(0, xW_1) \otimes xV)W_2$$



* **核心组件解析**：
    * **$xW_1$ (主路径)**：负责特征提取，并经过传统的 ReLU 激活。
    * **$xV$ (门控路径)**：这是一个**额外的线性变换**。它不经过激活函数，而是直接与主路径的结果进行**逐元素相乘 ($\otimes$)**。
    * **门控机制**：$xV$ 充当了一个“过滤器”或“打分器”，它根据输入的上下文，动态地决定主路径中哪些特征应该被放大，哪些应该被抑制。
* **参数变化**：相比标准 FFN，ReGLU 增加了一个权重矩阵 $V$，这意味着在第一层变换时，参数量和计算量都会增加。

### 4. GeGLU (GELU Gated Linear Unit)
将主路径的激活函数从 ReLU 替换为 **GELU** (Gaussian Error Linear Unit)。

$$\text{FF}_{\text{GeGLU}}(x) = (\text{GELU}(xW_1) \otimes xV)W_2$$

* **GELU 简介**：GELU 在 0 附近更平滑，允许极小的负值通过，减少了 ReLU 带来的“神经元坏死”问题。
* **应用**：常用于早期的一些 Transformer 变体及部分多模态模型。

---

### 5. SwiGLU (Swish Gated Linear Unit) —— 当前最强主流
这是 **LLaMA (Meta)**, **PaLM (Google)** 等顶级模型标配的架构。它将激活函数替换为 **Swish**（也叫 SiLU）。

$$\text{Swish}(x) = x \cdot \text{sigmoid}(x)$$
$$\text{FF}_{\text{SwiGLU}}(x) = (\text{Swish}(xW_1) \otimes xV)W_2$$

## 并行层架构 (Parallel Layers)

### 1. 核心思想：从“串行”转向“并行”
在标准的 Transformer Block 中，计算是线性顺序的：输入先经过自注意力（Attention），其输出再进入前馈网络（FFN）。

* **标准顺序 (Sequential)**:
    $$x_{intermediate} = x + \text{Attention}(\text{LayerNorm}(x))$$
    $$x_{output} = x_{intermediate} + \text{FFN}(\text{LayerNorm}(x_{intermediate}))$$

* **并行架构 (Parallel)**:
    为了提高计算效率，将 Attention 和 FFN 放在同一级，同时对同一个输入进行处理：
    $$x_{output} = x + \text{Attention}(\text{LayerNorm}(x)) + \text{FFN}(\text{LayerNorm}(x))$$

---

### 2. 为什么要这么做？(工程与算法优势)

1.  **LayerNorm 共享 (Shared LN)**:
    原本需要进行两次 LayerNorm 操作，现在只需计算一次，显著减少了内存访问开销。
2.  **算子融合 (Matrix Multiply Fusion)**:
    这是对 **GPU (如 RTX 4060)** 最友好的优化。由于 Attention 的 $Q, K, V$ 投影和 FFN 的第一层线性变换 ($W_1, V$) 都是针对同一个输入 $x$ 的矩阵乘法，我们可以将这些小矩阵**拼成一个巨大的矩阵**进行一次性计算。
    * **结果**：减少了 GPU 内核启动 (Kernel Launch) 次数，大幅提升 **MFU (算力利用率)**。
3.  **计算与通信重叠 (Computation Overlap)**:
    在分布式训练中，Attention 的全量规约 (All-reduce) 通信可以与 FFN 的本地计算同时进行，隐藏通信延迟。

---

## Position embeddings

### 1. 基础位置编码方案 (Basic Variations)

| 类型 | 数学表达 | 核心逻辑 | 代表模型 |
| :--- | :--- | :--- | :--- |
| **正弦余弦编码 (Sine)** | $Embed(x, i) = v_x + PE_{pos}$ | 使用固定频率的 $\sin/\cos$ 叠加，提供某种局部性。 | Original Transformer |
| **绝对位置编码 (Absolute)** | $Embed(x, i) = v_x + u_i$ | 为每个位置（1, 2, 3...）训练一个专门的向量 $u_i$。 | **GPT-1/2/3**, OPT |
| **相对位置编码 (Relative)** | $Embed(x, y, i, j) = f(i-j)$ | 不在输入层加偏置，而是在 **Attention 计算**中注入距离信息。 | T5, Chinchilla |

---

### 2. 核心挑战：为什么需要 RoPE？
理想的相对位置编码应满足：
$$f(x, i), f(y, j) = g(x, y, i - j)$$
即：两个词的内积（注意力得分）只取决于它们的**相对距离 $(i-j)$**，而与它们的绝对位置无关。
* **Sine/Absolute 的局限**：在内积展开后会产生大量与绝对位置 $i$ 或 $j$ 相关的交叉项，不满足位置不变性。

---

### 3. RoPE：旋转位置编码 (Rotary Position Embeddings)


**核心直觉：**
* 我们希望嵌入对绝对位置不敏感。
* **数学事实**：向量的**内积在旋转变换下是不变的**。
* **操作方法**：将向量的坐标两两分组，视作复数，根据其所在的位置 $i$ 旋转特定的角度。

> **比喻**：
> * 位置 0 的词 “we”：旋转 0 度。
> * 位置 1 的词 “know”：旋转 $\theta$ 度。
> * 当我们计算两者的关联时，旋转的“相对差异”保持了距离信息。

#### **RoPE 的实现特点：**
* **乘法结合**：不同于 Sine 编码的“加法”，RoPE 是通过**乘法**（旋转矩阵）施加在 Query 和 Key 上的。
* **无交叉项**：完美实现了位置无关性，且没有 Sine 编码那种复杂的干扰项。
* **外推性**：RoPE 表现出更好的长文本处理能力（Length Extrapolation）。

---
### 4. RoPE 的数学实现 (The Actual Math)

通过分块对角矩阵 $\mathbf{R}_{\Theta,m}^d$ 实现高维空间的旋转：

$$\mathbf{R}_{\Theta,m}^d = \begin{pmatrix} 
\cos m\theta_1 & -\sin m\theta_1 & 0 & 0 & \dots \\ 
\sin m\theta_1 & \cos m\theta_1 & 0 & 0 & \dots \\ 
0 & 0 & \cos m\theta_2 & -\sin m\theta_2 & \dots \\ 
0 & 0 & \sin m\theta_2 & \cos m\theta_2 & \dots \\ 
\vdots & \vdots & \vdots & \vdots & \ddots 
\end{pmatrix}$$



* **分块旋转**：将 $d$ 维向量切分为 $d/2$ 个二维子空间，每个子空间独立旋转。
* **内积保持**：对于位置 $m$ 的 $q$ 和位置 $n$ 的 $k$，其内积满足：
  $$\langle f_q(x, m), f_k(y, n) \rangle = g(x, y, m-n)$$
  结果仅由相对距离 $m-n$ 决定。

### 5. RoPE 的代码实现逻辑 (Implementation & Code)

在实际工程（如 HuggingFace Transformers 库）中，RoPE 的注入遵循严格的流水线顺序。其核心在于：**在投影之后、计算注意力得分之前**进行旋转。

#### **核心步骤分解：**

1. **基础投影 (Usual attention stuff)**：
   * 输入 `hidden_states` 经过线性层 $W_q, W_k, W_v$ 得到 Query, Key, Value。
   * **形状调整**：为了适配高效的注意力计算（如 Flash Attention），需要将张量 `view` 成 `[batch, seq, heads, head_dim]` 并进行维度转置。

2. **获取旋转参数 (Get RoPE matrix cos/sin)**：
   * 根据当前序列的 `position_ids`，从预计算好的缓存或 `rotary_emb` 模块中提取对应的 $\cos$ 和 $\sin$ 值。
   ```python
   cos, sin = self.rotary_emb(value_states, position_ids)

---

## Hyperparameters

### 1. 惊人的共识：超参数 $d_{ff}$ 与 $d_{model}$ 的比例

在 Transformer 架构的设计中，前馈网络维度 ($d_{ff}$) 与模型隐藏层维度 ($d_{model}$) 之间存在一个长期演进的“黄金比例”。

#### **核心共识：$d_{ff} = 4 d_{model}$**
这是自原始 Transformer 论文以来最通用的设定。
* **逻辑**：在该比例下，模型在计算效率与表达能力之间达到了极佳的平衡。
* **适用范围**：几乎所有传统的、非门控（Non-GLU）模型。

---

#### **例外情况 #1：GLU 变体 (2/3 缩放法则)**
如前所述，由于 GLU 变体（如 SwiGLU, ReGLU）引入了额外的权重矩阵 $V$，为了保持参数总量不变，通常会将维度缩小为原来的 **2/3**。

* **计算推导**：
  $$4 \times \frac{2}{3} = \frac{8}{3} \approx 2.67$$
* **结论**：在现代大模型中，该比例通常落在 **2.5 到 3.5** 之间。

---

### 2. 超参数异常情况 #2：T5 的激进设定 (The T5 Exception)

虽然大多数语言模型在超参数选择上非常保守（遵循 4x 或 2.67x 比例），但 **T5 (Text-to-Text Transfer Transformer)** [Raffel et al. 2020] 采取了极其大胆的设计逻辑。

#### **核心案例：T5-11B 模型**
在 T5 的 110 亿参数版本中，设计者设置了一个令人吃惊的维度比例：
* **$d_{ff} = 65,536$**
* **$d_{model} = 1024$**
* **倍率关系**：**64 倍乘数** (64-times multiplier)。

---

#### **为什么 T5 要这么做？ (设计动机)**
讲义中引用了原论文的解释，核心在于**硬件计算效率**：
1. **加速器优化**：现代硬件加速器（如 Google 自研的 **TPU**）在处理**大型、稠密矩阵乘法**时效率最高。
2. **算力倾斜**：T5 团队选择有意识地将参数量和计算量倾斜给 FFN 层，因为在大规模矩阵运算中，这种结构能更好地利用硬件的峰值算力。
3. **参数分布**：通过维持较小的 $d_{model}$ 但极大的 $d_{ff}$，模型可以在保持较快特征传递的同时，拥有巨大的参数“知识库”。

### 3. 总结：我们能从模型维度超参数中学到什么？

通过对比标准模型与 T5 的极端案例，我们可以得出关于架构设计的几点核心结论：

#### **1. “默认”选择的稳健性 (The 'Default' Robustness)**
* **主流共识**：$d_{ff} = 4d_{model}$（标准 FFN）和 $d_{ff} = 2.66d_{model}$（GLU 变体）在几乎所有现代 LLM 中都表现出色。
* **设计意义**：这些比例不仅是经验公式，更是经过大规模算力验证的“性能/效率”平衡点。

#### **2. 架构选择并非“刻在石头上” (Not Written in Stone)**
* **突破常规**：T5 的案例证明了即便采用 $d_{ff} = 64d_{model}$ 这种激进的维度比例，模型依然能够正常收敛并工作。
* **灵活性**：这提示研究者，超参数空间仍有巨大的探索余地，特定的硬件环境或任务需求可能催生出完全不同的最优比例。

#### **3. 激进设计的“退潮”与回归 (The Return to Standard)**
* **版本演进**：T5 的后续改进版 **T5 v1.1** 放弃了原有的 64 倍乘数。
* **回归标准**：T5 v1.1 转而采用了更为标准的 **2.5 倍 GeGLU** 比例。
* **结论**：这暗示了超大倍率（如 64x）在长期的工程实践中很可能是**次优（Suboptimal）**的。过宽的 FFN 虽然单次计算效率高，但在参数信息的有效利用率上可能不如更深、更均衡的结构。

---

### 4. 惊人的共识 #2：Head-dim 与 Model-dim 的比例

在多头注意力机制（MHA）中，隐藏层的总维度（$d_{model}$）与注意力头的数量（$num\_heads$）及每个头的维度（$head\_dim$）之间存在一个核心比例关系：

#### **核心公式：$Ratio = \frac{num\_heads \times head\_dim}{d_{model}}$**

* **理想设定**：在大多数模型中，这个比例通常等于 **1**。
* **物理意义**：这意味着所有注意力头的输出维度之和正好等于模型的隐藏层维度，不存在信息的压缩或冗余映射。

---

#### **代表性模型比例对比 (Attention Hyperparameters)**

| 模型名称 (Model) | $num\_heads$ | $head\_dim$ | $d_{model}$ | **Ratio (比例)** |
| :--- | :--- | :--- | :--- | :--- |
| **GPT-3** | 96 | 128 | 12,288 | **1.0** |
| **LLaMA-2** | 64 | 128 | 8,192 | **1.0** |
| **T5 v1.1** | 64 | 64 | 4,096 | **1.0** |
| **LaMDA** | 128 | 128 | 8,192 | **2.0** |
| **PaLM** | 48 | 256 | 18,432 | **1.48** |
| **T5 (Original)** | 128 | 128 | 1,024 | **16.0** (极端异常) |

---

### 5. 模型纵横比 (Aspect Ratios)：深还是宽？

在确定了组件内部比例后，架构设计面临宏观布局的选择：模型应该是**更深**（增加层数 $n_{layer}$）还是**更宽**（增加维度 $d_{model}$）？

#### **核心指标：$d_{model} / n_{layer}$ 比例**
讲义对比了多个主流模型，发现了一个惊人的趋同现象。
Ratios = 100



| 模型名称 (Model) | $d_{model} / n_{layer}$ 比例 | 架构倾向 |
| :--- | :--- | :--- |
| **BLOOM** | **205** | 极宽的设计。 |
| **T5 v1.1** | **171** | 均衡偏宽。 |
| **PaLM (540B)** | **156** | 巨型模型的稳定选择。 |
| **GPT-3 / OPT / Mistral / Qwen** | **128** | **行业标准“甜点位”**。 |
| **LLaMA / LLaMA-2 / Chinchilla** | **102** | 相对偏深，追求参数利用率。 |
| **T5 (11B)** | **43** | 极端偏深。 |
| **GPT-2** | **33** | 早期模型的深长结构。 |

---

* **深度的局限性 (The Limits of Depth)**：
    * **不可并行性**：增加层数具有明显的局限。由于每一层必须等待前一层计算完成，因此深度在不同机器或设备之间是**不可并行化**的。
    * **推理延迟**：极深的模型会导致极高的序列化延迟，每一层都必须顺序通过。
* **宽度的优势**：
    * 相比之下，增加宽度（$d_{model}$）更容易在成千上万个设备上实现并行化。

---

### 6. 词表大小的典型规模 (Typical Vocabulary Sizes)

词表大小的设计取决于模型的任务目标（单语言 vs 多语言）。

#### **1. 单语言模型 (Monolingual Models)**
* **词表范围**：通常在 **30k - 50k** 之间。
* **代表模型**：
    * **Original Transformer**: 37,000
    * **GPT-2/3**: 50,257
    * **LLaMA**: 32,000

#### **2. 多语言/生产系统 (Multilingual / Production Systems)**
* **词表范围**：通常在 **100k - 250k** 之间，以覆盖多种语言的子词（Subwords）。
* **代表模型**：
    * **mT5 / PaLM**: ~250,000
    * **GPT-4**: 100,276
    * **Command A**: 255,000
    * **Qwen 15B**: 152,064

---

在预训练阶段（Pretraining），是否需要正则化是一个存在争议但逐渐趋于共识的话题。

#### **核心逻辑：预训练需要正则化吗？**
* **反对观点**：
    * **数据量极大**：目前的训练数据通常达到万亿级（Trillions of tokens），远超模型参数量。
    * **单次训练 (Single Pass)**：SGD 通常只对语料库进行一次遍历，模型很难通过“死记硬背”产生过拟合。
* **实际操作**：尽管逻辑上不需要，但各大模型在实践中表现各异。

---

### 7. **Dropout 与权重衰减 (Weight Decay) 实践对比**

大多数现代模型在论文中很少讨论 Dropout，这通常意味着它们**不使用** Dropout。

| 模型名称 (Model) | Dropout | 权重衰减 (Weight Decay) | 趋势观察 |
| :--- | :--- | :--- | :--- |
| **Original Transformer** | 0.1 | 0 | 早期标准设定。 |
| **GPT-2 / GPT-3** | 0.1 | 0.1 | 维持了 Dropout 以保证泛化。 |
| **T5 v1.1 / LLaMA** | **0** | **0.1** | **现代主流**：弃用 Dropout，仅保留权重衰减。 |
| **PaLM** | 0 | 变量 (Variable) | 针对超大规模集群优化。 |
| **Qwen 14B** | 0.1 | 0.1 | 少数在 2023 年后仍坚持 Dropout 的模型。 |

---

#### **为什么大模型仍在使用权重衰减？**
根据 [Andriushchenko et al. 2023] 的研究，大模型使用权重衰减（Weight Decay）的目的已发生变化：

1. **并非为了防止过拟合**：在海量数据面前，过拟合不再是首要威胁。
2. **学习率交互**：权重衰减会与**余弦学习率调度 (Cosine Schedule)** 产生复杂的交互作用，有助于维持训练梯度的稳定性。
3. **参数范数控制**：通过限制权重的大小，防止模型在长期训练中出现数值不稳定的现象（如梯度爆炸）。

---

## Stability tricks

### 1. 输出层 Softmax 稳定性与 z-loss 技巧 (The 'z-loss' Trick)

在超大规模模型（LLM）预训练中，Softmax 层由于涉及**指数运算 (Exponentials)** 和**除法**，极易导致数值不稳定（如梯度爆炸、溢出或 Loss Spike）。

#### **1. 核心问题：Softmax 的不良行为**
* **指数爆炸**：$e^{x}$ 在 $x$ 较大时会迅速超出浮点数表示范围（Overflow）。
* **零除风险**：若分母归一化项过小，会导致数值未定义（Underflow）。
* **输出层不稳定性**：训练后期 Logits 的极值会导致交叉熵损失剧烈波动。

---

#### **2. 数学推导与解决方案**
标准的 Log-Softmax 计算公式如下：
$$\log(P(x)) = \log \left( \frac{e^{U_r(x)}}{Z(x)} \right) = U_r(x) - \log(Z(x))$$
其中，$Z(x)$ 是归一化因子（配分函数）：$Z(x) = \sum_{r'=1}^{|V|} e^{U_{r'}(x)}$。

为了提高稳定性，**PaLM** 率先引入了辅助损失函数 **z-loss**：
$$L_{total} = \sum_{i} \left[ \log(P(x_i)) - \alpha \cdot \log^2(Z(x_i)) \right]$$

* **核心逻辑**：通过惩罚 $\log^2(Z)$，强制让归一化因子的对数值保持在 **0** 附近。
* **工程设定**：通常设置辅助损失系数 $\alpha = 10^{-4}$。这能防止 Logits 盲目漂移，显著提升数值稳定性。

---

### 2. Attention Softmax 稳定性：QK Norm 技巧

除了针对输出层的 z-loss，现代模型在 **注意力机制内部** 也引入了稳定性优化，即 **QK Norm**。

#### **1. 核心问题：注意力分数爆炸 (Attention Score Explosion)**
在标准 Transformer 中，注意力分数的计算为：
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
随着模型规模（参数量和训练 Token 数）的增加，Query ($Q$) 和 Key ($K$) 的模长会不受控地增长。这会导致：
* **Softmax 饱和**：导致梯度消失，模型停止学习。
* **数值溢出**：在 FP16/BF16 精度下触发 `NaN`，引发训练崩溃。

---

#### **2. 解决方案：QK Norm**
在进行点积（Dot-product）之前，分别对 Query 和 Key 进行归一化处理（通常使用 **RMSNorm** 或 **LayerNorm**）：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{\text{Norm}(Q) \cdot \text{Norm}(K)^T}{\sqrt{d_k}}\right)V$$

* **作用**：强制将 $Q$ 和 $K$ 的特征分布限制在合理的数值区间内。
* **优势**：
    * **极高的稳定性**：几乎完全消除了注意力层的数值不稳定性。
    * **加速收敛**：使模型对学习率（Learning Rate）的波动更具鲁棒性。



---

#### **3. 技术演进与代表模型**

QK Norm 最初并非为语言模型设计，而是为了解决视觉和多模态模型中严重的梯度不稳定问题：

* **起源 (Vision & Multimodal)**：
    * **Dehghani et al. (2023)**：在视觉 Transformer (ViT) 研究中发现其对缩放极具意义。
    * **Idefics / Chameleon**：多模态大模型为了融合图像特征，必须使用 QK Norm 来对齐不同模态的量级。

* **现代 LLM 的标配 (2024-2025)**：
    | 模型名称 (Model) | 备注 |
    | :--- | :--- |
    | **Gemma 2** | Google 现代轻量级模型的稳定性基石。 |
    | **DCLM** | 验证了在超大规模数据集上 QK Norm 的必要性。 |
    | **OLMo 2** | 2025 年发布的 SOTA 开源模型，将此作为核心架构改进。 |

---

### 3. Logit 软截断 (Logit Soft-capping)

为了进一步防止 Logits 在训练过程中“爆炸”（数值过大导致的不稳定），除了 z-loss 和 QK Norm 之外，另一种强力手段是使用 **Tanh** 函数进行软截断。

#### **1. 核心公式 (The Function)**
通过将 Logits 映射到一个有限的范围内，确保其值始终处于 $[-soft\_cap, +soft\_cap]$ 之间：

$$\text{logits} \leftarrow \text{soft\_cap} \cdot \tanh\left(\frac{\text{logits}}{\text{soft\_cap}}\right)$$

* **实现逻辑**：当 Logits 较小时，$\tanh(x) \approx x$，对模型表达能力几乎无损；当 Logits 试图冲向无穷大时，$\tanh$ 会将其平滑地限制在预设的阈值内。

---

#### **2. 工程实践：Gemma 2 的设定**
根据 Google 的实践，通常在 **自注意力层 (Self-attention)** 和 **最终输出层 (Final layer)** 分别设置不同的阈值：

| 应用位置 | soft_cap 参数值 |
| :--- | :--- |
| **自注意力层 (Attention Layers)** | **50.0** |
| **最终输出层 (Final Layer)** | **30.0** |

---

#### **3. 优缺点权衡 (Trade-offs)**
* **优点**：
    * **强制稳定性**：从数学上杜绝了数值爆炸的可能性。
    * **提升精度**：如表中所示，在部分配置下（如 QK_norm），配合 Soft-capping 能获得更低的困惑度 (Perplexity, 10.84 vs 11.19)。
* **缺点/风险**：
    * **计算开销**：引入了额外的 $\tanh$ 运算，可能对推理性能有微弱影响。
    * **收敛特性改变**：过度截断可能会限制模型学习极其确定的概率分布（即无法输出接近 1.0 的置信度）。

---