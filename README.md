# build-llm-from-scratch

# 从零构建大语言模型 | Build a Large Language Model from Scratch

> 不依赖现成的大语言模型 API，仅使用 Python 和 PyTorch，从零开始构建、训练属于自己的 GPT 模型。

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)
![Language](https://img.shields.io/badge/Language-中文-red)

## 📖 课程介绍

你每天都在使用 ChatGPT，但你真的知道大语言模型是如何工作的吗？

如果不依赖任何现成的大语言模型 API，仅使用 Python 和 PyTorch，你能否从零开始构建一个属于自己的 GPT 模型？

《从零构建大语言模型》是一门面向中文学习者的大语言模型原理与编程实践课程。

本课程从最基础的文本处理出发，逐步深入词嵌入、自注意力机制、Transformer 架构、GPT 模型构建、模型预训练、文本生成以及模型微调。

我们不仅学习如何使用大语言模型，更重要的是理解大语言模型是如何被构建出来的。

**从一行行代码开始，亲手构建自己的 GPT。**

本仓库用于存放课程配套代码、Jupyter Notebooks 和实践项目。

## 🎯 学习目标

完成本课程后，你将能够：

- 理解大语言模型的核心原理与工作机制。
- 使用 PyTorch 实现神经网络及其训练过程。
- 理解 Tokenization、Token Embedding 和 Positional Embedding。
- 从零实现 Self-Attention、Causal Attention 和 Multi-Head Attention。
- 从零构建完整的 Transformer Block。
- 实现基于 Decoder-only Transformer 架构的 GPT 模型。
- 使用自己的文本数据预训练 GPT。
- 理解 Loss Function、Backpropagation 和模型优化过程。
- 实现 Temperature Scaling 和 Top-k Sampling 等文本生成策略。
- 保存、加载并使用训练完成的模型。
- 加载 GPT-2 预训练权重。
- 对大语言模型进行分类微调和指令微调。

## 📚 课程目录

课程分为四个部分，共十二个核心模块。

### Part I：基础知识

| 模块 | 课程主题 | 核心内容 |
|---|---|---|
| 01 | 大语言模型入门 | LLM、Transformer、GPT、预训练与微调 |
| 02 | PyTorch 基础 | Tensor、Autograd、神经网络、训练循环 |
| 03 | 文本分词 | Tokenization、Vocabulary、Token ID、BPE |
| 04 | 词嵌入与数据准备 | Embedding、Dataset、DataLoader |

### Part II：从零构建 GPT

| 模块 | 课程主题 | 核心内容 |
|---|---|---|
| 05 | 自注意力机制 | Attention Score、Q/K/V、Softmax |
| 06 | 因果注意力与多头注意力 | Causal Mask、Dropout、Multi-Head Attention |
| 07 | 构建 Transformer Block | LayerNorm、GELU、Feed-Forward Network、Residual Connection |
| 08 | 从零构建 GPT 模型 | GPT Architecture、Forward Pass、Output Head |

### Part III：模型训练与推理

| 模块 | 课程主题 | 核心内容 |
|---|---|---|
| 09 | 大语言模型预训练 | Cross-Entropy Loss、Optimizer、Training Loop |

## 🚀 课程实践项目：莎士比亚 GPT

**Shakespeare GPT — Train Your Own Language Model**

在课程实践项目中，我们将使用莎士比亚的文学作品作为训练数据，从零构建并训练一个小型 GPT 模型，使其逐渐学习莎士比亚作品的语言风格、文本结构和表达方式。

项目包含以下完整流程：

1. 下载并处理莎士比亚文本数据集。
2. 构建 Tokenizer 和训练数据管线。
3. 从零实现 GPT 模型。
4. 使用 PyTorch 训练模型。
5. 观察 Training Loss 和 Validation Loss。
6. 保存训练完成的模型权重。
7. 加载模型并执行文本生成。
8. 调整 Temperature 和 Top-k 参数。
9. 通过交互式输入与自己的 GPT 模型进行文本生成实验。

训练数据集：[Tiny Shakespeare Dataset](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)

通过这个项目，你将亲眼看到一个最初只能随机生成文本的模型，如何通过训练逐渐学习语言规律。

需要注意的是，本项目旨在帮助学习者理解大语言模型的训练与推理机制，而不是复现商业级大语言模型的能力。

## 💻 环境配置

### 1. 克隆代码仓库

```bash
git clone https://github.com/csytang/build-llm-from-scratch.git

cd build-llm-from-scratch
```

### 2. 创建 Python 虚拟环境

```bash
python3 -m venv .venv
```

macOS / Linux：

```bash
source .venv/bin/activate
```

Windows：

```bash
.venv\Scripts\activate
```

### 3. 安装基础依赖

```bash
pip install torch numpy matplotlib tiktoken jupyter
```

PyTorch 安装指南：https://pytorch.org/get-started/locally/

### 4. 启动 Jupyter Notebook

```bash
jupyter notebook
```

打开对应课程的 Notebook，按照课程顺序运行代码。

## 🖥️ 硬件要求

本课程以理解模型原理和实现过程为主要目标，不要求使用大型 GPU 集群。

| 计算设备 | 推荐用途 |
|---|---|
| CPU | 基础知识、Attention 实验、模型构建 |
| Apple Silicon GPU（MPS） | 小型 GPT 模型训练 |
| NVIDIA GPU（CUDA） | 加速模型训练与微调 |
| Google Colab | 云端 Notebook 与 GPU 实验 |

建议根据设备的计算能力和内存大小调整模型配置、Batch Size 和训练轮数。

## 👥 适合人群

- 希望深入理解大语言模型原理的学习者。
- 人工智能、计算机科学及相关专业的学生。
- 希望进入 AI 或 LLM 领域的软件工程师。
- 希望掌握 PyTorch 和 Transformer 的开发者。
- 希望从使用大语言模型进一步走向构建大语言模型的研究人员。

建议具备基础 Python 编程能力。

不要求提前掌握 Transformer、大语言模型或深度学习框架。

## ✨ 课程特色

- **中文教学**：使用中文系统讲解大语言模型的核心技术。
- **从零实现**：使用 PyTorch 逐步实现 GPT 的核心组件，而不是直接调用封装好的 GPT 模型。
- **原理与代码结合**：通过数学公式、可视化和代码实验理解模型。
- **张量维度分析**：跟踪数据在模型内部的形状变化。
- **完整技术链路**：覆盖数据处理、模型构建、预训练、推理和微调。
- **项目驱动**：通过实际项目验证所学知识。
- **循序渐进**：从基础 Python 和 PyTorch 逐步过渡到完整的大语言模型。

## 🎬 课程视频

课程视频与配套教学内容将陆续发布。

本 GitHub 仓库主要提供课程配套代码及实践资源。

完整课程还将包含原理讲解、架构可视化、数学推导、代码演示和项目实践。

## 📖 参考资料

本课程参考以下书籍、论文及技术文档，并结合独立的教学设计、代码演示和实践项目组织课程内容。

- Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning Publications.
- Vaswani et al., *Attention Is All You Need*, 2017.
- OpenAI, *Language Models are Unsupervised Multitask Learners*, 2019.
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [OpenAI tiktoken](https://github.com/openai/tiktoken)
- [Sebastian Raschka — LLMs from Scratch](https://github.com/rasbt/LLMs-from-scratch)

## 🤝 反馈与贡献

如果你在学习过程中发现代码错误、运行问题或有其他建议，欢迎通过以下方式参与：

- 提交 GitHub Issue。
- 提交 Pull Request。
- 分享你的学习笔记和实验结果。
- 分享你自己训练的大语言模型。

## 📄 版权与许可

本仓库为《从零构建大语言模型》课程的配套代码仓库。

代码的使用与分发遵循仓库所附的许可证（如有）。第三方代码、模型及数据集遵循其各自的许可协议。

课程视频、教学幻灯片及其他原创教学材料不自动适用代码仓库的许可协议。

## ⭐ 支持本项目

如果本项目对你的学习、研究或工作有所帮助，欢迎给仓库一个 Star。

你的支持将帮助本课程持续更新和完善。

---
