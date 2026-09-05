<div align="center">

# 📄 Document AI：从 OCR 到 Agentic 文档抽取

**六个渐进式实验，完整走通文档智能的技术演进：从 1985 年的模板匹配，到能"看懂"图表与手写体的智能体抽取。**

[![Python](https://img.shields.io/badge/Python-3.10%20~%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.1.20-1C3C3C?logo=langchain&logoColor=white)](https://python.langchain.com/)
[![PaddleOCR](https://img.shields.io/badge/PaddleOCR-3.0-0062B0)](https://github.com/PaddlePaddle/PaddleOCR)
[![LandingAI ADE](https://img.shields.io/badge/LandingAI-ADE-6D28D9)](https://landing.ai/)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-EF9421)](./LICENSE)

[快速开始](#快速开始) · [六个实验](#六个实验) · [技术选型对比](#技术选型对比) · [常见问题](#常见问题)

</div>

---

## 🎯 这个仓库解决什么问题

把一份 PDF 变成结构化数据，听起来是个已解决的问题 —— 直到你真的去做。

传统 OCR 能把像素变成字符，但它读不出**上下文**：表格的表头属于哪一列、图表里的折线在讲什么趋势、多栏排版应该先读左栏还是通读整行、手写的 `$7.95` 会不会被认成 `$7.99`。而这些恰恰决定了下游数据能不能用。

本仓库用 **6 个可运行的实验**，把这条演进路径完整走一遍：

```
Tesseract        →  PaddleOCR        →  Agentic 混合管线   →  LandingAI ADE      →  RAG
模板匹配时代         深度学习时代          自建工具编排           视觉原生抽取          问答落地
(读得出字)          (读得更准)           (读得懂结构)           (端到端可溯源)        (能被追问)
```

每个实验都会**主动暴露上一代方案的失败**，再用下一代技术解决它 —— 而不是只演示成功路径。这是本仓库和普通 API 调用示例最大的区别。

> 📚 **来源**：本仓库为 DeepLearning.AI 与 [LandingAI](https://landing.ai/) 合作出品的短课程
> [《Document AI: From OCR to Agentic Doc Extraction》](https://www.deeplearning.ai/short-courses/document-ai-from-ocr-to-agentic-doc-extraction/)
> （讲师 David Park、Andrea Kropp）的学习实践记录，含个人整理、注释与工程化改造。

---

## 📊 仓库概览

| 指标 | 数值 |
|------|------|
| 实验数量 | 6 个 Jupyter Notebook |
| 代码单元 | 146 个（约 1,875 行） |
| 示例文档 | 39 份（发票、收据、账单、10-K、手写答卷、宜家图纸、原产地证…） |
| 技术栈跨度 | Tesseract → PaddleOCR → LayoutLMv3 → GPT-4o/5-mini → LandingAI DPT-2 |

---

## 🧪 六个实验

> 目录名沿用课程原始编号（L2/L4/L6/L8/L9/L11），与课程视频章节一一对应，便于对照学习。

### `L2` — 传统 OCR 的能力边界
**Tesseract + 正则 + LangChain Agent**

先建一个最朴素的管线：OCR 读字，正则抽字段。然后看它怎么崩：

- 正则 `Tax\s*\$?([0-9.,]+)` 匹配失败 —— OCR 实际输出的是 `Tax @`
- 正则抢先匹配到 `Sub Total` 而非 `Total`
- 上标 `10²⁰` 被读成撇号，小数点变成感叹号，多栏表格错位
- 收据首行真值 `$7.95` 被误读为 `$7.99`，导致整张账单核算结论错误

**核心洞察**：换成 LLM 做抽取能救回一部分（它能理解"Sub Total 不是 Total"），但**OCR 层的字符级错误无法在下游被修复**。垃圾进，垃圾出。

<sub>📁 `invoice.png` · `table.png` · `fill_in_the_blanks.jpg` · `receipt.jpg`</sub>

---

### `L4` — 深度学习 OCR 与版面检测
**PaddleOCR（PP-OCRv5）+ LayoutDetection**

同一批文档换上深度学习 OCR，对比提升与残留问题：

- 自动纠偏、去噪、旋转矫正；输出文本 + 置信度 + 多边形框
- 同一张收据，PaddleOCR 读对了 Tesseract 读错的金额
- 引入版面检测，识别 `text` / `table` / `chart` / `paragraph_title` / `footer` 等区域类型

**仍未解决**：图表未被识别为独立区域（坐标轴标签存在但缺失语义关联）；多栏文章仍被横向通读，导致左右栏句子被拼接成乱句。

<sub>📁 `report.png` · `article.jpg` · `bank_statement.png` · `handwritten.jpg`</sub>

---

### `L6` — 自建 Agentic 文档理解管线
**PaddleOCR + LayoutReader(LayoutLMv3) + VLM 工具 + LangChain Agent**

<div align="center"><img src="./L6/architecture.png" width="620" alt="架构图"/></div>

这是全仓库工程量最大的一课（573 行代码），从零拼装一条智能体管线：

1. **PaddleOCR** 提取文本与坐标框
2. **LayoutReader** 预测阅读顺序 —— 解决 L4 的多栏乱序问题（bbox 归一化到 0–1000 送入 LayoutLMv3）
3. **版面检测** 切分区域，裁剪出图表/表格子图
4. **两个 VLM 工具**：`AnalyzeChart` 与 `AnalyzeTable`，各自带专用提示词
5. **LangChain Agent** 按问题类型自主决定调用哪个工具

**代价**：4 个模型、多次 API 调用、大量胶水代码，且表格工具在复杂布局上仍会产生幻觉。这个"痛"正是下一课的动机。

<sub>⚠️ 本课内置了 CC BY-NC-SA 许可的 [layoutreader](https://github.com/ppaanngggg/layoutreader)，详见 [NOTICE](./NOTICE)</sub>

---

### `L8` — Agentic Document Extraction 实战
**LandingAI ADE：Parse + Extract 双 API**

把上一课的四个模型换成两个 API 调用，并挑战真正难解析的文档：

| 难点类型 | 示例文档 | 传统方案为何失败 |
|---------|---------|----------------|
| 流程图 | `hr_process_flowchart.png` | 箭头指向多方向，"选定候选人"在页面上位于"背景调查通过"**上方**，但逻辑上在其后 |
| 千级单元格大表 | `sales_volume.png` | 超 1,000 个单元格 + 合并行列，LLM 无法在上下文中容纳全部数字，必然幻觉 |
| 手写表单 | `patient_intake.pdf` | 手写 + 复选框 + 圈选混合 |
| 手写数学 | `calculus_BC_answer_sheet.jpg` | 积分号、根号、分数需要视觉符号理解 |
| 纯图无字 | `ikea-assembly.pdf` | 全靠图示表达，需切换 `dpt-1-latest` 获取更细粒度描述 |
| 印章签名 | `certificate_of_origin.pdf` | 弧形排列的印章文字 + 手写签名 |

**关键能力 —— 视觉溯源（visual grounding）**：每个抽取字段都带回 chunk ID 与归一化边界框，可反查其在原页面的精确位置。这是构建人工复核界面（human-in-the-loop）的基础，也是审计场景的硬需求。

<sub>📁 `difficult_examples/` 下 9 份高难度文档 · JSON Schema 定义嵌套抽取结构</sub>

---

### `L9` — 端到端业务管线：贷款材料自动审核
**批量分类 + Pydantic Schema + 三重业务校验**

模拟银行贷款审核场景，处理 5 份用户上传的混合材料：

1. **分类**：先用 `DocType` Schema 判定每份文档类型（身份证 / 银行流水 / W2 / 投资对账单 / 工资单）
2. **按类抽取**：每种类型套用对应的 Pydantic Schema，取各自关注字段
3. **可视化复核**：生成两套标注图 —— 全部 chunk 版 + 仅抽取字段版（后者用于人工复核界面）
4. **业务校验**：
   - ✅ 姓名一致性 —— 跨 5 份文档的姓名字段是否属于同一人
   - ✅ 文档时效性 —— 提取并校验各文档年份
   - ✅ 资产合计 —— 汇总银行与投资余额，判定贷款资格

**为什么用 Pydantic 而非 JSON Schema**：类型校验、字段描述、枚举约束都能在 Python 侧静态表达，出错更早被发现。

<sub>📁 `input_folder/` 5 份输入 · `results/` 与 `results_extracted/` 标注输出</sub>

---

### `L11` — 让文档可被追问：RAG 落地
**ADE chunks + ChromaDB + LangChain 检索链**

以 Apple 10-K 年报（含大量财务表格）为语料，构建带溯源的问答系统：

- ADE 输出的 chunks 天然是**语义完整**的检索单元（表格不会被腰斩），这是 ADE 相比固定长度切分的直接优势
- chunk 元数据（`chunk_type` / `page` / `bbox`）写入向量库，支撑**混合检索**：语义相似度 + 元数据过滤（如"只在 table 类型中检索营收数据"）
- 检索结果附带视觉定位图 —— 答案可以被追溯到原文档的具体位置
- 用 `create_retrieval_chain` 完成跨年度趋势类提问（如"iPhone 2023 vs 2022 营收变化"）

<sub>📁 `apple_10k.pdf` · `ade_outputs/` 预解析结果（markdown + chunks JSON）</sub>

---

## ⚡ 快速开始

### 1. 环境准备

```bash
git clone https://github.com/linhongyu510/103Document-AI-From-OCR-to-Agentic-Doc-Extraction.git
cd 103Document-AI-From-OCR-to-Agentic-Doc-Extraction

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> ⚠️ **Python 版本**：建议 **3.10 – 3.12**。`paddlepaddle==3.0.0` 尚未提供 3.13+ 的官方 wheel，高版本会安装失败。

### 2. 系统依赖（仅 L2 需要）

Tesseract 是系统级程序，`pip install pytesseract` 只装了 Python 包装层：

```bash
# macOS
brew install tesseract

# Ubuntu / Debian
sudo apt-get install -y tesseract-ocr

# Windows：下载安装包并将安装目录加入 PATH
# https://github.com/UB-Mannheim/tesseract/wiki
```

### 3. 配置密钥

```bash
cp .env.example .env    # 然后填入自己的密钥
```

各实验所需变量（**按需填写，不跑的实验可留空**）：

| 变量 | 用于 | 获取方式 |
|------|------|---------|
| `OPENAI_API_KEY` | L4 / L6 / L11 | [platform.openai.com](https://platform.openai.com/api-keys) |
| `LLM_API_KEY` `LLM_BASE_URL` `LLM_MODEL_ID` | L2（显式读取，需单独配置） | 同上，或第三方兼容网关 |
| `VISION_AGENT_API_KEY` | L8 / L9 | [LandingAI 官方指引](https://docs.landing.ai/ade/agentic-api-key)（登录 [va.landing.ai](https://va.landing.ai/) 后在 API Key 页生成） |

### 4. 运行

```bash
jupyter lab
```

按 `L2 → L4 → L6 → L8 → L9 → L11` 顺序阅读效果最佳 —— 每一课的动机都来自上一课暴露的问题。

<details>
<summary><b>首次运行会自动下载模型权重（点击展开）</b></summary>

- **L4 / L6**：PaddleOCR 检测 + 识别 + 版面模型（约数百 MB）
- **L6**：`hantian/layoutreader`（基于 LayoutLMv3-large）
- 权重下载到本地缓存目录，不占用仓库体积，已在 `.gitignore` 中排除

</details>

---

## 🔍 技术选型对比

六个实验跑完后，横向结论如下：

| 维度 | Tesseract | PaddleOCR | 自建 Agentic 管线 | LandingAI ADE |
|------|-----------|-----------|------------------|---------------|
| **技术代际** | 模板匹配 / 传统算法 | 深度学习 | 多模型编排 | 视觉原生大模型 |
| **文本准确率** | 低（易错字符） | 较高 | 较高 | 高 |
| **表格结构** | ❌ 错位 | ⚠️ 部分 | ⚠️ 复杂表易幻觉 | ✅ 含合并单元格 |
| **图表语义** | ❌ | ❌ 仅标签文字 | ✅ VLM 解读 | ✅ |
| **阅读顺序** | ❌ | ❌ 多栏乱序 | ✅ LayoutReader | ✅ |
| **手写体** | ❌ | ⚠️ 勉强 | ⚠️ | ✅ 含数学符号 |
| **视觉溯源** | ❌ | 仅 bbox | 需自建 | ✅ 字段级 |
| **工程成本** | 低 | 低 | **高**（4 模型 + 胶水代码） | 低（2 个 API） |
| **数据私有性** | ✅ 本地 | ✅ 本地 | ⚠️ VLM 需外发 | ⚠️ 云端 API |
| **成本模型** | 免费 | 免费 | 按 token | 按页计费 |

**怎么选**：数据不能出内网 → PaddleOCR 自建；文档规整（固定版式发票）→ PaddleOCR 够用；文档复杂多样且要求可审计 → ADE；需要完全掌控每个环节或做研究 → 参考 L6 的自建路线。

---

## 📁 目录结构

```
.
├── L2/                     # 实验 1：Tesseract OCR 的能力边界
├── L4/                     # 实验 2：PaddleOCR + 版面检测
├── L6/                     # 实验 3：自建 Agentic 管线
│   ├── architecture.png    #   架构图
│   └── layoutreader/       #   内置第三方库（CC BY-NC-SA，见 NOTICE）
├── L8/                     # 实验 4：ADE Parse + Extract
│   ├── difficult_examples/ #   9 份高难度文档
│   └── utility_example/    #   账单抽取完整示例
├── L9/                     # 实验 5：贷款审核端到端管线
│   ├── input_folder/       #   5 份输入材料
│   ├── results/            #   全 chunk 标注图
│   └── results_extracted/  #   仅抽取字段标注图
├── L11/                    # 实验 6：RAG 问答
│   ├── apple_10k.pdf       #   Apple 年报语料
│   └── ade_outputs/        #   预解析结果（markdown + chunks）
├── helper.py               # 可视化工具唯一实现（边界框、PDF 渲染、区域裁剪）
├── tests/test_helper.py    # helper 的回归测试
├── requirements.txt        # Python 依赖
├── .env.example            # 环境变量模板
├── LICENSE                 # CC BY-NC-SA 4.0（原因见文件内说明）
└── NOTICE                  # 第三方组件许可归属
```

> `L8/`、`L9/`、`L11/` 下的 `helper.py` 是**转发存根**（约 50 行），只把根目录实现重新导出，因此这些目录既能独立运行，实现又只存在一处。要修改工具函数，请编辑根目录的 `helper.py`。

---

## ❓ 常见问题

<details>
<summary><b>装 paddlepaddle 失败</b></summary>

大概率是 Python 版本过高。`paddlepaddle==3.0.0` 目前仅提供到 3.12 的 wheel，请用 3.10–3.12 重建虚拟环境。`requirements.txt` 已配置官方 CPU 源。

</details>

<details>
<summary><b>L2 报 TesseractNotFoundError</b></summary>

`pytesseract` 只是 Python 包装层，还需安装 Tesseract 本体，见 [系统依赖](#2-系统依赖仅-l2-需要)。安装后可用 `tesseract --version` 确认。

</details>

<details>
<summary><b>为什么 L2 单独用 LLM_* 变量，而不是 OPENAI_API_KEY？</b></summary>

L2 的 `ChatOpenAI` 显式通过 `os.getenv()` 传入 model / base_url / api_key，便于接入第三方兼容网关；L4、L6、L11 未显式传参，由 SDK 自动读取 `OPENAI_API_KEY`。两套变量的对应关系已在 `.env.example` 中逐项标注。

</details>

<details>
<summary><b>L11 的 chroma_db 目录不见了</b></summary>

向量库属运行时生成物，已从版本库移除并加入 `.gitignore`（原本占 6.8 MB）。首次运行 L11 会基于 `ade_outputs/` 自动重建，notebook 内已有"检查是否已存在"的幂等逻辑。

</details>

<details>
<summary><b>每次运行结果不完全一致？</b></summary>

正常现象。ADE 与 LLM 均为生成式模型，输出存在合理波动（课程原文亦有说明）。L2/L4 中部分实验刻意保留了 `temperature=1`。

</details>

<details>
<summary><b>为什么各 Lab 目录下还有一个 helper.py？</b></summary>

那是**转发存根**，不含实现，只把根目录 `helper.py` 的接口重新导出。这样设计的原因：notebook 里写的是 `from helper import ...`（L8/L9）和 `import helper`（L11），若从 Lab 目录启动 Jupyter，Python 只会在当前目录找 `helper` 模块。存根让两种启动方式都能工作，同时避免维护多份重复代码。

修改工具函数请只改根目录的 `helper.py`。改完可跑回归测试确认没破坏调用方：

```bash
python tests/test_helper.py          # 无需 pytest
python -m pytest tests/ -v           # 或用 pytest
```

</details>

<details>
<summary><b>能用于商业项目吗？</b></summary>

**不能直接使用。** 本仓库因内置 CC BY-NC-SA 4.0 的 layoutreader 而整体采用同一许可（非商业）。另需注意 PyMuPDF 为 AGPL-3.0。完整说明见 [LICENSE](./LICENSE) 与 [NOTICE](./NOTICE)。

</details>

---

## 🔗 延伸阅读

- [课程主页](https://www.deeplearning.ai/short-courses/document-ai-from-ocr-to-agentic-doc-extraction/) · [LandingAI ADE 文档](https://docs.landing.ai/ade/ade-overview)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) · [LayoutReader](https://github.com/ppaanngggg/layoutreader) · [LayoutLMv3 论文](https://arxiv.org/abs/2204.08387)

---

<div align="center">
<sub>本仓库为个人学习实践记录 · 示例文档版权归各自所有者 · 详见 <a href="./NOTICE">NOTICE</a></sub>
</div>
