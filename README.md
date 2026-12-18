# PDF-TOC-Ultra：双线流水线 + 长图 32 并发切分的 PDF 智能目录旗舰版

面向**无目录 / 目录混乱 / 全彩扫描版教材与学术专著**的批量 PDF 书签（Outline）极速生成工具。

**PDF-TOC-Ultra** 是本系列的**旗舰性能版**：由本地 NVIDIA GPU（PaddleOCR）负责毫秒级页码偏移锚定与目录候选初筛，由云端视觉大模型（VLM）配合**长图纵向拼接 + 空白带安全 32 并发切分**完成高精度目录提取，再经轻量文本模型以非思考模式 `PATCH` 增量审查落盘，兼顾**最快速度（热态 ~15s–24s/本）与最高准确率**。

---

## 系列三版本导航

| 版本 | 适用设备 | 适用书籍范围 | 核心技术路线 | 特点 |
| :--- | :--- | :--- | :--- | :--- |
| **[pdf-toc-ultra](https://github.com/yuanmyuanmyuan/pdf-toc-ultra)**（本仓库） | 有 NVIDIA 显卡（推荐 ≥ 6GB 显存） | **标准单页横排书（单册 + 多册合订本）** | 本地 GPU OCR（版心去白边+槽位学习）+ 云端 32 切片 VLM + DeepSeek S2 | **速度最快、精度最高**，支持多册自动分册与章节抽检 |
| **[pdf-toc-cloud](https://github.com/yuanmyuanmyuan/pdf-toc-cloud)** | 轻薄本 / Mac / 无独显 | **标准单页横排单册书** | **纯云端**（零 Paddle / 零 CUDA），仅 3 个轻量依赖 | 装包几十 MB，开箱即用，多册自动拦截引导用 `ultra` |
| **[pdf-toc-local](https://github.com/yuanmyuanmyuan/pdf-toc-local)** | 有 NVIDIA 显卡、追求极低 API 费 | **标准单页横排书（单册 + 多册合订本）** | 本地 GPU OCR + 本地 **PaddleOCR-VL-1.8** S1 + 异步 S2 | **省去云端视觉 Token 费**，支持多册与先缩窄目录范围 |

---

## 适用范围与入口安全门禁

- **适用书籍**：标准单页**从左到右横排** PDF（扫描版或文字版教材、专著），原生兼容**单册**与**多册合订本**（版心去白边 + 3 页连续共振锁页码槽位，自动识别各册断层与 `offset`）；`--toc-range-mode` 支持 `auto`（≤24 页直通，默认）、`direct`（整段直通 S1）与 `narrow`（`toc_range.py` 先缩窄）。
- **入口自动拦截（不硬扛、不浪费 Token）**：
  - 超限页数（`> 3500` 页）或异常超大内嵌位图；
  - **竖排排版书籍**（`detect_vertical_text_pdf`）；
  - **双排宽页扫描件**（`detect_2up_spread_pdf`）；
  - **右开或物理倒序书籍**（`detect_reading_order`）；
  - **S1 目录页数 `> 32` 页**自动熔断中止。
- **输出目录结构**：成品 PDF 与失败时兜底复制的原版 PDF 均放在`<输出根目录>/<书名>.pdf`；所有过程件、报告、`toc_summary.md` 及失败原因 `error.txt` 统一放入`<输出根目录>/附件/<书名>/`。

---

## 核心特性

* **GPU / 云端双线流水线（CLI & GUI 统一）**：
  * **线 A（本地 GPU 预跑线）**：单线程独占显卡，连续完成每本书的「中间页窄带 OCR 锚定 → 正文前目录候选初筛 → 二分分段 `page_map` 构建」，零多书抢锁冲突。
  * **线 B（云端 32 并发线）**：逐本独占全局 `32` 并发信号量与 `36` 连接池，跑完长图切片 S1 + S2 审查 + 书签写入与章节抽检；批处理时从第 2 本书起，**本地 GPU 耗时被 100% 隐藏在云端 S1 等待中**。
* **双栏自动拆栏 + 长图空白带安全切分（`toc_recognition.py`）**：
  * 纯 Pillow 毫秒级检测双栏目录中缝并拆为左/右条带，再将全部目录页纵向拼接为一张长图，按目标并发上限（默认 `32`）在纯白行间距处无损切分（不腰斩任何文字），将单本 S1 耗时从 `30s+` 压至 **`8s–17s`**。
* **非思考模式 JSON `PATCH` 增量审查 + 双重安全保护**：
  * 二阶段调用轻量文本模型（如 `deepseek-flash` / `qwen3.7-flash`，强制关闭思考模式）仅输出增量 JSON 补丁，耗时仅 **`1s–3s`**；内置破坏性删减自动回滚（`>25%`）及 JSON 解析异常自动降级保留一阶段结果（`PATCH_IGNORED_KEEP_JOINED`）。
* **全自动并行兜底与多语种支持**：
  * 支持中/英/日/法/德等多语种原样保留不翻译；若目录初筛未命中，直接对正文前页面启用长图并发 S1 兜底，彻底告别串行长尾超时；写入后自动执行章节物理页 OCR 抽检。

---

## 系统架构与双线流水线

```mermaid
flowchart TB
    IN["输入：单本 PDF / 文件夹"] --> CHK["0. 清单预判 (attachments.py)<br/>无书签 / 纯数字乱码书签 ≥ 20 且占比 ≥ 80%"]
    CHK -->|"已有正常书签"| SKIP["跳过：不创建输出目录"]
    CHK -->|"需处理 / --force"| SPLIT{"双线流水线调度 (main.py)"}

    subgraph LINEA["线 A：本地 GPU 连续预跑线 (单线程独占显卡)"]
        direction TB
        A1["窄带 OCR 中间页锚点<br/>(M-6..M+6，失败回退 VLM)"]
        A2["1..body_start-1 全页 OCR 初筛<br/>+ 红底 PHYSICAL_PAGE 水印图"]
        A3["6 区域窄带二分 OCR<br/>构建分段 page_map.json"]
        A1 --> A2 --> A3
    end

    subgraph LINEB["线 B：云端 32 并发主干线 (单本独占满血并发池)"]
        direction TB
        B1["VLM 选定详细目录首页<br/>(跳过简目，未命中则并发行兜底)"]
        B2["双栏自动拆栏 + 长图纵向拼接<br/>空白带安全切分 ≤ 32 片"]
        B3["S1：32 并发 VLM 提取 (标题 | 页码)<br/>全局 Semaphore(32) + HTTP 池(36)"]
        B4["Python 确定性预对齐<br/>+ S2 非思考模式 JSON PATCH 审查"]
        B1 --> B2 --> B3 --> B4
    end

    SPLIT --> LINEA
    LINEA -->|"书 i 预跑就绪 (书 i+1 继续预跑)"| LINEB
    LINEB --> MERGE["汇合落盘 (toc_apply.py)<br/>写入 PDF 书签 + 章标题物理页 OCR 抽检"]
    MERGE --> OUT["输出成品 PDF + .toc_summary.md<br/>+ process_manifest.json"]
```

---

## 实测性能（全彩扫描厚教材）

测试模型配置：前端 `PP-OCRv4 (gpu:0)` + 一阶段 `qwen3-vl-plus`（32 切片长图并发）+ 二阶段 `deepseek-flash`（非思考模式）。

### 1. 台式机 8 本批处理实测（总墙钟 `159.49s`，均摊 `19.9s / 本`）

| 书名 | 目录页段 | 切片数 | 条目数 | S1 耗时 | S2 耗时 | 单本端到端 | 章抽检 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 《大学物理学·力学、电磁学（第3版）》*(含冷加载)* | `9-16` | `16` | `238` | `8.9s` | `1.0s` | `22.6s` | — |
| 《大学物理学·光学、量子物理（第3版）》 | `7-11` | `11` | `139` | `8.7s` | `1.0s` | `16.6s` | — |
| 《大学物理学·力学、热学（第3版）》 | `7-13` | `16` | `201` | `7.7s` | `1.6s` | **`12.6s`** | — |
| 《大学物理学学习辅导与习题解答》 | `9-10` | `4` | `31` | `7.5s` | `0.7s` | `18.1s` | `1/1` |
| 《气象学与生活》 | `7-12` | `29` | `415` | `11.3s` | `1.7s` | **`15.6s`** | `3/3` |
| 《物理学与生活》 | `7-14` | `32` | `506` | `30.1s` | `1.8s` | `34.5s` | `1/1` |
| 《生物学与生活（原书第10版）》*(超密目录)* | `6-19` | `32` | **`592`** | `17.6s` | `1.1s` | **`21.6s`** | `2/3` |

### 2. 笔记本（RTX 3060 Laptop）5 本全彩厚教材批处理实测（`5/5` 成功，总墙钟 `147.81s`）

| 书名 | 目录页段 | 切片数 | 条目数 | 长图切分 | S1 耗时 | S2 耗时 | 单本端到端 | 章抽检 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 《地理学与生活（第11版）》*(首本含冷加载)* | `13-23` | `32` | `456` | `1.7s` | `11.8s` | `2.1s` | `47.3s` | `2/2` |
| 《心理学与生活（第19版）》 | `26-34` | `21` | `405` | `0.7s` | `10.4s` | `2.9s` | **`21.7s`** | — |
| 《气象学与生活》 | `7-12` | `29` | `414` | `0.8s` | `10.2s` | `3.5s` | **`19.7s`** | `3/3` |
| 《物理学与生活》 | `7-14` | `32` | `511` | `1.3s` | `29.6s` | `2.0s` | `35.4s` | `1/1` |
| 《生物学与生活（原书第10版）》 | `6-19` | `32` | **`592`** | `0.5s` | `16.0s` | `1.7s` | **`20.6s`** | `2/3` |
| **合计（第 2～5 本热态均摊 `24.4s / 本`）** | — | — | **`2378`** | — | — | — | **总墙钟 `147.81s`** | — |

---

## 环境要求与安装

> [!IMPORTANT]
> 本版本**必须使用 NVIDIA GPU + `paddlepaddle-gpu`** 运行前端 OCR，请勿在无独显环境下使用（无独显设备请直接使用轻量纯云端版 [pdf-toc-cloud](https://github.com/yuanmyuanmyuan/pdf-toc-cloud)）。

```bash
git clone https://github.com/yuanmyuanmyuan/pdf-toc-ultra.git
cd pdf-toc-ultra
python -m venv .venv
# Windows 激活
.\.venv\Scripts\activate

# 1. 根据本机 CUDA 版本安装 paddlepaddle-gpu（以 CUDA 12.6 为例）
pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu126/

# 2. 安装其余依赖
pip install -r requirements.txt
```

---

## 配置与使用

### 1. API 配置（`llm.json`）

复制 `llm.example.json` 为 `llm.json` 并填入你的 API 密钥（支持一阶段视觉模型与二阶段文本模型分别配置不同服务商，例如百炼 + DeepSeek）：

```json
{
  "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
  "api_key": "sk-your-vlm-key",
  "model": "qwen3-vl-plus",
  "content_api_base": "https://api.deepseek.com/v1",
  "content_api_key": "sk-your-deepseek-key",
  "content_model": "deepseek-flash",
  "global_concurrency": 32,
  "llm_timeout_sec": 900
}
```

### 2. 启动图形界面（GUI）

```bash
python -m pdf_toc_ultra
```

### 3. 命令行批处理（CLI）

```bash
# 处理单本 PDF
python -m pdf_toc_ultra --input "E:\books\demo.pdf" --output "E:\out" --config llm.json

# 批量处理整个文件夹（自动启用 GPU/云端双线流水线）
python -m pdf_toc_ultra --input "E:\books" --output "E:\out" --config llm.json

# 强制重做已有目录的 PDF，并切换前端 OCR 版本
python -m pdf_toc_ultra --input "E:\books" --output "E:\out" --config llm.json --force --ocr-version PP-OCRv4
```

常用参数：
* `--input / -i`：单本 PDF 或根目录路径
* `--output / -o`：输出根目录（每本书输出至独立子目录，绝不直接改写源 PDF）
* `--config / -c`：配置文件路径（默认读取当前目录或包目录下的 `llm.json`）
* `--force`：强制忽略已有目录重新生成
* `--ocr-version`：`PP-OCRv4`（默认最快）、`PP-OCRv5_mobile`、`PP-OCRv5_server`
* `--no-keep-intermediates`：完成后自动清理 `.work_*` 调试中间件目录

---

## 目录结构

```text
pdf-toc-ultra/
├── pdf_toc_ultra/
│   ├── __main__.py           # python -m pdf_toc_ultra 入口
│   ├── main.py               # GUI + CLI 双线流水线调度主程序
│   ├── ocr_runtime.py        # PaddleOCR GPU 运行时缓存与版本管理
│   ├── page_map.py           # 印刷页码 ↔ 物理页码二分偏移锚定
│   ├── toc_scan.py           # 单次全页 OCR 目录初筛与物理页水印
│   ├── toc_recognition.py    # 双栏拆栏、长图 32 切片 S1 与 JSON PATCH S2
│   ├── toc_apply.py          # Markdown 书签解析、PyMuPDF 写入与章节抽检
│   ├── llm_client.py         # 全局 Semaphore(32)、HTTP 连接池(36) 与 JPEG 编码
│   └── attachments.py        # 书签统计预判与附件清理
├── tests/                    # 离线单元测试
├── llm.example.json          # 配置模板
└── requirements.txt
```

## License

MIT License
