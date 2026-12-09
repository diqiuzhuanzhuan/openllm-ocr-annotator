# OpenLLM OCR Annotator

[English](README.md) | [简体中文](README.zh-CN.md)

**OpenLLM OCR Annotator** 是一款多模态标注工具，旨在通过多种大语言模型（LLM）API 辅助完成 OCR（光学字符识别）标注。它支持生成多种格式的标注结果，帮助用户更便捷地构建图像文本识别与理解任务所需的数据集。

## ✨ 功能特性

- 🔌 **支持多种 LLM API**：兼容 OpenAI、Claude、Gemini、Qwen、Mistral、Grok 等。
- 🖼️ **多模态输入**：处理图像与文本组合输入，实现上下文感知标注。
- 📤 **灵活输出**：支持导出 JSON、YAML、纯文本等多种格式的标注结果。
- 🤗 **创建 Hugging Face 格式的数据集**：通过 Hydra 配置组灵活定制数据集生成。
- 📊 **评估**：输出字段级准确率和文档级准确率。
- ⚙️ **轻量化**：基于 Python 构建，依赖精简。
- 🌍 **开源**：欢迎参与贡献！

## 📦 安装

### ✅ Python 环境

本项目需要 **Python 3.13.2**。推荐使用 [uv](https://github.com/astral-sh/uv) 管理环境和依赖。

### 1. 克隆仓库

```bash
git clone https://github.com/diqiuzhuanzhuan/openllm-ocr-annotator.git
cd openllm-ocr-annotator
```

### 2. 创建环境并安装依赖

```bash
uv sync --group dev
```

首次配置时，从项目根目录复制环境变量模板，再填写所用服务商的变量。

```bash
cp .env.example .env
```

`apps/app.py` 会自动加载项目根目录的 `.env`。以下命令请在项目根目录的虚拟环境中运行，也可以使用 `uv run python`。

## 🚀 快速开始

运行 `python apps/app.py` 会加载 `configs/config.yaml`。自定义配置放在 `configs/` 下，运行时通过 `--config-name` 指定文件名，省略 `.yaml` 后缀。

### 创建标注任务

将下面的示例保存为 `configs/ocr_demo.yaml`。把图片放到 `./data/images`，并将 `<model-name>` 换成接口支持的视觉模型名。

```yaml
defaults:
  - base_schema
  - _self_

task:
  task_id: ocr_demo
  input_dir: ./data/images
  output_dir: ./data/outputs
  prompt_path: ./examples/prompt_templates.yaml
  annotators:
    - name: ocr
      type: curator
      task: ocr
      provider:
        model_name: "openai/<model-name>"
        backend: litellm
  ensemble:
    enabled: false
  dataset:
    enabled: false

hydra:
  job:
    chdir: false
```

```bash
python apps/app.py --config-name ocr_demo --cfg job
python apps/app.py --config-name ocr_demo task.max_files=10
```

`--cfg job` 只显示 Hydra 合并后的配置。`base_schema` 定义可用字段和类型。`hydra.job.chdir: false` 让相对路径继续以启动命令时所在的目录为基准。

也可以用 Hydra 配置组拆分参数。例如 `annotators@task: my_models` 会加载 `configs/annotators/my_models.yaml`，将其中的 `annotators` 列表合并到 `task.annotators`。

### 连接模型

在 `.env` 中填写接口需要的环境变量。模型名前缀告诉 LiteLLM 使用哪种协议。

| 接口 | `provider.model_name` | 环境变量 |
| --- | --- | --- |
| OpenAI 或 OpenAI 兼容网关 | `openai/<model-name>` | `OPENAI_API_KEY`，自定义地址时设置 `OPENAI_BASE_URL` |
| Gemini 官方 API | `gemini/<model-name>` | `GEMINI_API_KEY`，自定义地址时设置 `GEMINI_API_BASE` |
| Gemini 的 OpenAI 兼容网关 | `openai/google/<model-name>` | `GEMINI_API_KEY`、`GEMINI_API_BASE` |
| 本机 vLLM 上的 Qwen | `openai/Qwen/<model-name>` | 服务开启认证时设置 `VLLM_API_KEY` |

连接本机 vLLM 时，将 `provider.backend_params.base_url` 设为本机服务地址，例如 `http://127.0.0.1:8000/v1`，并使用服务实际提供的模型名。使用兼容网关时填写包含所需版本路径的 Base URL，客户端会追加 `/chat/completions`。

使用 LiteLLM 后端时，同时设置 `provider.backend_params.max_requests_per_minute` 和 `max_tokens_per_minute` 可让 Curator 直接使用配置的限流值，并跳过启动探测。

### 配置提示词

`task.prompt_path` 指定任务共用的提示词。单个标注器可以用自己的 `prompt_path` 覆盖它。两处都省略时，程序会加载 [examples/prompt_templates.yaml](examples/prompt_templates.yaml)。

**YAML 模板。** 程序按标注器的类型和任务查找模板，例如 `curator.ocr`，找不到时使用 `default` 下的同名任务。`variables` 提供 `{{变量名}}` 的替换值。`&ocr` 为 YAML 配置块命名，`*ocr` 复用该配置块。

```yaml
variables:
  output_format: JSON

default:
  ocr: &ocr
    system: "Transcribe visible text and return {{output_format}}."
    user: "Extract the text from this image."

curator:
  ocr: *ocr
```

**文本文件。** 将 `prompt_path` 指向包含 `system.txt` 和 `user.txt` 的目录，两个文件均使用 UTF-8 编码。程序先发送独立的 system 消息，再在 user 消息里依次放入图片和 `user.txt` 的内容。

### 采样与输出

`task.num_samples` 指定每张图片的采样次数。如果要在同一条命令里追加另一组标注，可在 `task.profiles` 下添加一项。每项复用主任务的输入、提示词和输出根目录，并定义自己的 `task_id`、`num_samples` 和 `annotators`。`temperature` 等生成参数写在 `provider.generation_params` 下。

标注结果以 JSON 写入 `{task.output_dir}/{task.task_id}/{annotator.name}/{annotator.model}/`。模型名里的 `/` 会形成子目录。多次采样的结果分别在 `sampling/sample_0/`、`sampling/sample_1/` 等目录下。程序会复用已有结果。修改提示词或采样参数后，可以换一个任务 ID 来保留旧结果并重新运行。

设置 `task.ensemble.enabled` 可以对标注结果投票。若还要导出 Hugging Face 数据集，同时启用 `task.dataset.enabled`。导出的数据集位于 `{task.dataset.output_dir}/dataset/`。

可通过以下命令在网页上查看标注结果。

```bash
streamlit run apps/streamlit_viewer.py
```

## 开发

安装 [just](https://github.com/casey/just)，然后使用项目提供的命令：

```bash
just install       # 安装项目及开发依赖
just build         # 构建源码包和 wheel 包
just docs          # 构建 Zensical 文档站点
just docs-serve    # 启动支持实时刷新的文档预览
just test          # 运行全部测试
just test -k voter # 向 pytest 传递额外参数
just lint          # 运行 Ruff 代码检查
just fmt           # 格式化 Python 文件
just fmt-check     # 检查格式但不修改文件
just check         # 运行代码检查、格式检查和测试
just pre-commit    # 运行全部 pre-commit hooks
```

🔧 即将推出：Web 界面 / 通过 GitHub Actions Pages 发布的演示。

🤖 支持的模型服务商

- [x] OpenAI（GPT-4 / GPT-3.5）
- [x] Claude（Anthropic）
- [x] Gemini（Google）
- [x] Qwen（Alibaba）
- [x] Mistral
- [x] Grok（xAI / Elon Musk）
- [x] Litellm

📂 输出格式

- [x] JSON
- [ ] YAML
- [ ] TSV（即将支持）
- [ ] 纯文本
- [ ] XML（即将支持）
- [ ] CSV（即将支持）

## 📄 许可证

本项目采用 MIT 许可证，详情请参阅 LICENSE。

## 🧑‍💻 作者

- Loong Ma
  * 📫 diqiuzhuanzhuan@gmail.com
  * 🌐 GitHub：@diqiuzhuanzhuan

## 🙌 参与贡献

欢迎提交 Issue、功能建议或 Pull Request！

## ⭐ Star 历史

[![Star History Chart](https://api.star-history.com/svg?repos=diqiuzhuanzhuan/openllm-ocr-annotator&type=Date)](https://www.star-history.com/#diqiuzhuanzhuan/openllm-ocr-annotator&Date)
