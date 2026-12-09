# OpenLLM OCR Annotator

[English](README.md) | [简体中文](README.zh-CN.md)

**OpenLLM OCR Annotator** is a multimodal annotation tool designed to assist with OCR (Optical Character Recognition) labeling using multiple Large Language Model (LLM) APIs. It supports generating annotations in various formats, making it easier to build datasets for tasks involving text recognition and understanding in images.

## ✨ Features

- 🔌 **Supports Multiple LLM APIs**: Compatible with OpenAI, Claude, Gemini, Qwen, Mistral, Grok, etc.
- 🖼️ **Multimodal Input**: Process image + text pairs for richer context-aware annotation.
- 📤 **Flexible Output**: Export annotations in multiple formats (JSON, YAML, plain text, etc.).
- 🤗 **Create huggingface format dataset**: Hydra configuration groups make dataset generation easy to customize.
- 📊 **Evaluate**: Output field-level accuracy and document-level accuracy.
- ⚙️ **Lightweight**: Built in Python with minimal dependencies.
- 🌍 **Open Source**: Contributions welcome!


## 📦 Installation

### ✅ Python Environment

This project requires **Python 3.13.2**. We recommend using [uv](https://github.com/astral-sh/uv) for environment and dependency management.

### 1. Clone the repository

```bash
git clone https://github.com/diqiuzhuanzhuan/openllm-ocr-annotator.git
cd openllm-ocr-annotator
```
### 2. Create the environment and install dependencies

```bash
uv sync --group dev
```

For first-time setup, copy the environment template from the repository root and fill in the variables for your provider.

```bash
cp .env.example .env
```

`apps/app.py` loads the repository's `.env` automatically. Run the commands below from the repository root with the virtual environment active. You can also use `uv run python`.

## 🚀 Quick Start

Run `python apps/app.py` to load `configs/config.yaml`. To use your own configuration, save it under `configs/` and pass the filename without `.yaml` to `--config-name`.

### Create a task

Save this example as `configs/ocr_demo.yaml`. Put the images in `./data/images` and replace `<model-name>` with a vision model available at your endpoint.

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

`--cfg job` displays the composed configuration without sending requests. `base_schema` defines the supported fields and their types. `hydra.job.chdir: false` keeps relative paths based on the directory where you start the command.

You can also split settings into Hydra groups. For example, `annotators@task: my_models` loads `configs/annotators/my_models.yaml` and merges its `annotators` list into `task.annotators`.

### Connect a model

Set the appropriate variables in `.env`. The model prefix tells LiteLLM which protocol to use.

| Endpoint | `provider.model_name` | Environment variables |
| --- | --- | --- |
| OpenAI or a compatible gateway | `openai/<model-name>` | `OPENAI_API_KEY`, optionally `OPENAI_BASE_URL` |
| Gemini API | `gemini/<model-name>` | `GEMINI_API_KEY`, optionally `GEMINI_API_BASE` |
| OpenAI-compatible Gemini gateway | `openai/google/<model-name>` | `GEMINI_API_KEY`, `GEMINI_API_BASE` |
| Local Qwen on vLLM | `openai/Qwen/<model-name>` | `VLLM_API_KEY` if the server requires authentication |

To connect to local vLLM, set `provider.backend_params.base_url` to the local endpoint, such as `http://127.0.0.1:8000/v1`. Use the model name reported by the server. For compatible gateways, supply the base address up to any required version segment. The client appends `/chat/completions`.

With the LiteLLM backend, explicitly setting both `provider.backend_params.max_requests_per_minute` and `max_tokens_per_minute` lets Curator use those limits and skip its startup rate-limit request.

### Configure prompts

Set `task.prompt_path` for the whole task. An annotator can override it with its own `prompt_path`. If neither is set, the runner uses [examples/prompt_templates.yaml](examples/prompt_templates.yaml).

**YAML templates.** The runner selects a prompt by annotator type and task, such as `curator.ocr`, then falls back to the same task under `default`. The top-level `variables` map supplies values for `{{variable_name}}` placeholders. `&ocr` names a YAML block and `*ocr` reuses it.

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

**Text files.** Point `prompt_path` to a directory containing UTF-8 `system.txt` and `user.txt`. The runner sends a separate system message followed by a user message with the image and then the text from `user.txt`.

### Sampling and results

Set `task.num_samples` to the number of samples to generate per image. To run another configuration in the same command, add an entry under `task.profiles`. Each profile uses the input, prompt settings, and output root of the main task and defines its own `task_id`, `num_samples`, and `annotators`. Generation options such as `temperature` go under `provider.generation_params`.

Each annotator writes JSON to `{task.output_dir}/{task.task_id}/{annotator.name}/{annotator.model}/`. Slashes in model names create subdirectories. A run with more than one sample per image writes to `sampling/sample_0/`, `sampling/sample_1/`, and subsequent sample directories. Existing result files are reused. Use a new task ID to keep the previous outputs when changing a prompt or sampling setting.

Enable `task.ensemble.enabled` to vote over annotations. To export a Hugging Face dataset from those results, also enable `task.dataset.enabled`. The dataset is written under `{task.dataset.output_dir}/dataset/`.

To inspect annotations in the web viewer, run the following command.

```bash
streamlit run apps/streamlit_viewer.py
```

## Development

Install [just](https://github.com/casey/just) and use the project recipes:

```bash
just install       # Install project and development dependencies
just build         # Build source and wheel distributions
just docs          # Build the Zensical documentation site
just docs-serve    # Preview documentation with live reload
just test          # Run all tests
just test -k voter # Pass additional arguments to pytest
just lint          # Run Ruff lint checks
just fmt           # Format Python files
just fmt-check     # Check formatting without modifying files
just check         # Run lint, format checks, and tests
just pre-commit    # Run all pre-commit hooks
```

🔧 Coming soon: Web-based UI / Demo via GitHub Actions page.

🤖 Supported Model Providers
- [x] OpenAI (GPT-4 / GPT-3.5)
- [x] Claude (Anthropic)
- [x] Gemini (Google)
- [x] Qwen (Alibaba)
- [x] Mistral
- [x] Grok (xAI / Elon Musk)
- [x] Litellm

📂 Output Formats
- [x] JSON
- [ ] YAML
- [ ] TSV (Comming soon)
- [ ] Plain text
- [ ] XML (Coming soon)
- [ ] CSV (Coming soon)


## 📄 License

This project is licensed under the MIT License. See LICENSE for details.


## 🧑‍💻 Author

- Loong Ma
  * 📫 diqiuzhuanzhuan@gmail.com
  * 🌐 GitHub: @diqiuzhuanzhuan


## 🙌 Contributions

Feel free to submit issues, feature requests, or pull requests. All contributions are welcome!

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=diqiuzhuanzhuan/openllm-ocr-annotator&type=Date)](https://www.star-history.com/#diqiuzhuanzhuan/openllm-ocr-annotator&Date)
