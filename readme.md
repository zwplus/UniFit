# UniFit: Towards Universal Virtual Try-on with MLLM-Guided Semantic Alignment

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2511.15831-b31b1b.svg)](https://arxiv.org/abs/2511.15831)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/zwplus/UniFit)
[![License](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](./LICENSE)

</div>


## 📢 News
*   **[2025-11-20]** 🎉 **UniFit** has been accepted to **AAAI 2026**!
*   **[2025-11-20]** 🚀 The official repository is created. We will release the code and checkpoints soon.

## 📝 To-Do List
We are actively preparing the code for release. Please stay tuned!

- [x] Release Paper (arXiv)
- [ ] **Release Inference Code**
    - [x] Flux.1 Fill Backbone
    - [ ] SD 3.5 Medium Backbone
- [ ] **Release Pretrained Models (Checkpoints)**
    - [ ] UniFit (SD 3.5 Medium Backbone)
    - [ ] UniFit (Flux.1 Fill Backbone)
- [ ] **Release Training Codes**
    - [ ] Data processing scripts
    - [ ] Training scripts for Stage I & II


## 💡 Abstract
Image-based virtual try-on (VTON) aims to synthesize photorealistic images of a person wearing specified garments. Despite significant progress, building a universal VTON framework that can flexibly handle diverse and complex tasks remains a major challenge. Recent methods explore multi-task VTON frameworks guided by textual instructions, yet they still face two key limitations: (1) semantic gap between text instructions and reference images, and (2) data scarcity in complex scenarios. To address these challenges, we propose UniFit, a universal VTON framework driven by a Multimodal Large Language Model (MLLM). Specifically, we introduce an MLLM-Guided Semantic Alignment Module (MGSA), which integrates multimodal inputs using an MLLM and a set of learnable queries. By imposing a semantic alignment loss, MGSA captures cross-modal semantic relationships and provides coherent and explicit semantic guidance for the generative process, thereby reducing the semantic gap. Moreover, by devising a two-stage progressive training strategy with a self-synthesis pipeline, UniFit is able to learn complex tasks from limited data. Extensive experiments show that UniFit not only supports a wide range of VTON tasks, including multi-garment and model-to-model try-on, but also achieves state-of-the-art performance.

<div align="center">
  <!-- 请将你的展示图命名为 teaser.png 并放在 assets 文件夹下 -->
  <img src="assets/network.png" width="100%" alt="NetWork"/>
</div>

## 🔧 Installation
Coming soon. ...
<!-- 1.  **Clone the repository**
    ```bash
    git clone https://github.com/zwplus/UniFit.git
    cd UniFit
    ``` -->

<!-- 2.  **Create a virtual environment**
    ```bash
    conda create -n unifit python=3.10
    conda activate unifit
    ```

3.  **Install dependencies**
    ```bash
    pip install -r requirements.txt
    ``` -->

## ⬇️ Model Zoo

Coming soon. We will provide weights for both SD3.5 and Flux.1 based models.

| Model | Backbone | Description | Download |
| :--- | :--- | :--- | :--- |
| **UniFit-SD3.5** | SD 3.5 Medium | Balanced speed and quality (Recommended) | [Link]() |
| **UniFit-Flux** | Flux.1 Fill | Higher fidelity and prompt adherence | [Link]() |


## 🚀 Inference

*(Example commands - to be updated upon code release)*



## 🙏 Acknowledgement
Our code is modified based on [Diffusers](https://github.com/huggingface/diffusers). We use [Stable Diffusion 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) and [
FLUX.1-Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) as the base model. We adopt [
Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) as the MGSA Module. Thanks to all the contributors!


## 📝 Citation

If you find UniFit useful for your research, please cite our paper:

```bibtex
@article{zhang2025unifit,
  title={UniFit: Towards Universal Virtual Try-on with MLLM-Guided Semantic Alignment},
  author={Zhang, Wei and Jin, Yeying and Li, Xin and Zhang, Yan and Cong, Xiaofeng and Wang, Cong and Qiao, Fengcai and others},
  journal={arXiv preprint arXiv:2511.15831},
  year={2025}
}
```
