# PolyGen 3D Mesh Generator - 使用指南

> 基于 DeepMind PolyGen 的本地推理工具，用于生成3D网格模型。

---

## ⚠️ 重要提示

- **TensorFlow 版本冲突**：原项目在 Google Colab 环境下存在依赖兼容性问题，请使用**本地环境**运行。
- **功能限制**：
  - 仅支持生成**固定类别**的3D模型（由预训练权重决定）
  - **不支持**图像输入条件生成（仅支持类别标签条件）

---

## 环境配置

```bash
# 1. 克隆仓库
git clone https://github.com/deepmind/deepmind-research.git
cd deepmind-research/polygen

# 2. 安装依赖
pip install -e .
```

## 📥 下载预训练模型
从 [Google Cloud Storage](https://console.cloud.google.com/storage/browser/deepmind-research-polygen) 下载预训练 checkpoints，将文件放入 `polygen/` 目录下。

## ▶️ 运行生成脚本

**生成单个网格模型**

```bash
python test_polygen.py
```

**生成同一类别的多个变体**

```bash
python test_multi_poly.py
```

## 📂 输出路径
生成的3D模型文件将自动保存在generated_models/ 文件夹中。

## 🔧 常见问题

| 问题 | 解决方案 |
| :--- | :--- |
| Colab 运行报错 | 切换至本地环境运行，检查 TensorFlow 版本 |
| 模型加载失败 | 确认 checkpoint 文件已正确下载并放置于 `polygen/` 目录 |
| 生成类别不符合预期 | 检查脚本中 `class_label` 参数配置 |

---

## 📄 引用

本工具基于以下论文实现：

```bibtex
@article{nash2020polygen,
    title={PolyGen: An Autoregressive Generative Model of 3D Meshes},
    author={Nash, Charlie and Ganin, Yaroslav and Eslami, S. M. Ali and Battaglia, Peter W.},
    journal={ICML},
    year={2020}
}
```
⚠️ Disclaimer: 本 README 仅用于说明本地工具的使用方式，非官方项目。原始代码版权归 DeepMind 所有，如有侵权请联系删除。