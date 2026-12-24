# Python Final Project — NumPy OpenCLIP 双向图文检索

本仓库为 Python 程序设计最终项目提交。实验在课程提供的 NumPy OpenCLIP Student Lab 框架上，补全 TODO-01 至 TODO-09，仅使用 NumPy、Pillow 和 Python 标准库实现微调后的 OpenCLIP ViT-B-32 的图像与文本 Transformer 前向推理，并支持“文本找图片”和“图片找 caption”的双向检索。

GitHub 仓库：<https://github.com/Augustine024/Python_FinalProject>

## 实现内容

- **图像塔**：将 $[B,3,224,224]$ 图像切成 49 个 32×32 patch，完成 patch 投影、CLS 与位置编码、12 层 Transformer、CLS 选择、post-LayerNorm、768→512 投影和 L2 归一化。
- **文本塔**：BPE token 与位置编码、12 层因果注意力 Transformer、post-LayerNorm、首个 EOT 池化、512→512 投影和 L2 归一化。
- **双语检索**：实现图–文余弦相似度矩阵、对称 CLIP loss 和排序函数，两塔输出均为 $[B,512]$ 单位向量。
- 课程提供的 `test.py`、`preprocess_image.py`、`preprocess_text.py` 和演示数据保持原样；实现只补全了课程框架中的 TODO 步骤。

## 目录结构

```text
Python_FinalProject/
├── image_encoder.py        # 图像塔实现（TODO-01 至 TODO-06）
├── text_encoder.py         # 文本塔实现（TODO-07）
├── clip.py                 # 相似度、对称 CLIP loss、排序（TODO-08 至 TODO-09）
├── preprocess_image.py     # 课程提供：图像预处理
├── preprocess_text.py      # 课程提供：BPE 分词与 padding
├── test.py                 # 课程提供：参考检查与检索入口
├── data.csv                # 20,000 条源记录（随仓库提供）
├── openclip.npz            # 课程提供的模型权重（Git LFS 管理）
├── README.md
├── .gitignore
├── .gitattributes        # Git LFS 规则：openclip.npz
├── evidence/
│   ├── evidence.py          # 重新计算报告指标的证据脚本
│   ├── evidence.json        # 证据脚本的结构化输出
│   ├── evidence_output.txt  # 证据脚本的可读输出
│   ├── make_retrieval_figure.py
│   ├── make_similarity_heatmap.py
│   ├── official-check.log   # 最终 test.py --check 输出
│   ├── report_numbers.txt   # 报告数字台账
│   ├── retrieval_examples.png
│   └── similarity_heatmap.png
└── demo_data/
    ├── README.md
    ├── cases.json          # 10 个 curated 检索案例
    ├── reference.npz       # 教师独立 FP32 参考
    ├── rebuild.py          # 课程提供：演示数据恢复工具
    └── images/             # 10 张演示图片
```

`.gitignore` 已排除 `__pycache__/`、`*.pyc` 和编辑器/虚拟环境文件；`openclip.npz` 由 Git LFS 管理。`data.csv`、`demo_data/` 和源码文件保留。

## 环境与安装

实测环境：Windows、Python 3.11.5、NumPy 1.26.4、Pillow 13.0.0，CPU 推理。

```powershell
python -m pip install numpy==1.26.4 pillow==13.0.0
```

## 模型权重（Git LFS）

`openclip.npz` 是课程提供的单个微调 OpenCLIP ViT-B-32 权重文件（151,277,313 个 FP32 参数，约 613 MB），通过 Git LFS 随仓库提供。首次克隆后请执行：

```powershell
git lfs install
git lfs pull
```

完成后权重位于项目根目录（与 `test.py` 同级）。如果本地已经从课程附件获得权重，也可以直接覆盖该文件。

## 运行方式

在仓库根目录（`Python_FinalProject`）运行：

```powershell
python test.py --check
python test.py --text "a person riding a bicycle"
python test.py --image "demo_data/images/n24_0001e992-dc11-5150-88f8-950f63d314c1.jpg"
python test.py --interactive
```

`python test.py --check` 的预期结果包含：

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
...
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

## 证据与复现

`evidence/` 保存实验报告用到的可复现证据：

- `evidence.py`：只读地导入本仓库的 `CLIP`，重新计算 token 一致性、图像和文本嵌入误差、对称 CLIP loss 以及 10 个案例的 top-1 余弦分数，不会修改源码。在仓库根目录运行：
  ```powershell
  python evidence/evidence.py
  ```
  输出写入 `evidence/evidence.json` 和 `evidence/evidence_output.txt`。运行前需要先完成 `git lfs pull` 并安装依赖。
- `report_numbers.txt`：报告引用的数值台账（包含修复前、修复后的数字）。
- `official-check.log`：最终 `python test.py --check` 的输出（10/10 curated cases）。
- `make_retrieval_figure.py`：根据 `evidence.json` 和 `demo_data/` 重新生成检索示例图 `retrieval_examples.png`；重新绘图需要 matplotlib，主程序 `test.py` 不需要。
- `make_similarity_heatmap.py`：用当前学生 NumPy 模型重新计算 10×10 demo 余弦相似度矩阵，并生成 `similarity_heatmap.png`（固定 0–1 色标、圈出对角线）。运行 `python evidence/make_similarity_heatmap.py`；重新绘图需要 matplotlib。

## 数据与验证范围

- `demo_data/` 包含 10 张本地图片、对应的 caption+headline、5 个文本到图像案例和 5 个图像到文本案例；`reference.npz` 是教师提供的独立 FP32 参考。
- 这 10 个案例是课程筛选的 fine-tuned 模型成功样例，用来验证实现，不代表全量数据集准确率；默认候选池只有 10 个对象。
- `data.csv` 保留 20,000 条源记录，便于核对数据来源。完整 20,000 条图库评估还需要课程提供的数据集文件，本仓库不包含该数据集。

## 代码来源

图像编码器框架、文本编码器框架、CLIP 目标函数、预处理、测试程序和演示数据均由课程提供；本仓库完成了课程指定的 TODO 实现，并保留了原始接口与调用方式。

## 本人贡献与 AI 使用说明

本人完成了课程框架中 TODO-01 至 TODO-09 的代码实现与整理，并在调试中修正了图像塔 CLS 输出中 pre-Norm 与 post-Norm 混用的问题；最终代码、运行结果和报告内容由本人复核确认。

本实验在问题定位、仓库提交和交互学习分析代码过程中使用了 DeepSeek Harness 的 AI 助手。
