# LG-TPR: Label-Guided Transductive Prototype Refinement

[English](README_EN.md) | **简体中文**

本仓库实现论文 **Label-Guided Transductive Prototype Refinement for Few-Shot Text Classification**。代码已由原始 LAQDA 实现升级为论文中的完整 LG-TPR 流程，适用于小样本文本分类的 episodic meta-training 与 transductive meta-testing。

LG-TPR 在每个 episode 中同时使用三类任务内信息：带标签的 support set、候选类别的文本名称，以及不带标签的完整 query batch。测试时不会读取 query 的真实标签；query 只作为传导式分布信息参与原型细化。

## 方法概览

一次 `N-way K-shot` episode 依次经过三个阶段：

1. **LCRA - Label-Conditioned Representation Adaptation**
   - 将每条文本与当前 episode 的全部候选标签拼接后编码。
   - 独立编码每个标签，并通过多头自注意力显式建模文本-标签及标签-标签交互。
2. **TGPR - Transport-Guided Prototype Refinement**
   - 由 support 表示的类均值初始化原型。
   - 共享 MLP 关系预测器产生 query-类别语义分布。
   - 结合平方欧氏距离与负对数关系概率构造代价矩阵，通过 Sinkhorn 求解平衡最优传输。
   - 每类选取传输质量最大的 Top-R query 作为加权伪锚点，并更新该类原型。
3. **UADP - Uncertainty-Aware Dual-View Prediction**
   - 分别计算细化原型的几何预测与共享关系预测。
   - 使用两种预测的熵比为每条 query 自适应分配融合权重。

训练目标为最终双视图预测的交叉熵与关系预测辅助交叉熵之和。核心实现与论文公式的对应关系如下：

| 论文模块 | 实现位置 |
|---|---|
| LCRA，公式 (1)-(3) | `src_org/encoder.py::LabelConditionedEncoder` |
| 初始原型，公式 (4) | `src_org/lgtpr.py::initial_prototypes` |
| 关系预测，公式 (5) | `src_org/encoder.py::MyModel` |
| 关系感知代价与 Sinkhorn，公式 (6)-(7) | `src_org/lgtpr.py::sinkhorn_transport` |
| 伪锚点与原型更新，公式 (8) | `src_org/lgtpr.py::transport_guided_refinement` |
| 原型预测与熵引导融合，公式 (9)-(10) | `src_org/lgtpr.py::uncertainty_aware_fusion` |
| 联合训练目标，公式 (11) | `src_org/losses.py::LGTPRLoss` |

## 环境安装

建议使用 Python 3.9 或更高版本。PyTorch 的 CUDA 构建与本机驱动有关；如果 `pip install -r requirements.txt` 未安装到需要的 CUDA 版本，请先按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 安装 PyTorch，再安装其余依赖。

```bash
python -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

主题与评论分类实验使用 `bert-base-uncased`。意图分类实验应使用论文第 5.4 节所述的 PROTAUG domain-adapted BERT checkpoint。模型参数可以是 Hugging Face 模型 ID，也可以是本地目录。

## 数据

仓库已包含八个数据集的预处理 few-shot 划分：

- Topic/review：HuffPost、Amazon、Reuters、20News
- Intent：Banking77、HWU64、Liu57、Clinc150（目录名为 `OOS`，不使用 out-of-scope 样本）

每个划分目录包含：

```text
data/<dataset>/few_shot/<split>/
├── train.json
├── valid.json
└── test.json
```

每行是一个 JSON 对象，至少包含 `sentence` 和 `label`。采样器在每个 episode 中按类别分组 support 与 query，并确保两者不重叠。

## 单次运行

下面的命令执行 5-way 1-shot HuffPost 实验：

```bash
python src_org/main.py \
  --dataset HuffPost \
  --data-file data/HuffPost/few_shot/01 \
  --model-name-or-path google-bert/bert-base-uncased \
  --output-dir results/HuffPost/1-shot/seed-42 \
  --num-shot 1 \
  --num-query 25 \
  --num-anchors 10 \
  --seed 42
```

没有可用 GPU 时程序会自动使用 CPU；也可通过 `--device cpu`、`--device cuda:1` 或 `--cuda-device 1` 显式选择设备。

## 复现实验

论文协议使用 5-way 1-shot / 5-shot，训练、验证和测试分别采样 100、100 和 1,000 个 episode，并对五个随机种子取平均。脚本默认使用固定数据划分 `01` 和五个种子 `13 21 42 87 100`；均可通过环境变量覆盖。

主题与评论分类：

```bash
MODEL_PATH=/path/to/bert-base-uncased SPLIT=01 CUDA_DEVICE=0 bash run.sh
```

意图分类：

```bash
INTENT_MODEL_PATH=/path/to/domain-adapted-bert SPLIT=01 CUDA_DEVICE=0 bash run_intent.sh
```

如四个意图数据集使用不同 checkpoint，可分别设置 `BANKING77_MODEL_PATH`、`CLINC150_MODEL_PATH`、`HWU64_MODEL_PATH` 和 `LIU57_MODEL_PATH`。

注意：论文正文将 topic/review 数据的 query 数统一描述为每类 25 条，但仓库提供的 Reuters 划分每类只有 20 条。为了同时满足 5-shot 且保证 support/query 不重叠，`run.sh` 对 Reuters 使用每类 15 条 query。

## 主要参数

论文明确给出的配置已经作为默认值或复现脚本参数：

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `--num-way` | 5 | 每个 episode 的类别数 |
| `--num-shot` | 1 | 每类 support 数 |
| `--num-query` | topic/review 25；intent 5 | 每类 query 数 |
| `--train-episodes` | 100 | 每个训练 epoch 的 episode 数 |
| `--valid-episodes` | 100 | 每个验证 epoch 的 episode 数 |
| `--test-episodes` | 1000 | 测试 episode 数 |
| `--learning-rate` | `1e-6` | AdamW 学习率 |
| `--patience` | 20 | 验证准确率早停耐心值 |
| `--num-anchors` | topic/review 10；intent 5 | 每类伪锚点数量 R |

论文说明 `eta`、最优传输熵正则、`rho`、`tau` 与关系损失权重由验证集选择，但未在正文给出具体数值。代码将它们显式暴露为：

- `--relation-cost-weight`：公式 (6) 的 `eta`
- `--sinkhorn-epsilon` 与 `--sinkhorn-iterations`：公式 (7) 的 Sinkhorn 配置
- `--anchor-weight`：公式 (8) 的 `rho`
- `--prototype-temperature`：公式 (9) 的 `tau`
- `--relation-loss-weight`：公式 (11) 的 `lambda_rel`

当前默认值是可运行的起点；正式复现时应只在 validation episodes 上调参，并在 test 阶段固定。

组件消融可使用 `--disable-lcra`、`--disable-tgpr` 和 `--disable-uadp`。LCRA 的两个内部操作还可分别通过 `--disable-input-label-context` 和 `--disable-label-interaction` 关闭，对应论文中的细粒度分析。

## 输出文件

每个输出目录包含：

- `config.json`：完整命令行配置
- `best_model.pt`：验证准确率最佳的模型、epoch 与验证分数
- `history.jsonl`：逐 epoch 的训练和验证指标
- `test_metrics.json`：最终测试指标
- `results.csv`：单次实验的表格化结果

主评估指标为 episode query classification accuracy。最优模型只依据验证准确率选择。

## 快速检查

无需下载预训练模型即可执行语法检查：

```bash
python -m compileall src_org tests
```

安装依赖后可运行核心数学模块测试：

```bash
python -m unittest discover -s tests -v
```

## Citation

论文正式发表信息尚未在所附稿件中给出，可暂按 manuscript 引用：

```bibtex
@article{gao2026lgtpr,
  title   = {Label-Guided Transductive Prototype Refinement for Few-Shot Text Classification},
  author  = {Gao, Yunlong and Liu, Xinyue and Pang, Guangyang and Liang, Wenxin and Zong, Linlin and Zhang, Xianchao},
  year    = {2026},
  note    = {Manuscript}
}
```

数据划分来源于 ContrastNet；本仓库由 LAQDA 的公开代码结构演进而来。
