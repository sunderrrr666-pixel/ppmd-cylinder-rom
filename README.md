# 圆柱绕流的参数化模型降阶与插值门控

本仓库收录硕士论文《基于插值神经网络的参数化概率流形分解模型降阶方法研究》的核心实验代码。给定黏度，网络输出一个标量权重，混合分段线性插值和三次样条插值。研究比较原核解码、结点补偿和直接全场插值，并考察训练样本布局对方法排序的影响。

仓库提供可直接运行的合成示例。复算论文数值需要另行取得获授权的快照数组。仓库未包含真实快照、流体求解器、论文全文或全部辅助实验。

## 快速开始

在项目根目录打开终端。以下命令使用 Python 3.12，适用于 macOS 或 Linux。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --demo
```

出现 `DEMO OK | 98 synthetic test points` 即表示合成示例通过。示例在临时目录生成合成数组，并对 98 个内部参数点计算误差界。示例数字没有物理含义，不能用作论文结果。

## 论文与代码对应关系

| 位置 | 任务 | 主要源码 | 主要输出 |
| --- | --- | --- | --- |
| 第 3 章 | 降阶、混合插值、门控训练和结点补偿 | `src/model.py`、`src/base.py` | 供实验程序调用 |
| 第 4.4.4、4.4.5 节 | `bounds` | `src/transfer.py` | `table4_11.csv`、`pointwise.csv`、`transfer.csv` |
| 第 5.8 节 | `cross` | `src/cross.py`、`src/analyze.py`、`src/sensitivity.py`、`src/verify.py` | 表 5.19 至表 5.21 的 CSV、拟合记录、逐点误差和窗口统计 |
| 附录 A、表 C.1、表 C.2 | `appendix` | `src/run.py` | `fits.csv`、`points.csv`、`seeds.csv`、`summary.csv` |

## 使用已授权的数据

将处理好的 `three.npz` 放在仓库外。下面假定它位于仓库的上一级目录。每条命令都要指定一个尚不存在的输出目录，避免覆盖旧结果。请使用根目录的入口程序运行。

```bash
python run.py --data ../three.npz --task bounds --out ../results-bounds
python run.py --data ../three.npz --task appendix --out ../results-appendix
python run.py --data ../three.npz --task cross --out ../results-cross
```

每个任务独立运行。使用 NumPy 保存的数值型 NPZ 文件应具有以下字段。

| 字段 | 形状 | 内容 |
| --- | --- | --- |
| `mu` | (100,) | 严格递增的正黏度，程序内部乘以 10⁵ |
| `ids` | (3,) | 按顺序为 70、150、161 |
| `times` | (3,) | 对应的三个模拟时刻，约为 6.99、14.99、16.09 |
| `velocity` | (3, 100, 3802, 2) | 论文快照按时刻、黏度、统一节点序号和分量排列。本仓库实验读取第一个速度分量 |

数据使用与分发须遵守提供方的授权条件。上述字段说明只规定输入格式。使用其他网格或样本时，结果会变化。

## 复核要点

- **误差界。** 在第 150 号快照上保留 12 个线性坐标和 12 个流形坐标。采用交错五折、随机种子 42。表 4.11 中原核、补偿和直接全场插值的实测平均相对误差依次约为 2.3010%、1.4933% 和 1.4919%。逐点最优权重使用留出真值，只用于事后诊断。
- **训练与输出。** `scores.csv` 中 PC、PD 分别表示低维训练配补偿和直接输出。DC、DD 为全场训练的对应两项。Const 为逐折常数门控配直接输出。对每个黏度先平均五个随机种子的误差，再按黏度等权汇总。表 5.19 至表 5.21 的 CSV 只含数据行，列顺序与论文一致。
- **窗口分析。** `windows.csv` 依次移除连续七个评价点，训练集和预测保持不变。92 个窗口彼此重叠。复用的划分、窗口和种子均不能视为独立外部样本。
- **数值差异。** 不同硬件和线性代数库可能改变末位数字。程序中包含解析梯度、极值和直接全场插值的数值检查，运行时请保留 Python 断言。

## 方法来源

低维表示参考 Guo 与 Xiao 的 *Parametric probabilistic manifold decomposition for nonlinear model reduction*，见 [DOI 10.1137/26M185758X](https://doi.org/10.1137/26M185758X)。仓库按论文中的实验设置组织门控训练、补偿与误差诊断代码。
