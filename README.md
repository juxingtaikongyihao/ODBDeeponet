README — DeepONet 与对比模型训练与评估指南
=================================

概述
----
本项目目的是从 Abaqus ODB 导出有限元仿真数据，准备用于机器学习（以 DeepONet 为主）以及四种对比模型（RNN、CNN、Seq2Seq、Transformer）的训练、推理与对比评估。项目已实现：

- 从 ODB 提取每帧（frame）每节点的坐标、应力（S）、应变（E）、位移（U，可选）以及反力（RF/CF，如存在），输出为 train_data 目录内的标准化格式（memmap 支持，节省内存）。
- 五种模型：DeepOnet、RNN、CNN、Seq2Seq、Transformer，每个模型在独立文件夹、相互独立但共享同一套 train_data 数据。
- 高性能训练实现：针对 PyTorch 2.9.0 + CUDA 13 优化，支持 torch.compile（如可用）、混合精度训练（autocast + GradScaler）、DataLoader 优化、ReduceLROnPlateau 学习率调度、早停（early stopping）、TensorBoard 日志、模型检查点。
- 分块（chunked）推理工具，用于在节点数极大时节省显存。
- compare_models.py：对已训练模型逐个进行推理评估并生成对比报告（MSE、RMSE、MAE 与分通道指标），便于后处理与性能比较。

## 环境准备（PyTorch 2.9.0 + CUDA 13.0；Windows 与 Linux）

推荐 Python 版本：3.9 / 3.10 / 3.11/3.12/3.13

重要说明
- PyTorch GPU wheel（如 torch==2.9.0+cu13.0）要求宿主机 NVIDIA 驱动与 CUDA 13.0 兼容。若驱动不匹配，请使用 CPU wheel（torch==2.9.0+cpu）进行开发或测试。
- 本仓库包含多个训练/推理脚本（DeepOnet、RNN、seq2seq、transformer 等），均使用统一的 train_data 数据接口（train_data/dataloader.py）。

1) Windows 11（PowerShell，推荐）
- 将仓库克隆到本机：
  - git clone https://github.com/juxingtaikongyihao/ODBDeeponet.git
- 运行 PowerShell 安装脚本（默认安装 GPU wheel，需要匹配的驱动）：
  - powershell -ExecutionPolicy RemoteSigned -File .\setup_env.ps1
- 激活虚拟环境（PowerShell）：
  - & .\.venv\Scripts\Activate.ps1
- 验证：
  - python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

2) Windows（CMD / Batch）
- 运行： setup_env.bat
- 激活： .venv\Scripts\activate.bat

3) Linux (bash)
- 运行： bash setup_env.sh
- 激活： source .venv/bin/activate

4) CPU-only (CI 或无 GPU 的开发机器)
- 安装 CPU wheel：
  - pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.9.0+cpu" torchvision
  - pip install -r requirements.txt

5) 依赖文件
- requirements.txt：基础依赖（不包含 torch wheel）
- requirements-gpu.txt：说明用于 GPU wheel（不要直接 pip install，此类 wheel 需加 index-url）

6) Docker
- 仓库包含示例 Dockerfile（基于 CUDA 13 运行时），适合在 Linux 容器中做 GPU 训练（在 Windows 使用 Docker Desktop + WSL2 时可用）。

7) 运行示例（DeepOnet 推理）
- 假设已有 models_saved/DeepOnet/deeponet_best.pth
  - python DeepOnet/infer.py --model_path models_saved/DeepOnet/deeponet_best.pth --frame_idx 0 --out_dir preds/deeponet

8) 数据导出／注意
- 请继续使用你现有的 prepare_data_from_odbs.py 脚本来从 .odb 文件导出 data/（我不会改动该脚本与 data/）。
- dataloader.py 会读取 data/ 下的 memmap/npy/scaler 等数据（见 train_data 目录说明）。

9) CI
- 仓库已新增 GitHub Actions workflow（在 ubuntu-latest 与 windows-latest 上做 CPU smoke-test，安装 torch==2.9.0+cpu）。

其余文档（项目结构、模型说明、训练参数等）保持原有内容不变。

项目目录（顶层）
----------------
建议的项目根目录结构（你应将脚本与数据按此组织）：

- project-root/
  - data/
    - train_data/                ← 从 ODB 导出的数据（见下面字段说明）
  - DeepOnet/                    ← DeepONet 模型实现、训练模型、推理
    - model.py
    - train.py
    - infer.py
  - RNN/                         ← RNN 对比模型（独立）
    - model.py
    - train.py
    - infer.py
  - CNN/                         ← CNN 对比模型（独立）
    - model.py
    - train.py
    - infer.py
  - seq2seq/                     ← Seq2Seq 对比模型（独立）
    - model.py
    - train.py
    - infer.py
  - transformer/                 ← Transformer 对比模型（独立）
    - model.py
    - train.py
    - infer.py
  - train_data/                   ← 数据加载器与帮助脚本（所有模型共享）
    - dataloader.py              ← 统一数据加载接口（memmap、安全加载、scaler 等）
    - export_train_data.py       ← Abaqus-Python 脚本：从 ODB 导出 train_data（在 Abaqus Python 中运行）
  - compare_models.py            ← 对已训练模型逐个评估并生成对比报告（JSON + per-channel CSV）
  - reports/                     ← compare_models.py 输出（报告/CSV）
  - models_saved/                ← 训练保存的模型（每个模型各自文件夹）
  - logs/                        ← TensorBoard 日志（训练时自动写入）
  - README.md                    ← 本文件（说明与运行步骤）

train_data 目录说明（输出文件与含义）
-----------------------------------
export_train_data.py 会生成（默认 path: data/train_data）：

- trunk_coords.npy: (n_nodes, 3) — 每个节点的 x,y,z 坐标（float32）。
- node_list.pkl: 列表 [(instanceName,nodeLabel), ...]，用于映射。
- node_list_preview.txt: 前若干节点的文本预览，便于校验。
- outputs.npy: (n_frames, n_nodes, n_channels) — memmap 格式（float32）。n_channels 由存在的场决定（Ux/Uy/Uz（可选） + S11..S23 + E11..E23）。
- frames_outputs_channels.txt: 每行一个通道名（顺序对应 outputs 的最后一维）。
- obs_indices.npy: (n_obs,) — 建议的观测节点索引（branch 输入使用）。
- scaler.npz: 标准化参数（branch_mean, branch_std, target_mean, target_std）。训练脚本会尝试加载此文件；若不存在，训练脚本也可在线计算但会耗时。
- frames_F_global.npy 或 frames_loads_placeholder.npy: 如果 ODB 有 RF/CF 字段，会导出每帧的全局力向量；若无导出占位文件。
- frame_index_map.pkl: 列表 [(stepName, frameIndex), ...]，便于追溯来源。

如何从 ODB 导出 train_data（必须在 Abaqus Python 环境中）
--------------------------------------------------------
在 Abaqus Python 环境（能导入 odbAccess）中运行：
示例：
  abaqus python train_data/export_train_data.py --odb path/to/your.odb --out_dir data/train_data --obs_n 200 --compute_scaler

常用参数：
- --odb : ODB 文件路径（必填）
- --out_dir : 输出目录，默认 data/train_data
- --obs_n : 随机选的观测节点数（branch 输入），默认 200
- --compute_scaler : 是否计算并保存 scaler.npz（推荐开启）
- --max_frames : 若数据量太大，可只导出前 N 帧以调试
- --no_node_avg : 不把元素 GP 平均到节点（通常不建议）

模型说明与原理
----------------

1) DeepONet（文件夹：DeepOnet）
- 原理：DeepONet 将算子学习拆为两部分：Branch（表示输入函数）与 Trunk（表示坐标）；最终通过 Branch 的 embedding 与 Trunk 的 embedding 对应通道点乘得到输出函数在给定坐标处的值。
- 优势：专门用于学习从函数到函数的映射（如载荷函数到位移/应力场），对于有“函数输入 + 空间坐标输出”的问题非常适合。
- 实现特点：Branch 接受观测节点应力应变（flatten），Trunk 接受坐标 (x,y,z)，网络使用 MLP；输出 Q 个通道（所有应力/应变分量）。为减少显存问题，提供 chunked 推理。

2) RNN（RNN 目录）
- 原理：把节点视作一个序列位置，用 LSTM（或多层 LSTM）建模节点序列。在每节点输入中拼接该节点坐标与全局 branch embedding（由观测点的应变编码得到），LSTM 输出每节点的预测值。
- 优势：在节点序列存在明显顺序或依赖时可捕获长距离依赖；易于实现并行化（批次内节点维度通过 LSTM 处理）。
- 实现要点：使用 LayerNorm、GELU、mixed precision、torch.compile（如可用）。

3) CNN（CNN 目录）
- 原理：把节点序列作为 1D 信号，使用 1D 卷积网络（多层卷积 + 激活）处理（输入为坐标+branch embedding），最后 1x1 卷积映射到 Q 输出通道。
- 优势：并行计算好、收敛快、局部特征提取强；适合规则节点顺序或邻域关系可通过网格重排序简化建模。
- 实现要点：合理设计卷积核大小与通道数；使用 Conv1d、GELU、AdamW。

4) Seq2Seq（seq2seq 目录）
- 原理：编码器对观测节点序列（每一项为坐标+观测应变）编码得到全局表示；解码器以 trunk 坐标序列为输入（并使用编码器隐藏态初始化）并输出对应节点的预测（非自回��）。
- 优势：适合“观测序列 → 全网格序列”的翻译型问题，编码器能聚合观测信息。
- 实现要点：LSTM 编码器与 LSTM 解码器；解码器输入为完整 trunk 坐标序列同时并行解码。

5) Transformer（transformer 目录）
- 原理：基于自注意力机制，Encoder（处理观测节点序列）与 Decoder（处理 trunk 坐标序列）交互，输出每个 trunk 位置的预测。
- 优势：强的表达能力与长距离信息整合能力，尤其适合观测信息空间分布复杂的情况。
- 实现要点：使用 nn.Transformer / TransformerEncoder/Decoder；带位置编码；支持多头自注意力；对大节点数需分块推理。

共有实现与训练细节（所有模型）
--------------------------------
- 数据接口：所有模型统一通过 train_data/dataloader.py 加载数据（trunk_coords、outputs memmap、channels、obs_indices、E_indices、scaler）。
- Branch 输入：默认用观测节点处的应变通道（E11..E23）构成 branch 向量，形式为 (n_obs * n_E,)。
- Target 输出：每节点所有通道（S + E + 可选 U），形状 (n_nodes, n_channels)。
- 标准化：训练前用 scaler.npz（branch_mean/std，target_mean/std）对输入与输出做归一化（训练脚本会尝试加载 scaler.npz，若缺失大多数训练脚本会提供在线计算选项）。
- 训练优化：
  - 支持 torch.compile（若 PyTorch 与环境支持则启用），可以加速模型（尤其是 MLP / conv / transformer）。
  - 混合精度训练（autocast + GradScaler）以提高 GPU 计算速度并降低显存占用。
  - 优化器使用 AdamW，带 weight_decay 可选。
  - LR 调度使用 ReduceLROnPlateau（以验证集 loss 为准）。
  - 早停策略：当验证集若干 epoch 无提升则提前停止训练。
  - TensorBoard 日志：训练过程记录 train/val loss。
- 分块（chunked）推理：当 n_nodes 很大时（数万+），Trunk 的 (n_nodes, Q, p) 中间张量可能导致显存溢出。提供 chunked_predict / chunked_inference 工具按节点分块计算预测并拼接，以保证推理可在有限显存上运行。

训练与推理（示例步骤）
---------------------
1) 环境准备
- 在提取数据与 Abaqus 脚本中运行所需的 Abaqus Python（提取时）。
- 在训练机器上安装 PyTorch 2.9.0 + CUDA 13.0 版本（示例）：
  pip install torch==2.9.0+cu13.0 torchvision --index-url https://download.pytorch.org/whl/cu13.0.html
- 其它依赖：numpy, tqdm, tensorboard
  pip install numpy tqdm tensorboard

2) 从 ODB 导出 train_data（在 Abaqus Python 环境中）
- 示例：
  abaqus python train_data/export_train_data.py --odb path/to/your.odb --out_dir data/train_data --obs_n 200 --compute_scaler
- 结果会在 data/train_data 中生成上面列出的文件。

3) 单独训练每个模型（在常规 Python + GPU 环境中）
- DeepONet：
  python DeepOnet/train.py --data_dir data/train_data --save_dir models_saved/DeepOnet --epochs 200 --batch_size 8
- RNN：
  python RNN/train.py --data_dir data/train_data --save_dir models_saved/RNN --epochs 200 --batch_size 8
- CNN：
  python CNN/train.py --data_dir data/train_data --save_dir models_saved/CNN --epochs 200 --batch_size 8
- Seq2Seq：
  python seq2seq/train.py --data_dir data/train_data --save_dir models_saved/seq2seq --epochs 200 --batch_size 8
- Transformer：
  python transformer/train.py --data_dir data/train_data --save_dir models_saved/transformer --epochs 200 --batch_size 8

每个脚本支持常见超参（学习率、隐藏层大小、p、early stop、LR调度等），训练中会把 best 模型保存到各自 save_dir（文件名如 *_best.pth），并写入 TensorBoard 日志到 logs/ 下。

4) 单模型推理（示例）
- DeepONet 推理（把模型路径替换为你训练得到的 best.pth）：
  python DeepOnet/infer.py --data_dir data/train_data --model_path models_saved/DeepOnet/deeponet_best.pth --frame_idx 0 --out_dir preds/deeponet
- RNN:
  python RNN/infer.py --data_dir data/train_data --model_path models_saved/RNN/rnn_best.pth --frame_idx 0 --out_dir preds/rnn
- 其它模型同理（调用各自的 infer.py）

5) 模型对比（在所有模型都单独训练完后）
- 用 compare_models.py 对已训练模型逐个推理并生成对比报告（MSE, RMSE, MAE）与 per-channel CSV：
  python compare_models.py --data_dir data/train_data --models_dir models_saved --models DeepOnet,RNN,CNN,seq2seq,transformer --out_report reports/compare.json --out_dir reports --device cuda
- compare_models.py 会根据 models_saved/<ModelName>/ 内的 *_best.pth 或 *_final.pth 加载模型并对指定帧（默认全部帧）进行评估，输出 JSON 报告与 per-channel CSV。

功能总结（项目能做什么）
------------------------
- 从 ODB 自动化生成 ML 训练数据（每帧为样本，节点为空间采样点，支持 S/E/U/RF 字段），并保存为高效的 memmap 格式，便于后续训练与推理。
- 支持五种模型（DeepONet + 四种对比模型），它们独立训练、独立推理，但共用同一套数据接口，便于公平对比。
- 在 GPU（PyTorch 2.9.0 + CUDA 13）上通过多项优化（torch.compile、autocast、GradScaler、DataLoader 优化、LR 调度、早停）实现高效训练。
- 支持大规模网格的分块推理，降低显存占用。
- 支持模型性能对比（compare_models.py），输出全局与分通道误差度量，便于选择模型与调参。

调参与实务建议
----------------
- 数据准备：建议先用小规模数据（例如少量帧与节点）快速调试流程与模型，再放大规模训练。
- 观测节点 obs_indices：观测点数与选点策略对结果影响很大。可尝试多种策略：随机、均匀采样、边界/支座优先、基于重要性（应力集中区）选点。
- 归一化：务必使用 scaler（branch/target mean/std）。一般在提取脚本中用全部样本或训练集计算 scaler，并保存为 scaler.npz。
- 模型规模：DeepONet 的 p、RNN 的 LSTM 隐层、Transformer 的 d_model/head 数等可按数据规模与显存调整。大模型往往更强但需更多训练样本。
- 显存与分块：若 n_nodes 很大（> 1e5），建议使用分块推理/分块训练策略（可联系我帮你把训练改为梯度分块）。
- 评估：使用 compare_models.py 在相同测试集上对比 MSE/RMSE/MAE，并检查分通道误差（例如关注 S11 或主应力的表现）。

常见问题与排错建议
-------------------
- 无法导入 odbAccess：请确认在 Abaqus 自带的 Python 环境中运行导出脚本（export_train_data.py）。
- outputs.npy 文件很大：考虑只导出并训练关键帧或下采样网格；或使用更大磁盘/SSD。
- 显存不足：减小 batch_size、减小模型规模、使用 chunked 推理或在训练中分块计算 trunk 输出（我可以根据你的节点规模改写训练循环）。
- PyTorch compile 无法启用：不是所有平台/组合均支持 torch.compile；脚本会自动回退到非编译模式。
