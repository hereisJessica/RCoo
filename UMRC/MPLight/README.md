# MPLight 模块说明

本文件夹包含 MPLight 训练流程、基于扩散模型的状态恢复，以及可选的 LSTM/注意力融合机制。

## 主入口

- `MPlight_main_rec.py`: 主训练入口，包含扩散/可选 LSTM/融合恢复。

## 核心模块

- `dsi_recover.py`: 噪声注入 + 状态恢复逻辑（diffusion/LSTM/fusion）。
- `dsi_utils.py`: 日志、CSV 输出、模型保存等工具函数。
- `neighbor_utils.py`: 邻居构建 + LSTM 输入生成。
- `models_fusion.py`: LSTM 与注意力融合模型。
- `train_utils.py`: 噪声切换、环境交互、DSI/LSTM 训练辅助。

## 常用参数

这些参数由当前目录的 `utility.py` 中 `parse_arguments()` 解析

- `--alg`: 算法名称（默认 `MPLight`）。
- `--noise_type`: 噪声类型（0=随机噪声，1=缺失，5=混合）。
- `--noise_scale`: 噪声幅度（默认 0.5）。
- `--use_diffusion`: 是否启用扩散恢复。
- `--use_lstm`: 是否启用 LSTM 恢复。
- `--use_fusion`: 是否启用注意力融合（依赖 LSTM）。
- `--save_compare_csv`: 是否保存恢复对比 CSV。
- `--save_mse_csv`: 是否保存 MSE CSV。

## 输出文件

- `reward/<alg>_<scenario>_dsi_train<timestamp>/dsi_mse_log.csv`
- `reward/<alg>_<scenario>_dsi_train<timestamp>/state_comparison.csv`

## 备注

- 当 `use_lstm=False` 时，会自动关闭融合。
- 决策使用恢复后的状态。
train.py中的 action_step_size = 要改，每个算法不一样
