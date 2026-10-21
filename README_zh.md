# 肌电 RI/SI 错误率预测代码

本代码用于比较：加入 RI 后，能否更准确地预测手势识别器在独立测试重复上的错误率。包括 Ninapro DB6、GRABMyo、UniBo-INAIL 三个数据集。各数据集分别拟合预测模型，不直接迁移 DB6 的回归系数。

完整命令见 [英文 README](README.md)、[接口说明](docs/run_interface.md) 和 [输入格式](docs/input_formats.md)。

## 安装与首次运行

安装 Python 3.12，将终端切换到本文件所在目录。macOS/Linux 可运行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run.py validate
python scripts/run.py predict --check-reference
python scripts/run.py figures
```

Windows 在 PowerShell 使用 `.venv\Scripts\Activate.ps1` 激活环境。当前已在 macOS、Python 3.12.14 上核查；尚未在其他系统测试。

这组命令使用随包提供的 CSV，复算主条件的 160 个模型 MAE、40 个配对比较及区间，并绘制正文及补充材料的六幅图。它们不重新训练手势识别器。结果保存在 `outputs/`，核对结果见 `outputs/predictions/summary.json`。绘图使用提供的数值表，不会自动读取刚刚产生的预测文件。

想先试一个较小条件，可运行：

```bash
python scripts/run.py predict --dataset DB6 --budget 1 --si TC --check-reference --output outputs/DB6_1s_TC
```

## 从原始数据重新训练

先到各数据集的官方来源自行下载，原始波形不在本仓库中。复制 `configs/example.json` 为 `configs/local.json`，填写数据路径。配置文件中的相对路径以配置文件位置为起点；命令行相对路径以终端当前目录为起点。

按英文 README 的顺序执行 `indices`、`check-indices`、`features`、`recognize`，再按需运行源窗口匹配和目标窗口控制。`recognize` 才会重新训练识别器并计算实际错误率、RI 和 SI。UniBo-INAIL 仅设完整的 1 秒条件。

公开版整理时已复算全部主预测结果，并从原始波形抽查了六个识别单元；没有为代码打包重新训练全部识别器。详见 [核查范围](docs/validation.md)。

## 上传内容

保留代码、14 个结果与指标 CSV、示例配置及说明文件。不要上传原始肌电波形、本机路径配置、虚拟环境、缓存、训练模型或论文草稿。`.gitignore` 已列出相应排除项；通过网页上传时仍应选择整理好的文件，网页上传不会自动按本机 `.gitignore` 筛选文件。

数据来源及使用条件见 [数据说明](docs/data_sources.md)。本项目的原创代码、示例配置及项目说明采用 [MIT 许可证](LICENSE)。原始数据、`data/` 表格、数据集许可文本和第三方依赖不适用这份代码许可，仍保留各自适用的使用条件。使用研究分析或结果时，请参照 [引用说明](docs/citation.md) 引用相应研究和数据集。
