# CTPG

本仓库是论文 Efficient Multi-Task Reinforcement Learning with Cross-Task Policy Guidance 的 PyTorch 实现，支持以下多任务强化学习基准：

- MetaWorld Manipulation Benchmark
- HalfCheetah Locomotion Benchmark

代码基于 Facebook Research MTRL 开发：

https://github.com/facebookresearch/mtrl

本文档主要介绍环境配置、依赖安装和基本运行方式。

## 1. 环境要求

推荐使用以下版本：

- Linux
- Python 3.9
- CUDA 版本与本机 PyTorch 兼容
- MuJoCo 2.1
- MetaWorld v2.0.0
- Gym 0.18.0
- PyTorch 1.13.1

项目使用旧版 Gym 和 mujoco-py 接口。不要将 Gym 升级到 0.26 或更高版本，否则可能出现环境注册或 API 不兼容问题。

## 2. 获取 MetaWorld

MetaWorld 源码需要放在项目根目录下的 metaworld-env：

```bash
git clone --branch v2.0.0 --depth 1 \
  https://github.com/Farama-Foundation/Metaworld.git \
  metaworld-env
```

如果服务器无法访问 GitHub，可以在其他机器下载后，将整个 metaworld-env 目录复制到本项目根目录。

检查目录结构：

```text
mtrl_facebook/
├── metaworld-env/
│   ├── metaworld/
│   └── setup.py
├── config/
├── mtrl/
├── main.py
└── setup_conda_env.sh
```

如果要把 MetaWorld 源码作为本仓库的一部分提交到 Git，先删除其中的嵌套 .git 目录，否则 Git 会把它识别为子仓库：

```bash
rm -rf metaworld-env/.git
```

## 3. 准备 MuJoCo

将 MuJoCo 2.1 的 Linux 压缩包放在项目根目录：

```text
mujoco210-linux-x86_64.tar.gz
```

也可以直接准备一个目录：

```text
mujoco210/
```

安装脚本会优先使用 mujoco210/，否则解压 mujoco210-linux-x86_64.tar.gz，并将 MuJoCo 安装到：

```text
~/.mujoco/mujoco210/
```

## 4. 自动配置 Conda 环境

如果当前终端还不能使用 conda，先初始化 Conda，例如：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
```

然后在项目根目录执行：

```bash
bash setup_conda_env.sh
```

脚本默认创建并使用名为 mtrl-og 的 Python 3.9 环境。也可以指定其他环境名：

```bash
bash setup_conda_env.sh my_mtrl_env
```

安装脚本会自动完成以下工作：

1. 创建或复用 Python 3.9 Conda 环境；
2. 安装 MuJoCo 2.1；
3. 设置 MUJOCO_PY_MUJOCO_PATH、LD_LIBRARY_PATH 和 MUJOCO_GL；
4. 安装 OSMesa、GLEW、Mesa 和 patchelf 等渲染依赖；
5. 将 pip 固定为 23.3.1；
6. 安装 requirements.txt 中的 Python 依赖；
7. 安装本地 metaworld-env；
8. 测试 mujoco_py、MetaWorld 和 Gym 是否可以导入。

安装完成后激活环境：

```bash
conda activate mtrl-og
```

## 5. 手动安装依赖

如果自动脚本无法使用，也可以手动执行：

```bash
conda create -y -n mtrl-og python=3.9
conda activate mtrl-og

mkdir -p ~/.mujoco
tar -xzf mujoco210-linux-x86_64.tar.gz -C ~/.mujoco

export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL="osmesa"

python -m pip install "pip==23.3.1"
python -m pip install -r requirements.txt
python -m pip install --no-deps -e ./metaworld-env
```

如果 mujoco-py 编译时找不到 GL/osmesa.h，安装系统依赖：

```bash
sudo apt-get update
sudo apt-get install -y \
  libosmesa6-dev \
  libgl1-mesa-dev \
  libglfw3 \
  libglew-dev \
  patchelf
```

有 Conda 权限时也可以执行：

```bash
conda install -y -c conda-forge \
  patchelf glew mesalib libosmesa osmesa
```

## 6. 验证环境

在项目根目录执行：

```bash
conda activate mtrl-og
cd /path/to/mtrl_facebook

python - <<'PY'
import gym
import metaworld
import mujoco_py

metaworld.MT10()
metaworld.MT50()

print("mujoco_py: ok")
print("metaworld: ok")
print(f"gym: {gym.__version__}")
PY
```

如果输出三个 ok 或版本信息，说明基础环境配置完成。

## 7. 运行 MetaWorld-MT10

本仓库的训练入口是 main.py。运行前确保当前目录是项目根目录，并设置 PYTHONPATH=.：

```bash
cd /path/to/mtrl_facebook
conda activate mtrl-og

PYTHONPATH=. python -u main.py \
  setup=metaworld \
  env=metaworld-mt10 \
  agent=state_sac \
  experiment.should_resume=False \
  experiment.num_train_steps=1000000 \
  experiment.num_eval_episodes=32 \
  setup.seed=1
```

其中：

- env=metaworld-mt10 选择 MetaWorld MT10；
- agent=state_sac 选择状态输入的 SAC；
- experiment.num_train_steps 设置训练步数；
- experiment.num_eval_episodes 设置每次评估的 episode 数；
- setup.seed 设置随机种子；
- experiment.should_resume=False 表示从头开始，不读取已有实验。

运行 MT50：

```bash
PYTHONPATH=. python -u main.py \
  setup=metaworld \
  env=metaworld-mt50 \
  agent=state_sac \
  experiment.should_resume=False \
  experiment.num_train_steps=2000000 \
  experiment.num_eval_episodes=32 \
  setup.seed=1
```

## 8. 轻量测试评估逻辑

如果只想检查评估是否会对每个任务重复运行多个 episode，可以使用很小的训练步数：

```bash
PYTHONPATH=. python -u main.py \
  setup=metaworld \
  env=metaworld-mt10 \
  agent=state_sac \
  experiment.should_resume=False \
  experiment.init_steps=1 \
  experiment.num_train_steps=2 \
  experiment.eval_freq=1 \
  experiment.num_eval_episodes=4 \
  setup.seed=1
```

评估日志中的每个任务成功率应该以 1/4 为粒度，例如：

```text
0.0、0.25、0.5、0.75、1.0
```

## 9. 配置文件

主要配置位于 config/：

```text
config/
├── agent/       # 算法和网络配置
├── env/         # 环境配置
├── experiment/  # 训练步数、评估频率等
├── metrics/     # 日志指标
├── replay_buffer/
├── setup/
└── config.yaml  # Hydra 默认配置入口
```

Hydra 支持在命令行覆盖配置。例如：

```bash
PYTHONPATH=. python -u main.py \
  setup=metaworld \
  env=metaworld-mt10 \
  agent=state_sac \
  setup.seed=3 \
  experiment.num_eval_episodes=4 \
  replay_buffer.batch_size=256
```

## 10. 常见问题

### 10.1 ModuleNotFoundError

请确认当前目录是项目根目录，并设置：

```bash
export PYTHONPATH=.
```

不要从其他目录直接运行 main.py。

### 10.2 omegaconf==2.0.6 安装失败

本项目依赖旧版本 Hydra 和 OmegaConf。请先降级 pip：

```bash
python -m pip install "pip==23.3.1"
```

然后重新执行：

```bash
python -m pip install -r requirements.txt
```

### 10.3 找不到 GL/osmesa.h

请按照前面的 OSMesa 依赖安装部分安装：

```bash
sudo apt-get install -y libosmesa6-dev libgl1-mesa-dev libglfw3 libglew-dev patchelf
```

### 10.4 无显示器或服务器没有桌面环境

使用 OSMesa 后端：

```bash
export MUJOCO_GL=osmesa
```

setup_conda_env.sh 会自动为 Conda 环境写入该配置。

### 10.5 Git 中不应提交的文件

训练日志、模型和临时输出通常不应提交到 Git。仓库的 .gitignore 已忽略常见的日志、模型、缓存和构建文件。配置文件位于 config/，不应被忽略。

## 11. 参考项目

- MTRL：https://github.com/facebookresearch/mtrl
- MetaWorld：https://github.com/Farama-Foundation/Metaworld
- Gym：https://github.com/openai/gym
- mujoco-py：https://github.com/openai/mujoco-py
