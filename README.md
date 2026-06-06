# Code Instruction for CTPG

This repository hosts the PyTorch implementation of "**Efficient Multi-Task Reinforcement Learning with Cross-Task Policy Guidance**" (CTPG) on two benchmarks: **HalfCheetah Locomotion Benchmark** and **MetaWorld Manipulation Benchmark**.

**NOTE**:

The code is based on the [MTRL](https://github.com/facebookresearch/mtrl) codebase.

The [HalfCheetah Locomotion Benchmark](https://breakend.github.io/gym-extensions/) is already integrated into the code and does not require additional installation.

The [MetaWorld Manipulation Benchmark](https://meta-world.github.io/) requires extra installation. Since MetaWorld is under active development, all experiments are performed on the stable release version v2.0.0: https://github.com/Farama-Foundation/Metaworld/tree/v2.0.0.



## Setup

1. Put the MetaWorld v2.0.0 source code under `metaworld-env/`.

On a machine that can access GitHub:

```shell
git clone --branch v2.0.0 --depth 1 https://github.com/Farama-Foundation/Metaworld.git metaworld-env
```

If the training server cannot access GitHub, copy this `metaworld-env/` directory to the CTPG project root.

If you want the training server to get MetaWorld together with this project via `git clone`, commit `metaworld-env/` as a normal source directory in this repository. Do not keep `metaworld-env/.git`; otherwise Git will treat it as an embedded repository/submodule instead of committing the actual MetaWorld files.

2. Put the MuJoCo 2.1 Linux package under the project root.

The setup script looks for either of these local files:

```shell
mujoco210-linux-x86_64.tar.gz
mujoco210/
```

If you want the training server to get MuJoCo together with this project via `git clone`, commit `mujoco210-linux-x86_64.tar.gz` to this repository before pushing.

3. Set up the working environment:

```shell
bash setup_conda_env.sh
```

The script creates a `ctpg` conda environment with Python 3.9, installs MuJoCo to `~/.mujoco/mujoco210`, writes MuJoCo environment variables into the conda environment, downgrades pip before installing `requirements.txt`, and installs MetaWorld from the local `metaworld-env/` directory.

4. Set up MuJoCo runtime dependencies if needed:

The script attempts to install common mujoco-py rendering dependencies from conda-forge:

```shell
conda install -y -c conda-forge patchelf glew mesalib libosmesa osmesa
```

If the server cannot access conda-forge, the script will also try apt. You can install the required OSMesa headers manually:

```shell
apt-get update
apt-get install -y libosmesa6-dev libgl1-mesa-dev libglfw3 libglew-dev patchelf
```

The key file needed by `mujoco_py` is `GL/osmesa.h`.

If you want to set up the environment manually instead of using the script:

```shell
conda create -n ctpg python=3.9
conda activate ctpg
mkdir -p ~/.mujoco
tar -xzf mujoco210-linux-x86_64.tar.gz -C ~/.mujoco
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL=osmesa
python -m pip install "pip==23.3.1"
python -m pip install -r requirements.txt
python -m pip install --no-deps -e ./metaworld-env
```



## Training

Use the `scripts/start.sh` script to quickly run the code as follows:

```shell
bash scripts/start.sh $alg $env $map
```

- `$alg` includes: `guide_mtsac`, `guide_mhsac`, `guide_pcgrad`, `guide_sm`, `guide_paco`
- `$env` includes: `metaworld` and `gym_extensions`
- `$map` includes:
  - `mt10`, `mt50` (for `metaworld`)
  - `halfcheetah_gravity-mt5`, `halfcheetah_body-mt8` (for `gym_extensions`)

For example, to run `MHSAC w/ CTPG` on the `MetaWorld-MT10` setup:

```shell
bash scripts/start.sh guide_mhsac metaworld mt10
```

All results will be saved in the `log` folder.



## See Also

Refer to [MTRL](https://github.com/facebookresearch/mtrl), [Gym-extensions](https://github.com/Breakend/gym-extensions), [MetaWorld](https://github.com/Farama-Foundation/Metaworld), [mujoco-py](https://github.com/openai/mujoco-py) for additional instructions.
