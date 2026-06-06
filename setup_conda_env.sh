#!/usr/bin/env bash
set -euo pipefail

# 用法：
#   bash setup_conda_env.sh            # 创建/使用默认环境 mtrl-og
#   bash setup_conda_env.sh my_env     # 创建/使用指定环境名
#
# 说明：
#   1. requirements.txt 里有 omegaconf==2.0.6，必须先把 pip 降到 24.1 以下。
#   2. MetaWorld 请提前放到 ./metaworld-env，本脚本会从本地目录安装，避免服务器访问 GitHub。
#   3. MuJoCo 2.1 请提前放到 ./mujoco210-linux-x86_64.tar.gz 或 ./mujoco210，
#      本脚本会安装到 ~/.mujoco/mujoco210，满足 mujoco-py 的默认查找路径。

ENV_NAME="${1:-mtrl-og}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
METAWORLD_DIR="${SCRIPT_DIR}/metaworld-env"
MUJOCO_TAR="${SCRIPT_DIR}/mujoco210-linux-x86_64.tar.gz"
MUJOCO_SOURCE_DIR="${SCRIPT_DIR}/mujoco210"
MUJOCO_INSTALL_ROOT="${HOME}/.mujoco"
MUJOCO_INSTALL_DIR="${MUJOCO_INSTALL_ROOT}/mujoco210"

install_mujoco() {
    if [ -f "${MUJOCO_INSTALL_DIR}/bin/libmujoco210.so" ]; then
        echo "已检测到 MuJoCo：${MUJOCO_INSTALL_DIR}"
        return
    fi

    if [ -e "${MUJOCO_INSTALL_DIR}" ]; then
        echo "错误：${MUJOCO_INSTALL_DIR} 已存在，但没有找到 bin/libmujoco210.so。"
        echo "请检查该目录，或删除后重新运行本脚本。"
        exit 1
    fi

    mkdir -p "${MUJOCO_INSTALL_ROOT}"

    if [ -d "${MUJOCO_SOURCE_DIR}" ]; then
        echo "从本地目录安装 MuJoCo：${MUJOCO_SOURCE_DIR} -> ${MUJOCO_INSTALL_DIR}"
        cp -a "${MUJOCO_SOURCE_DIR}" "${MUJOCO_INSTALL_DIR}"
    elif [ -f "${MUJOCO_TAR}" ]; then
        echo "从本地压缩包安装 MuJoCo：${MUJOCO_TAR} -> ${MUJOCO_INSTALL_ROOT}"
        tar -xzf "${MUJOCO_TAR}" -C "${MUJOCO_INSTALL_ROOT}"
    else
        echo "错误：未找到 MuJoCo 2.1 本地安装包。"
        echo "请把以下任意一种文件放到 CTPG 项目根目录："
        echo "  ${MUJOCO_TAR}"
        echo "  ${MUJOCO_SOURCE_DIR}/"
        exit 1
    fi

    if [ ! -f "${MUJOCO_INSTALL_DIR}/bin/libmujoco210.so" ]; then
        echo "错误：MuJoCo 安装后仍未找到 ${MUJOCO_INSTALL_DIR}/bin/libmujoco210.so"
        echo "请确认压缩包解压后目录名是 mujoco210。"
        exit 1
    fi

    echo "MuJoCo 安装完成：${MUJOCO_INSTALL_DIR}"
}

configure_mujoco_env_vars() {
    mkdir -p "${CONDA_PREFIX}/etc/conda/activate.d"

    cat > "${CONDA_PREFIX}/etc/conda/activate.d/ctpg_mujoco.sh" <<EOF
export MUJOCO_PY_MUJOCO_PATH="${MUJOCO_INSTALL_DIR}"
export LD_LIBRARY_PATH="${MUJOCO_INSTALL_DIR}/bin:\${LD_LIBRARY_PATH:-}"
export MUJOCO_GL="\${MUJOCO_GL:-osmesa}"
EOF

    export MUJOCO_PY_MUJOCO_PATH="${MUJOCO_INSTALL_DIR}"
    export LD_LIBRARY_PATH="${MUJOCO_INSTALL_DIR}/bin:${LD_LIBRARY_PATH:-}"
    export MUJOCO_GL="${MUJOCO_GL:-osmesa}"

    echo "已写入 MuJoCo 环境变量：${CONDA_PREFIX}/etc/conda/activate.d/ctpg_mujoco.sh"
}

has_osmesa_header() {
    [ -f "${CONDA_PREFIX}/include/GL/osmesa.h" ] || [ -f "/usr/include/GL/osmesa.h" ]
}

install_render_deps() {
    echo "安装/补齐 mujoco-py 常用渲染依赖。"

    conda install -y -c conda-forge patchelf glew mesalib libosmesa || {
        echo "警告：conda-forge 渲染依赖安装失败，继续尝试其他方式。"
    }

    if ! has_osmesa_header; then
        echo "未找到 GL/osmesa.h，继续尝试 conda-forge 的 osmesa 包。"
        conda install -y -c conda-forge osmesa || {
            echo "警告：conda-forge osmesa 安装失败，继续尝试 apt。"
        }
    fi

    if ! has_osmesa_header && command -v apt-get >/dev/null 2>&1; then
        echo "未找到 GL/osmesa.h，尝试使用 apt 安装 libosmesa6-dev。"
        if [ "$(id -u)" -eq 0 ]; then
            apt-get update && apt-get install -y \
                libosmesa6-dev \
                libgl1-mesa-dev \
                libglfw3 \
                libglew-dev \
                patchelf || {
                    echo "警告：apt 安装 OSMesa 依赖失败。"
                }
        elif command -v sudo >/dev/null 2>&1; then
            sudo apt-get update && sudo apt-get install -y \
                libosmesa6-dev \
                libgl1-mesa-dev \
                libglfw3 \
                libglew-dev \
                patchelf || {
                    echo "警告：sudo apt 安装 OSMesa 依赖失败。"
                }
        else
            echo "警告：当前用户不是 root，且没有 sudo，无法自动执行 apt 安装。"
        fi
    fi

    if ! has_osmesa_header; then
        echo "错误：仍未找到 GL/osmesa.h，mujoco_py 无法编译 OSMesa 后端。"
        echo "请在服务器上手动安装 OSMesa 开发头文件后重跑本脚本："
        echo "  conda install -y -c conda-forge patchelf glew mesalib libosmesa osmesa"
        echo "或 Ubuntu/Debian："
        echo "  apt-get update && apt-get install -y libosmesa6-dev libgl1-mesa-dev libglfw3 libglew-dev patchelf"
        exit 1
    fi

    echo "已找到 GL/osmesa.h。"
}

if ! command -v conda >/dev/null 2>&1; then
    echo "错误：没有找到 conda，请先安装 Miniconda/Anaconda 并初始化 shell。"
    exit 1
fi

eval "$(conda shell.bash hook)"

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "已存在 conda 环境：${ENV_NAME}，将直接使用。"
else
    echo "创建 conda 环境：${ENV_NAME}，Python 版本：3.9"
    conda create -y -n "${ENV_NAME}" python=3.9
fi

conda activate "${ENV_NAME}"

cd "${SCRIPT_DIR}"

echo "当前 Python：$(python --version)"

install_mujoco
configure_mujoco_env_vars
install_render_deps

echo "先降级 pip，避免 omegaconf==2.0.6 被 pip>=24.1 拒绝。"
python -m pip install "pip==23.3.1"

echo "安装 CTPG Python 依赖。"
python -m pip install -r requirements.txt

echo "安装本地已跑通的 Gym 版本，跳过它对旧 Pillow 的元数据约束。"
python -m pip install --no-deps "gym==0.18.0"

if [ ! -d "${METAWORLD_DIR}" ]; then
    echo "错误：未找到本地 MetaWorld 源码目录：${METAWORLD_DIR}"
    echo "请先在有网络的机器上准备："
    echo "  git clone --branch v2.0.0 --depth 1 https://github.com/Farama-Foundation/Metaworld.git metaworld-env"
    echo "然后把 metaworld-env 放到 CTPG 目录下。"
    exit 1
fi

echo "从本地目录安装 MetaWorld：${METAWORLD_DIR}"
python -m pip install --no-deps -e "${METAWORLD_DIR}"

echo "测试 MuJoCo / MetaWorld 导入，这一步首次运行可能会编译 mujoco_py。"
python - <<'PY'
import mujoco_py
import metaworld
import gym

metaworld.MT10()
metaworld.MT50()

print("mujoco_py ok")
print("metaworld ok")
print(f"gym {gym.__version__}")
PY

echo "环境安装完成。使用方式："
echo "  conda activate ${ENV_NAME}"
echo "  cd ${SCRIPT_DIR}"
echo "  bash scripts/start.sh guide_mtsac metaworld mt10"
