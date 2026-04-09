#!/bin/bash

ROOT_DIR=$1
SOC_VERSION=$2
# Source CANN environment to ensure all tools and Python dependencies are available
CANN_ENV="/usr/local/Ascend/ascend-toolkit/set_env.sh"
if [[ -f "${CANN_ENV}" ]]; then
    source "${CANN_ENV}"
    echo "Sourced CANN environment from ${CANN_ENV}"
fi
# Ensure system Python packages are in PYTHONPATH for opc_tool
SYSTEM_PYTHON_SITE="/usr/local/lib/python3.10/dist-packages"
if [[ -d "${SYSTEM_PYTHON_SITE}" ]]; then
    export PYTHONPATH="${SYSTEM_PYTHON_SITE}:${PYTHONPATH:-}"
fi

if [[ "$SOC_VERSION" =~ ^ascend310 ]]; then
    # ASCEND310P series
    # currently, no custom aclnn ops for ASCEND310 series
    # CUSTOM_OPS=""
    # SOC_ARG="ascend310p"
    exit 0
elif [[ "$SOC_VERSION" =~ ^ascend910b ]]; then
    # ASCEND910B (A2) series
    # dependency: catlass
    git config --global --add safe.directory "$ROOT_DIR"
    CATLASS_PATH="${ROOT_DIR}/csrc/third_party/catlass/include"
    if [[ ! -d "${CATLASS_PATH}" ]]; then
        echo "dependency catlass is missing, try to fetch it..."
        if ! git submodule update --init --recursive; then
            echo "fetch failed"
            exit 1
        fi
    fi
    ABSOLUTE_CATLASS_PATH=$(cd "${CATLASS_PATH}" && pwd)
    export CPATH=${ABSOLUTE_CATLASS_PATH}:${CPATH}


    CUSTOM_OPS="sum_lstm;"
    SOC_ARG="ascend910b"
elif [[ "$SOC_VERSION" =~ ^ascend910_93 ]]; then
    # ASCEND910C (A3) series
    # dependency: catlass
    git config --global --add safe.directory "$ROOT_DIR"
    CATLASS_PATH=${ROOT_DIR}/csrc/third_party/catlass/include
    if [[ ! -d "${CATLASS_PATH}" ]]; then
        echo "dependency catlass is missing, try to fetch it..."
        if ! git submodule update --init --recursive; then
            echo "fetch failed"
            exit 1
        fi
    fi
    # dependency: cann-toolkit file moe_distribute_base.h
    HCCL_STRUCT_FILE_PATH=$(find -L "${ASCEND_TOOLKIT_HOME}" -name "moe_distribute_base.h" 2>/dev/null | head -n1)
    if [ -z "$HCCL_STRUCT_FILE_PATH" ]; then
        echo "cannot find moe_distribute_base.h file in CANN env"
        exit 1
    fi
    # for dispatch_gmm_combine_decode
    yes | cp "${HCCL_STRUCT_FILE_PATH}" "${ROOT_DIR}/csrc/utils/inc/kernel"

    CUSTOM_OPS_ARRAY=(
        sum_lstm
    )
    CUSTOM_OPS=$(IFS=';'; echo "${CUSTOM_OPS_ARRAY[*]}")
    SOC_ARG="ascend910_93"
else
    # others
    # currently, no custom aclnn ops for other series
    exit 0
fi


# build custom ops -DCMAKE_PREFIX_PATH=/usr/local/python3.11.14/bin/python
cd csrc/ascendC
rm -rf build output
echo "building custom ops $CUSTOM_OPS for $SOC_VERSION"
bash build.sh -n "$CUSTOM_OPS" -c "$SOC_ARG"

# install custom ops to arctic_inference/_cann_ops_custom
./output/CANN-custom_ops*.run --install-path=$ROOT_DIR/arctic_inference/_cann_ops_custom
