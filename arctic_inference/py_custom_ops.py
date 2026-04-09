import torch
import os

import logging
from arctic_inference.ops.pypto.sum_lstm import sum_lstm_graph

logger = logging.getLogger(__name__)


def try_load_torch_library() -> bool:
    package_name = 'arctic_inference'
    module_basename = '_cann_opes_custom'

    package_path = __import__(package_name).__path__[0]

    # Dynamically locate the compiled extension (handles .cpython-310... suffix)
    for file in os.listdir(package_path):
        if file.startswith(module_basename) and file.endswith('.so'):
            library_path = os.path.join(package_path, file)
            break
    else:
        logger.info("Could not find compiled custom_ops library in package.")
        return False

    try:
        torch.ops.load_library(library_path)
        logger.info(f"Successfully loaded custom ops from {library_path}.")
        return True
    except RuntimeError as e:
        logger.info(
            f"Unable to load custom library from {library_path}. RuntimeError: {e}. Falling back to original implementation."
        )
        return False
    except Exception as e:
        logger.info(
            f"Unable to load custom library from {library_path}. Exception: {e}. Falling back to original implementation."
        )
        return False


def try_load_jit_library() -> bool:
    try:
        from arctic_inference.op_builder.swiftkv_ops_builder import SwiftKVOpsBuilder
        swiftkv_ops_module = SwiftKVOpsBuilder().load()

        logger.info("Successfully loaded SwiftKVOpsBuilder JIT library.")
        return True
    except ImportError as e:
        logger.info(
            f"Unable to import SwiftKVOpsBuilder. ImportError: {e}. Falling back to original implementation."
        )
        return False
    except Exception as e:
        logger.info(
            f"Unable to load JIT library. Exception: {e}. Falling back to original implementation."
        )
        return False


def sum_lstm(
    states_4d: torch.Tensor,
    z4_4d: torch.Tensor,
    prev_cell_d: torch.Tensor,
    w_cell: torch.Tensor | None,
    b_cell: torch.Tensor | None,
    w_state: torch.Tensor | None,
    b_state: torch.Tensor | None,
    alpha: float,
    eps_cell: float,
    eps_state: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.arctic_inference.npu_sum_lstm(
        states_4d, z4_4d, prev_cell_d, w_cell, b_cell, w_state, b_state, alpha,
        eps_cell, eps_state)


def sum_lstm_pypto(
    states_4d: torch.Tensor,
    z4_4d: torch.Tensor,
    prev_cell_d: torch.Tensor,
    w_cell: torch.Tensor | None,
    b_cell: torch.Tensor | None,
    w_state: torch.Tensor | None,
    b_state: torch.Tensor | None,
    state_d: torch.Tensor,
    cell_d: torch.Tensor,
    alpha: float,
    eps_cell: float,
    eps_state: float,   
):
    return sum_lstm_graph(
            states_4d, z4_4d, prev_cell_d, w_cell, b_cell, w_state, b_state,
            state_d, cell_d, alpha, eps_cell, eps_state)