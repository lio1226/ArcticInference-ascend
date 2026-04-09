/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <torch/extension.h>
#include <torch/library.h>
#include <torch/version.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include <torch_npu/csrc/npu/Module.h>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "ops.h"
#include "utils.h"
#include "aclnn_torch_adapter/op_api_common.h"
#include "add_rms_norm_bias/add_rms_norm_bias_torch_adpt.h"
#include "apply_top_k_top_p_custom/apply_top_k_top_p_custom_torch_adpt.h"
#include "batch_matmul_transpose/batch_matmul_transpose_torch_adpt.h"
#include "dispatch_ffn_combine/dispatch_ffn_combine_torch_adpt.h"
#include "dispatch_gmm_combine_decode/dispatch_gmm_combine_decode_torch_adpt.h"
#include "dispatch_layout/dispatch_layout_torch_adpt.h"
#include "grouped_matmul_swiglu_quant_weight_nz_tensor_list/grouped_matmul_swiglu_quant_torch_adpt.h"
#include "lightning_indexer_vllm/lightning_indexer_vllm_torch_adpt.h"
#include "matmul_allreduce_add_rmsnorm/matmul_allreduce_add_rmsnorm_torch_adpt.h"
#include "mla_preprocess/mla_preprocess_torch_adpt.h"
#include "moe_combine_normal/moe_combine_normal_torch_adpt.h"
#include "moe_gating_top_k/moe_gating_top_k_torch_adpt.h"
#include "moe_init_routing_custom/moe_init_routing_custom_torch_adpt.h"
#include "sparse_flash_attention/sparse_flash_attention_torch_adpt.h"
#include "lightning_indexer_quant/lightning_indexer_quant_torch_adpt.h"
#include <c10/core/Device.h>
#include <c10/util/Exception.h>
#include <c10/util/Logging.h>

namespace arctic_inference {

std::tuple<at::Tensor, at::Tensor> npu_sum_lstm(
    const at::Tensor& states_4d,
    const at::Tensor& z4_4d,
    const at::Tensor& prev_cell,
    const c10::optional<at::Tensor>& w_cell,
    const c10::optional<at::Tensor>& b_cell,
    const c10::optional<at::Tensor>& w_state,
    const c10::optional<at::Tensor>& b_state,
    double alpha,
    double eps_cell,
    double eps_state,
    bool use_fast_gelu)
{
    // 输出形状与 prev_cell 相同
    at::Tensor out_state = at::empty(prev_cell.sizes(), prev_cell.options());
    at::Tensor out_cell = at::empty(prev_cell.sizes(), prev_cell.options());
    EXEC_NPU_CMD(aclnnSumLstm, states_4d, z4_4d, prev_cell, w_cell, b_cell,
                 w_state, b_state, alpha, eps_cell, eps_state, use_fast_gelu,
                 out_state, out_cell);
    return std::tuple<at::Tensor, at::Tensor>(out_state, out_cell);
}

} // namespace arctic_inference

TORCH_LIBRARY_EXPAND(CONCAT(_C, _ascend), ops)
{

    // AscendC custom ops
    ops.def(
        "npu_sum_lstm(Tensor states_4d, "
                     "Tensor z4_4d, "
                     "Tensor prev_cell, "
                     "Tensor? w_cell=None, "
                     "Tensor? b_cell=None, "
                     "Tensor? w_state=None, "
                     "Tensor? b_state=None, "
                     "float alpha=1.0, "
                     "float eps_cell=1e-6, "
                     "float eps_state=1e-6, "
                     "bool use_fast_gelu=True) "
        "-> (Tensor out_state, Tensor out_cell)"
    );
    ops.impl("npu_sum_lstm", torch::kPrivateUse1, &arctic_inference::npu_sum_lstm);
}
