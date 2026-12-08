// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include <acl/acl_rt.h>
#include <stdexcept>

namespace c10_npu {
inline bool isStreamCapturingMayInitCtx(aclrtStream stream) {
    aclmdlRICaptureStatus status;
    aclmdlRI model;
    if (aclmdlRICaptureGetInfo(stream, &status, &model) != ACL_SUCCESS) {
        throw std::runtime_error("aclmdlRICaptureGetInfo failed");
    }
    return status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE;
}
}  // namespace c10_npu
