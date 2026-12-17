// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <utility>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/core/tensor_contract.hpp>

#include "common/run_progress.hpp"

namespace context_aware_encoding {

// Consumes the model's tool coordinates, FP32 [1,7,2] in device memory. The policy maps use only
// the probabilities and masks, but LstmInferenceOp publishes every model output and a
// publication needs a consumer, so this operator takes each sample and releases it.
//
// It is a terminal consumer of every frame, so it counts each sample in RunProgress::auxiliary
// and requests completion once every counted consumer is done (see common/run_progress.hpp). The
// use case sets RunProgress::count_auxiliary, which brings this branch under the replayer's
// in-flight bound: uncounted, a stalled sink could fill its connection while the policy path
// advances, and LstmInferenceOp's publication into it would fail.
class ToolCoordinatesSinkOp final : public holoscan::Operator<> {
 public:
  // progress must not be null.
  explicit ToolCoordinatesSinkOp(std::shared_ptr<RunProgress> progress)
      : progress_(std::move(progress)) {
    if (!progress_) {
      throw holoscan::RuntimeError{holoscan::ErrorCode::kInvalidArgument,
                                   "ToolCoordinatesSinkOp requires a RunProgress"};
    }
  }

  void setup(holoscan::OperatorSpec& spec) override {
    const holoscan::TensorRepresentation device_float{
        .memory_kind = holoscan::MemoryKind::kCudaDevice,
        .dtype = kCoordinateDtype,
        .rank = 3U,
        .strides = holoscan::TensorStridePolicy::kContiguousOnly,
    };
    spec.input(scaled_coords, "scaled_coords")
        .queue_depth(2U)
        .expects_tensor(holoscan::TensorInputSpec{.representation = device_float});
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{scaled_coords});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    auto sample = scaled_coords.receive();
    if (!sample) return holoscan::make_unexpected(std::move(sample).error());
    progress_->auxiliary.fetch_add(1U);
    progress_->finish_if_ready(context);
    return {};
  }

  holoscan::Input<holoscan::Tensor> scaled_coords;

 private:
  static constexpr DLDataType kCoordinateDtype{kDLFloat, 32U, 1U};  // FP32

  std::shared_ptr<RunProgress> progress_;
};

}  // namespace context_aware_encoding
