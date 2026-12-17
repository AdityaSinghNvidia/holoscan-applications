// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>

#include <holoscan/core/execution_context.hpp>

namespace context_aware_encoding {

// Shared by the replayer and the terminal consumers, and read by main.cpp to detect a stalled run.
// A terminal consumer ends a branch of the graph: the policy sink, with --cae encode the stream
// writer, and an auxiliary sink a use case adds for an output it does not use (the endoscopy use
// case's tool-coordinate sink). Each one counts the frames it has handled, in frame order. A frame
// is complete once every counted consumer has handled it; the admission bound (frames_in_flight())
// and completion (finish_if_ready()) cover exactly the counted consumers, so a terminal consumer
// that does not count is not covered and its connection can fill. Completion is requested only
// after every counted consumer has handled every frame; stopping at source EOF would discard
// queued work.
struct RunProgress {
  std::uint32_t expected{};
  bool encode{};           // --cae encode: the stream writer counts in `encoded`
  bool count_auxiliary{};  // set by a use case whose auxiliary sink counts in `auxiliary`
  std::atomic<std::uint32_t> emitted{};    // frames the replayer has published
  std::atomic<std::uint32_t> policies{};   // policy maps checked by the policy sink
  std::atomic<std::uint32_t> encoded{};    // access units written by --cae encode
  std::atomic<std::uint32_t> auxiliary{};  // frames handled by the use case's auxiliary sink

  // Policy maps plus access units completed so far; it grows whenever the run makes progress. The
  // auxiliary count is left out: when the auxiliary sink stalls, the admission bound stops the
  // replayer within a few frames, and the policy count stops with it.
  [[nodiscard]] std::uint64_t completed() const noexcept {
    return std::uint64_t{policies.load()} + encoded.load();
  }

  // Frames every counted consumer has handled. Each counts frames in order, so this is the
  // smallest of their counts.
  [[nodiscard]] std::uint32_t complete_frames() const noexcept {
    std::uint32_t complete = policies.load();
    if (encode) complete = std::min(complete, encoded.load());
    if (count_auxiliary) complete = std::min(complete, auxiliary.load());
    return complete;
  }

  // Frames the replayer has published that are not complete yet. The completion counts are read
  // before the published count, so a completion that happens during this call can only make the
  // result too large, never too small.
  [[nodiscard]] std::uint32_t frames_in_flight() const noexcept {
    const std::uint32_t complete = complete_frames();
    const std::uint32_t published = emitted.load();
    return published > complete ? published - complete : 0U;
  }

  // Called by every counted consumer after it has counted a frame: requests completion once every
  // counted consumer has handled every frame.
  void finish_if_ready(holoscan::ExecutionContext& context) const {
    if (complete_frames() == expected) context.request_completion();
  }
};

}  // namespace context_aware_encoding
