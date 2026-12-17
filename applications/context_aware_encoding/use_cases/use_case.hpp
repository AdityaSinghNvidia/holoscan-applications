// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// The interface every context-aware encoding use case implements.
//
// A use case turns the replayed RGB frames into one policy map per frame. Everything after the
// policy map, from the policy sink to the encoder, is shared and lives in common/.
//
// To add a use case <name>:
//   1. Implement UseCase in use_cases/<name>/, like the existing use cases' pipeline.cpp. Count
//      every terminal consumer it adds in RunProgress, as described below.
//   2. Declare its factory, make_<name>_use_case(), at the end of this file.
//   3. Add {"<name>", &make_<name>_use_case} to kUseCases in main.cpp.
//   4. Add its sources to add_executable(context_aware_encoding ...) in cpp/CMakeLists.txt.
//   5. Add use_cases/<name>/config.json holding exactly the built-in defaults of its policy
//      configuration and keep the two equal: add the file to the arguments of the
//      cae_policy_config test in CMakeLists.txt and compare it with the defaults in
//      tests/policy/cae_policy_config_test.cpp, as that test does for the existing use cases.
//   6. Install that config.json with an install(FILES ...) rule in CMakeLists.txt.
//   7. Add its tests under tests/ and register them in tests/CMakeLists.txt.
//
// The policy map a use case emits must follow this contract, because the encoder pairs frames and
// maps by arrival order. The policy sink checks every item marked (checked) and fails the run on
// the first map that breaks one:
//   - payload: a holoscan::schema::ImageT with encoding MONO8 (checked) and exactly the width and
//     height of PolicyBranch::description (checked); the grid may have any size and spans the
//     whole frame;
//   - data: a uint8 Tensor (checked) in CUDA device memory (checked) of shape [height, width]
//     (checked), packed row-major (checked), so exactly width * height bytes (checked), one
//     policy value 0..4 (PolicyId) per cell (checked);
//   - header: ImageT::header is required (checked). Set its capture_timestamp_ns to the frame's
//     capture timestamp; the sink itself reads the capture time from the sample metadata;
//   - exactly one map per frame, in frame order, including frames where nothing was detected;
//   - sample metadata: frame_id set to the 1-based frame number, the publication sequence of the
//     frame (checked), and the frame's capture time forwarded unchanged through
//     holoscan::EmitOptions::capture_time, never replaced by activation time. The sink writes this
//     capture time to the dump's frames.jsonl;
//   - the policy output, and every other tensor output the use case adds, is listed in
//     PolicyBranch::device_outputs so that it is bound to CUDA device 0.
//
// The replayer keeps at most a few frames in flight, counted at the terminal consumers in
// RunProgress (common/run_progress.hpp), so that no lossless connection fills; the run completes
// once every counted consumer has handled every frame. main.cpp counts the consumers of the policy
// output. Every other terminal consumer a use case adds, an operator that takes one of its outputs
// and publishes nothing, must be counted too, or the bound does not cover its branch and a stall
// there fails the publication into it: in build(), set UseCaseSettings::progress->count_auxiliary,
// and in the consumer's compute(), add each frame to RunProgress::auxiliary in frame order, then
// call RunProgress::finish_if_ready(). The endoscopy use case's ToolCoordinatesSinkOp does this.
// RunProgress has one auxiliary count; a use case with several such consumers must add counts
// there.

#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <holoscan/core/graph.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

#include "common/output/policy_map_description.hpp"
#include "common/run_progress.hpp"
#include "common/video_source/video_stream_replayer.hpp"

namespace context_aware_encoding {

// Settings every use case receives once the command line is validated.
struct UseCaseSettings {
  VideoStreamReplayerParams source;  // frame size, data directory and count
  std::string policy_config;         // --cae-policy-config; empty means the use case's defaults
  // The run's progress, for the terminal consumers a use case adds (see above). Set for build();
  // null in validate().
  std::shared_ptr<RunProgress> progress;
};

// What a use case added to the graph.
struct PolicyBranch {
  // The policy-map output that feeds the policy sink and, with --cae encode, the encoder. Must not
  // be null; main.cpp rejects a branch without it.
  const holoscan::Output<holoscan::schema::ImageT>* policy = nullptr;
  // Geometry and configuration of the maps, for the policy sink and its dump.
  PolicyMapDescription description;
  // Tensor outputs (operator name, port name) that must be bound to CUDA device 0.
  std::vector<std::pair<std::string, std::string>> device_outputs;
  // One line describing the use case's configuration, for the startup log.
  std::string summary;
};

class UseCase {
 public:
  virtual ~UseCase() = default;

  // The --use-case value that selects this use case.
  [[nodiscard]] virtual std::string_view name() const = 0;
  // Usage lines for the use case's own options, each ending in a newline; may be empty.
  [[nodiscard]] virtual std::string_view usage() const = 0;
  // Takes option and value if the option is the use case's own; returns false otherwise. Every
  // option takes exactly one value. A repeated option arrives once per occurrence; the last wins.
  virtual bool parse_option(std::string_view option, std::string_view value) = 0;
  // Checks the use case's options and files and loads its policy configuration. Throws
  // std::invalid_argument for anything the user must correct.
  virtual void validate(const UseCaseSettings& settings) = 0;
  // Directories the use case's operators create while the run starts, as (option, path) pairs,
  // known after validate(). main.cpp rejects a --cae-policy-dump directory that is one of them or
  // contains one, because the policy sink creates its dump directory exclusively.
  [[nodiscard]] virtual std::vector<std::pair<std::string, std::string>> created_directories()
      const {
    return {};
  }
  // Adds the operators from the RGB frames to the policy map.
  [[nodiscard]] virtual PolicyBranch build(holoscan::Graph& graph,
                                           const holoscan::Output<holoscan::schema::ImageT>& rgb,
                                           const UseCaseSettings& settings) = 0;
};

[[nodiscard]] std::unique_ptr<UseCase> make_endoscopy_use_case();
[[nodiscard]] std::unique_ptr<UseCase> make_synthetic_use_case();

}  // namespace context_aware_encoding
