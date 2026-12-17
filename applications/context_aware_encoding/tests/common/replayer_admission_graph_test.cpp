// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Runs VideoStreamReplayerOp in compiled graphs with a 1 ms period, much faster than its slowest
// consumer, as with a short --period-ms. The replayer's synthetic frames go through 2-deep
// lossless connections to two consumers, one of which takes 15 ms per frame. The fan-out gives
// each consumer its own execution lane (the compiler splits every leg of a fan-out), as the
// application's replayer feeds its use case and its encoder.
//   - bounded: the slow consumer counts each frame as complete in RunProgress::policies, and the
//     other consumer, an observer, only records what it receives. The replayer is given the
//     RunProgress and at most 2 frames in flight. The run completes on the slow consumer's
//     request with no error diagnostic; the slow consumer receives every frame once, in order
//     (publication sequence 1..N, the frame index the synthetic pattern carries, strictly
//     increasing capture times), and never sees more than 2 frames in flight.
//   - unbounded: the same graph without the RunProgress. Every tick publishes, the slow
//     consumer's connection fills, and the replayer's blocking publication fails once the
//     SDK's blocking budget (5 ms) runs out, failing the run with kBackpressured. This case
//     proves that the bounded case exercises the problem the bound solves; it needs the
//     replayer and the slow consumer on different execution lanes, which the test checks.
//   - auxiliary counted: a fast consumer counts RunProgress::policies, as the policy sink does,
//     and the slow consumer counts RunProgress::auxiliary, as the endoscopy use case's
//     tool-coordinate sink does, with RunProgress::count_auxiliary set. The bound then follows
//     the slow consumer: the run completes as in the bounded case, and both consumers receive
//     every frame in order.
//   - auxiliary not counted: the same graph without count_auxiliary, so the bound covers only the
//     fast consumer. The slow consumer's connection fills and the run fails with kBackpressured,
//     as in the unbounded case: an uncounted terminal consumer is not covered by the bound.
// Each run ends by itself, by the completion request or by the failure.

#include <cuda_runtime_api.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "common/run_progress.hpp"
#include "common/video_source/video_stream_replayer.hpp"

namespace endo = context_aware_encoding;

namespace {

constexpr std::uint32_t kWidth = 16U;
constexpr std::uint32_t kHeight = 8U;
constexpr std::uint32_t kFrames = 40U;
constexpr std::uint32_t kPeriodMs = 1U;
// The slow consumer's time per frame: three times the SDK's 5 ms blocking budget, so an
// unbounded replayer cannot wait it out.
constexpr std::uint32_t kSlowMs = 15U;
// The application's bound (kMaxFramesInFlight in main.cpp) and the depth of every connection.
constexpr std::uint32_t kMaxInFlight = 2U;
// Longest wait for a run that should end by itself; reaching it is a failure.
constexpr auto kRunDeadline = std::chrono::seconds{60};
constexpr const char* kReplayerName = "replayer";

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

/// What a consumer received, read by the test after the run has ended.
struct Received {
  std::mutex mutex;
  std::vector<std::uint64_t> sequences;  // publication sequence of each frame
  std::vector<std::uint32_t> indexes;    // 0-based frame index in the frame's first 4 bytes
  std::vector<std::int64_t> capture_ns;  // capture time of each frame
  std::uint32_t max_in_flight = 0U;      // largest RunProgress::frames_in_flight() seen
};

/// The RunProgress count a consumer adds each frame to once it has handled it.
enum class Counts { kNothing, kPolicies, kAuxiliary };

/// Records every frame it receives and sleeps delay_ms per frame. With a RunProgress, it also
/// records the frames in flight and then counts the frame in the count it is given, requesting
/// completion once every counted consumer has handled every frame.
class RecordingConsumerOp final : public holoscan::Operator<> {
 public:
  RecordingConsumerOp(std::shared_ptr<Received> received, std::uint32_t delay_ms,
                      std::shared_ptr<endo::RunProgress> progress, Counts counts)
      : received_(std::move(received)),
        delay_ms_(delay_ms),
        progress_(std::move(progress)),
        counts_(counts) {}

  holoscan::Input<holoscan::schema::ImageT> frame;

  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(frame, "frame")
        .queue_depth(kMaxInFlight)
        .expects_tensor(holoscan::TensorInputSpec{.representation = endo::kRgbU8Frame});
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{frame});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    auto view = frame.selected_sample();
    if (!view) return holoscan::make_unexpected(std::move(view).error());
    const auto& sample = view->sample();
    const holoscan::schema::ImageT& image = sample.data;
    if (!image.data || image.data->data() == nullptr ||
        static_cast<std::size_t>(image.data->nbytes()) < 4U) {
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kInvalidArgument, "frame without data"});
    }
    if (auto ready = image.data->synchronize_for_host(); !ready) {
      return holoscan::make_unexpected(std::move(ready).error());
    }
    const auto* bytes = static_cast<const std::uint8_t*>(image.data->data());
    const std::uint32_t index = std::uint32_t{bytes[0]} | (std::uint32_t{bytes[1]} << 8U) |
                                (std::uint32_t{bytes[2]} << 16U) | (std::uint32_t{bytes[3]} << 24U);
    {
      const std::scoped_lock lock{received_->mutex};
      received_->sequences.push_back(sample.metadata.sequence);
      received_->indexes.push_back(index);
      received_->capture_ns.push_back(sample.metadata.capture_time().timestamp_ns);
      if (progress_) {
        // This frame is in flight until it is counted below.
        const std::uint32_t in_flight = progress_->frames_in_flight();
        if (in_flight > received_->max_in_flight) received_->max_in_flight = in_flight;
      }
    }
    if (delay_ms_ > 0U) std::this_thread::sleep_for(std::chrono::milliseconds{delay_ms_});
    if (!progress_ || counts_ == Counts::kNothing) return {};
    if (counts_ == Counts::kPolicies) {
      progress_->policies.fetch_add(1U);
    } else {
      progress_->auxiliary.fetch_add(1U);
    }
    progress_->finish_if_ready(context);
    return {};
  }

 private:
  std::shared_ptr<Received> received_;
  std::uint32_t delay_ms_;
  std::shared_ptr<endo::RunProgress> progress_;
  Counts counts_;
};

/// Every received frame is the next one: sequence i + 1, frame index i, later capture time.
void require_in_order(Received& received, const std::string& where) {
  const std::scoped_lock lock{received.mutex};
  for (std::size_t i = 0; i < received.sequences.size(); ++i) {
    const std::string frame = where + "frame " + std::to_string(i + 1U);
    require(received.sequences[i] == i + 1U,
            frame + " arrived with sequence " + std::to_string(received.sequences[i]));
    require(received.indexes[i] == i,
            frame + " carries frame index " + std::to_string(received.indexes[i]));
    require(i == 0U || received.capture_ns[i] > received.capture_ns[i - 1U],
            frame + " has a capture time no later than the previous frame's");
  }
}

/// The replayer under test: with progress, bounded to kMaxInFlight frames in flight; without,
/// unbounded, as a replayer constructed without arguments.
holoscan::OperatorHandle<endo::VideoStreamReplayerOp> add_replayer(
    holoscan::Graph& graph, const std::shared_ptr<endo::RunProgress>& progress) {
  if (progress) {
    return graph.op<endo::VideoStreamReplayerOp>(kReplayerName, progress, kMaxInFlight);
  }
  return graph.op<endo::VideoStreamReplayerOp>(kReplayerName);
}

struct Case {
  const char* name;
  bool bounded;          // the replayer is given the RunProgress and kMaxInFlight
  bool auxiliary;        // the slow consumer counts auxiliary and the other one policies;
                         // otherwise the slow consumer counts policies and the other observes
  bool count_auxiliary;  // RunProgress::count_auxiliary
  bool completes;        // the expected outcome; otherwise a kBackpressured failure
};

// name, bounded, auxiliary, count_auxiliary, completes
constexpr auto kCases = std::to_array<Case>({
    {"bounded", true, false, false, true},
    {"unbounded", false, false, false, false},
    {"auxiliary counted", true, true, true, true},
    {"auxiliary not counted", true, true, false, false},
});

void run_case(const Case& test) {
  const std::string where = std::string(test.name) + ": ";
  auto progress = std::make_shared<endo::RunProgress>();
  progress->expected = kFrames;
  progress->count_auxiliary = test.count_auxiliary;
  auto slow_received = std::make_shared<Received>();
  auto other_received = std::make_shared<Received>();

  holoscan::Graph graph{"replayer-admission-test"};
  auto source = add_replayer(graph, test.bounded ? progress : nullptr);
  endo::VideoStreamReplayerParams replay;
  replay.width = kWidth;
  replay.height = kHeight;
  replay.count = kFrames;
  replay.period_ms = kPeriodMs;
  replay.synthetic = true;
  source.set_params(replay);
  const Counts slow_counts = test.auxiliary ? Counts::kAuxiliary : Counts::kPolicies;
  auto slow =
      graph.op<RecordingConsumerOp>("slow_consumer", slow_received, kSlowMs, progress, slow_counts);
  // The other consumer: a fast one that counts policies, or an observer.
  const char* other_name = test.auxiliary ? "fast_consumer" : "observer";
  auto other_progress = test.auxiliary ? progress : std::shared_ptr<endo::RunProgress>{};
  const Counts other_counts = test.auxiliary ? Counts::kPolicies : Counts::kNothing;
  auto other =
      graph.op<RecordingConsumerOp>(other_name, other_received, 0U, other_progress, other_counts);
  const holoscan::ConnectionOptions lossless{.queue_policy = holoscan::QueuePolicy::kBlocking,
                                             .queue_depth = kMaxInFlight};
  graph.add_flow(source->output, slow->frame, lossless);
  graph.add_flow(source->output, other->frame, lossless);
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

  const auto plan = holoscan::compile(graph, holoscan::CompileOptions{});
  if (!plan.ok()) {
    std::cerr << holoscan::format_diagnostics(plan.diagnostics(), plan.graph()) << '\n';
    throw std::runtime_error(where + "the graph did not compile");
  }
  const auto partitions = plan.partitions();
  const std::uint32_t source_lane = partitions.of(source).execution_lane();
  const std::uint32_t slow_lane = partitions.of(slow).execution_lane();
  // Without separate lanes the slow consumer would hold up the replayer itself and its
  // connection would never fill, so a failing case could not show the failure.
  require(test.completes || source_lane != slow_lane,
          where + "the replayer and the slow consumer share lane " + std::to_string(slow_lane));

  auto session = holoscan::run_async(plan);
  const bool ended = session.wait_for(kRunDeadline);
  if (!ended) session.request_stop();
  session.wait();
  const auto diagnostics = session.diagnostics();
  if (!diagnostics.empty()) {
    std::cerr << where << "run diagnostics:\n"
              << holoscan::format_diagnostics(diagnostics, plan.graph()) << '\n';
  }
  require(ended, where + "the run did not end by itself");
  require_in_order(*slow_received, where + "slow consumer: ");
  require_in_order(*other_received, where + "other consumer: ");

  if (test.completes) {
    for (const auto& diagnostic : diagnostics) {
      require(diagnostic.severity != holoscan::DiagnosticSeverity::kError,
              where + "the run reported an error diagnostic: " + diagnostic.token);
    }
    require(session.termination() == holoscan::RunTermination::kRequestedCompleted,
            where + "the run must end by a consumer's completion request");
    const std::size_t received = slow_received->sequences.size();
    require(received == kFrames,
            where + "the slow consumer received " + std::to_string(received) + " frames");
    if (test.auxiliary) {
      // Completion waits for both counted consumers, so the fast one has every frame too.
      const std::size_t fast = other_received->sequences.size();
      require(fast == kFrames,
              where + "the fast consumer received " + std::to_string(fast) + " frames");
    }
    const std::uint32_t published = progress->emitted.load();
    require(published == kFrames,
            where + "the replayer published " + std::to_string(published) + " frames");
    const std::uint32_t most = slow_received->max_in_flight;
    require(most <= kMaxInFlight,
            where + "the slow consumer saw " + std::to_string(most) + " frames in flight");
  } else {
    require(session.termination() == holoscan::RunTermination::kFailed,
            where + "the run must fail on back-pressure");
    bool backpressured = false;
    for (const auto& diagnostic : diagnostics) {
      const bool error = diagnostic.severity == holoscan::DiagnosticSeverity::kError;
      if (!error || !diagnostic.detail) continue;
      const holoscan::DiagnosticDetail& detail = *diagnostic.detail;
      const bool pressure = detail.error.code == holoscan::ErrorCode::kBackpressured;
      if (pressure && detail.operator_path == kReplayerName) backpressured = true;
    }
    require(backpressured, where + "no error diagnostic of the replayer with kBackpressured");
    require(slow_received->sequences.size() < kFrames,
            where + "the slow consumer received every frame although the run failed");
  }
  std::cout << "passed: " << where << slow_received->sequences.size() << " frames in order\n";
}

}  // namespace

int main() try {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cout << "no CUDA device; skipped\n";
    return 77;  // CTest SKIP_RETURN_CODE
  }
  for (const Case& test : kCases) run_case(test);
  std::cout << "VideoStreamReplayerOp admission graph tests passed\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << "FAIL: " << error.what() << '\n';
  return 1;
}
