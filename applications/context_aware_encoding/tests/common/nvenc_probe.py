# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether NVENC can encode on this machine, probed with the built application.

Loading libnvidia-encode.so.1 is not enough: the library can load on a GPU without an encode
engine, where opening an encode session fails. The probe therefore encodes one synthetic frame
with the application itself. Only the failures that holoscan-multimedia's NVENC backend reports
for a machine without a usable encoder make the encode tests skip; any other failure of the probe
is a defect and fails them, so a broken build or encoder cannot pass as a skip.
"""

import pathlib
import subprocess
import tempfile

# The messages of VideoEncoderOp's NVENC backend (holoscan-multimedia,
# operators/video_encoder_op/detail/nvenc_backend.cpp) when the driver's encode library is
# missing or the GPU opens no encode session.
UNAVAILABLE_MESSAGES = (
    "NVENC: libnvidia-encode is unavailable; this host has no encode engine",
    "NVENC: failed to open an encode session (",
)
PASSED = "cae=encode policies=1 encoded=1 verdict=PASS"
# The probe's stall allowance, and the subprocess timeout well above it, which only a run that
# cannot shut down reaches.
STALL_SECONDS = 30
TIMEOUT_SECONDS = 120


def text_of(output):
    """Captured output as text; TimeoutExpired can carry bytes even in text mode."""
    if output is None:
        return ""
    return output.decode(errors="replace") if isinstance(output, bytes) else output


def unavailable_reason(executable):
    """Encode one synthetic 256x144 frame with the application at executable.

    Returns None when the encode passes, and why NVENC is unavailable when the encoder fails with
    one of UNAVAILABLE_MESSAGES. Raises RuntimeError on any other failure.
    """
    with tempfile.TemporaryDirectory(prefix="cae-nvenc-probe-") as tmp:
        command = [
            str(executable),
            "--timeout-seconds", str(STALL_SECONDS),
            "--use-case", "synthetic", "--synthetic", "true", "--count", "1",
            "--width", "256", "--height", "144", "--period-ms", "5",
            "--cae", "encode", "--cae-output", str(pathlib.Path(tmp) / "probe.hevc"),
        ]  # fmt: skip
        try:
            result = subprocess.run(
                command, text=True, capture_output=True, timeout=TIMEOUT_SECONDS, check=False
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"NVENC probe {command} did not finish in {TIMEOUT_SECONDS} s\n"
                f"stdout:\n{text_of(error.stdout)}\nstderr:\n{text_of(error.stderr)}"
            ) from error
    log = result.stdout + result.stderr
    if result.returncode == 0 and PASSED in result.stdout:
        return None
    # The SDK's diagnostic formatter wraps long messages at spaces, so compare with whitespace
    # collapsed.
    collapsed = " ".join(log.split())
    for message in UNAVAILABLE_MESSAGES:
        if message in collapsed:
            return f"no usable NVENC encoder ({message.removesuffix(' (')})"
    raise RuntimeError(
        f"NVENC probe failed with exit status {result.returncode} for a reason other than an "
        f"unavailable encoder: {command}\n{log}"
    )
