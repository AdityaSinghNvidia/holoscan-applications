# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Integration tests for the endoscopy sample-data preparation utility."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest import mock

APP_DIR = Path(__file__).resolve().parents[2]
SCRIPT = APP_DIR / "use_cases" / "endoscopy" / "prepare_data.py"
FRAME_BYTES = 854 * 480 * 3


def load_prepare_data():
    """Import prepare_data.py as a module, without writing bytecode next to it."""
    spec = importlib.util.spec_from_file_location("cae_prepare_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = write_bytecode
    return module


prepare_data = load_prepare_data()

# The fake FFmpeg is a Python script run through its #! line, which only POSIX systems honour.
needs_fake_ffmpeg = unittest.skipUnless(os.name == "posix", "the fake FFmpeg needs POSIX")
# Creating symlinks needs a privilege on Windows.
needs_symlinks = unittest.skipUnless(os.name == "posix", "creating symlinks needs POSIX")


class FakeResponse(io.BytesIO):
    """What urlopen() returns: a readable context manager with headers."""

    def __init__(self, data: bytes, content_length: int | None = None) -> None:
        super().__init__(data)
        self.headers = {} if content_length is None else {"Content-Length": str(content_length)}


class UnreadableResponse(FakeResponse):
    """A response whose body must not be read."""

    def read(self, *_: object) -> bytes:
        raise AssertionError("the body was read")


class PrepareDataTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        self._write_fake_ffmpeg()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _write_fake_ffmpeg(
        self,
        *,
        fail: bool = False,
        filters: tuple[str, ...] = ("format", "scale"),
        decoders: tuple[str, ...] = ("h264", "hevc"),
        directory: Path | None = None,
        log: Path | None = None,
        available_frames: int = 3,
        extra_frames: int = 0,
    ) -> Path:
        """Write a fake FFmpeg; with a log, every invocation appends its arguments to it.

        A conversion writes the source's available frames, at most -frames:v of them when that is
        given, plus extra_frames to simulate an FFmpeg that ignores the limit.
        """
        fake_ffmpeg = (directory or self.bin_dir) / "ffmpeg"
        record = ""
        if log is not None:
            record = f'with open({str(log)!r}, "a") as log: log.write(" ".join(args) + "\\n")'
        body = f"""\
            #!{sys.executable}
            import pathlib
            import sys

            args = sys.argv[1:]
            {record}
            if "-decoders" in args:
                print("Decoders:")
                print(" V..... = Video")
                print(" ------")
                for name in {decoders!r}:
                    print(f" V....D {{name:<20}} Fixture decoder (codec h264)")
                raise SystemExit(0)
            if "-filters" in args:
                print("Filters:")
                print("  T.. = Timeline support")
                for name in {filters!r}:
                    print(f" .. {{name:<17}} V->V       Fixture filter.")
                raise SystemExit(0)
            if {fail!r}:
                print("fixture conversion failed", file=sys.stderr)
                raise SystemExit(9)
            required_pairs = (("-pix_fmt", "rgb24"), ("-f", "rawvideo"))
            for option, value in required_pairs:
                if option not in args or args[args.index(option) + 1] != value:
                    raise SystemExit(8)
            if "-vf" not in args or args[args.index("-vf") + 1] != "scale=854:480":
                raise SystemExit(8)
            frames = {available_frames!r}
            if "-frames:v" in args:
                frames = min(frames, int(args[args.index("-frames:v") + 1]))
            frames += {extra_frames!r}
            pathlib.Path(args[-1]).write_bytes(b"R" * ({FRAME_BYTES} * frames))
            """
        fake_ffmpeg.write_text(textwrap.dedent(body), encoding="utf-8")
        fake_ffmpeg.chmod(fake_ffmpeg.stat().st_mode | stat.S_IXUSR)
        return fake_ffmpeg

    def _write_archive(
        self,
        *,
        members: list[tuple[str, bytes]] | None = None,
        name: str = "sample.zip",
    ) -> Path:
        archive = self.root / name
        if members is None:
            members = [
                ("nested/model/tool_loc_convlstm.onnx", b"onnx fixture"),
                ("nested/video/surgical_video.264", b"h264 fixture"),
            ]
        with zipfile.ZipFile(archive, "w") as bundle:
            for member_name, content in members:
                bundle.writestr(member_name, content)
        return archive

    def _run(self, *arguments: object) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        environment["PATH"] = os.pathsep.join((str(self.bin_dir), environment.get("PATH", "")))
        return subprocess.run(
            [sys.executable, str(SCRIPT), *(str(argument) for argument in arguments)],
            cwd=APP_DIR,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    def _archive_bytes(self) -> bytes:
        return self._write_archive(name="download.zip").read_bytes()

    def _main(self, *arguments: object) -> tuple[int, str, str]:
        """Run main() in this process; returns (status, stdout, stderr)."""
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = prepare_data.main([str(argument) for argument in arguments])
        return status, stdout.getvalue(), stderr.getvalue()

    def _download_error(self, response: object, **patches: int) -> str:
        """The PreparationError message of download_archive() with urlopen() mocked."""
        destination = self.root / "download.zip"
        with contextlib.ExitStack() as stack:
            urlopen = stack.enter_context(mock.patch.object(prepare_data.urllib.request, "urlopen"))
            if isinstance(response, BaseException):
                urlopen.side_effect = response
            else:
                urlopen.return_value = response
            for name, value in patches.items():
                stack.enter_context(mock.patch.object(prepare_data, name, value))
            with self.assertRaises(prepare_data.PreparationError) as raised:
                prepare_data.download_archive(destination)
        return str(raised.exception)

    @needs_fake_ffmpeg
    def test_download_matching_the_pinned_sha256_is_prepared(self) -> None:
        archive = self._archive_bytes()
        output = self.root / "prepared"
        fake_ffmpeg = self.bin_dir / "ffmpeg"

        with (
            mock.patch.object(
                prepare_data.urllib.request, "urlopen", return_value=FakeResponse(archive)
            ) as urlopen,
            mock.patch.object(prepare_data, "ARCHIVE_SHA256", hashlib.sha256(archive).hexdigest()),
        ):
            status, _, stderr = self._main(
                "--output", output, "--frames", 1, "--ffmpeg", fake_ffmpeg
            )

        self.assertEqual(status, 0, stderr)
        urlopen.assert_called_once_with(
            prepare_data.RESOURCE_URL, timeout=prepare_data.DOWNLOAD_TIMEOUT_SECONDS
        )
        self.assertEqual((output / "tool_loc_convlstm.onnx").read_bytes(), b"onnx fixture")
        self.assertEqual((output / "surgical_video.rgb").stat().st_size, FRAME_BYTES)
        self.assertEqual(sorted(path.name for path in output.iterdir()),
                         ["surgical_video.rgb", "tool_loc_convlstm.onnx"])  # fmt: skip

    @needs_fake_ffmpeg
    def test_download_not_matching_the_pinned_sha256_is_rejected(self) -> None:
        archive = self._archive_bytes()
        output = self.root / "prepared"
        fake_ffmpeg = self.bin_dir / "ffmpeg"

        # The real pinned digest: the fixture archive cannot match it.
        with mock.patch.object(
            prepare_data.urllib.request, "urlopen", return_value=FakeResponse(archive)
        ):
            status, _, stderr = self._main(
                "--output", output, "--frames", 1, "--ffmpeg", fake_ffmpeg
            )

        self.assertEqual(status, 1)
        self.assertIn(
            "error: the downloaded NGC sample archive does not match the pinned SHA-256 "
            f"(expected {prepare_data.ARCHIVE_SHA256}, got {hashlib.sha256(archive).hexdigest()})",
            stderr,
        )
        # Nothing was extracted or installed, and the staging directory is gone.
        self.assertEqual(list(output.iterdir()), [])

    @needs_fake_ffmpeg
    def test_archive_option_is_not_checked_against_the_pinned_sha256(self) -> None:
        archive = self._write_archive()
        output = self.root / "prepared"

        with mock.patch.object(prepare_data.urllib.request, "urlopen") as urlopen:
            status, _, stderr = self._main(
                "--archive", archive, "--output", output, "--frames", 1,
                "--ffmpeg", self.bin_dir / "ffmpeg",
            )  # fmt: skip

        self.assertEqual(status, 0, stderr)
        urlopen.assert_not_called()
        self.assertEqual((output / "tool_loc_convlstm.onnx").read_bytes(), b"onnx fixture")

    def test_download_size_is_capped(self) -> None:
        maximum = prepare_data.MAX_ARCHIVE_BYTES
        message = f"the NGC sample archive is larger than {maximum} bytes"
        # Content-Length announces too much: rejected before the body is read.
        self.assertEqual(
            self._download_error(UnreadableResponse(b"", content_length=maximum + 1)), message
        )
        # No Content-Length, and the body exceeds the cap partway through.
        self.assertEqual(
            self._download_error(
                FakeResponse(b"x" * 40), MAX_ARCHIVE_BYTES=16, DOWNLOAD_CHUNK_BYTES=8
            ),
            "the NGC sample archive is larger than 16 bytes",
        )
        # A body of exactly the cap is accepted and then checked against the digest.
        self.assertIn(
            "does not match the pinned SHA-256",
            self._download_error(FakeResponse(b"x" * 16), MAX_ARCHIVE_BYTES=16),
        )

    def test_download_errors_omit_the_url_query(self) -> None:
        signed = "https://cdn.example.com/sample.zip?X-Amz-Signature=secret&X-Amz-Credential=key"
        cases = {
            "url error": (
                urllib.error.URLError(OSError(f"cannot connect to {signed}")),
                "OSError: cannot connect to https://cdn.example.com/sample.zip?<query removed>",
            ),
            "http error": (
                urllib.error.HTTPError(signed, 403, "Forbidden", None, None),
                "HTTP 403 Forbidden",
            ),
            "other error": (
                ConnectionResetError(f"reset while reading {signed} now"),
                (
                    "ConnectionResetError: reset while reading "
                    "https://cdn.example.com/sample.zip?<query removed> now"
                ),
            ),
        }
        for case, (error, description) in cases.items():
            with self.subTest(case=case):
                message = self._download_error(error)
                self.assertEqual(
                    message, f"failed to download the NGC sample archive: {description}"
                )
                self.assertNotIn("secret", message)
                self.assertNotIn("X-Amz-Credential", message)

    def test_failed_install_restores_the_previous_assets(self) -> None:
        output = self.root / "prepared"
        output.mkdir()
        staging = output / ".prepare-data-test"
        staging.mkdir()
        model = output / "tool_loc_convlstm.onnx"
        video = output / "surgical_video.rgb"
        model.write_bytes(b"existing model")
        video.write_bytes(b"E" * FRAME_BYTES)
        staged_model = staging / "tool_loc_convlstm.onnx"
        staged_model.write_bytes(b"new model")
        # The staged video is missing, so installing it fails after the model was installed.
        pairs = [(staged_model, model), (staging / "surgical_video.rgb", video)]

        with self.assertRaises(OSError):
            prepare_data.install_assets(pairs, staging)

        self.assertEqual(model.read_bytes(), b"existing model")
        self.assertEqual(video.read_bytes(), b"E" * FRAME_BYTES)

    def test_an_interruption_rolls_back_the_installation(self) -> None:
        output = self.root / "prepared"
        output.mkdir()
        staging = output / ".prepare-data-test"
        staging.mkdir()
        model = output / "tool_loc_convlstm.onnx"
        video = output / "surgical_video.rgb"
        model.write_bytes(b"existing model")
        video.write_bytes(b"E" * FRAME_BYTES)
        staged_model = staging / "tool_loc_convlstm.onnx"
        staged_video = staging / "surgical_video.rgb"
        staged_model.write_bytes(b"new model")
        staged_video.write_bytes(b"N" * FRAME_BYTES)
        pairs = [(staged_model, model), (staged_video, video)]
        replace = Path.replace

        for moment in ("after the first asset", "between a backup rename and the install"):
            with self.subTest(moment=moment):
                # Ctrl-C once the new model is installed (the 2nd rename), or right after the
                # previous video was moved to staging (the 3rd), before the new video moves.
                stop_at = 2 if moment.startswith("after") else 3
                renames: list[Path] = []

                def interrupting_replace(
                    source: Path, target: Path, calls: list[Path] = renames, stop_at: int = stop_at
                ) -> Path:
                    calls.append(source)
                    result = replace(source, target)
                    if len(calls) == stop_at:
                        raise KeyboardInterrupt
                    return result

                with (
                    mock.patch.object(
                        Path, "replace", autospec=True, side_effect=interrupting_replace
                    ),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    prepare_data.install_assets(pairs, staging)

                self.assertEqual(model.read_bytes(), b"existing model")
                self.assertEqual(video.read_bytes(), b"E" * FRAME_BYTES)
                # Staging holds only the staged video that was never installed (main() removes
                # staging afterwards): no backup or other file is left there.
                self.assertEqual(list(staging.iterdir()), [staged_video])
                # Put the staged assets back for the next moment.
                staged_model.write_bytes(b"new model")
                staged_video.write_bytes(b"N" * FRAME_BYTES)

    def test_failed_install_removes_assets_that_did_not_exist(self) -> None:
        output = self.root / "prepared"
        output.mkdir()
        staging = output / ".prepare-data-test"
        staging.mkdir()
        model = output / "tool_loc_convlstm.onnx"
        video = output / "surgical_video.rgb"
        video.write_bytes(b"E" * FRAME_BYTES)
        staged_model = staging / "tool_loc_convlstm.onnx"
        staged_model.write_bytes(b"new model")
        pairs = [(staged_model, model), (staging / "surgical_video.rgb", video)]

        with self.assertRaises(OSError):
            prepare_data.install_assets(pairs, staging)

        self.assertFalse(model.exists())
        self.assertEqual(video.read_bytes(), b"E" * FRAME_BYTES)

    def test_failed_restore_preserves_the_backup_outside_staging(self) -> None:
        output = self.root / "prepared"
        output.mkdir()
        staging = output / ".prepare-data-test"
        staging.mkdir()
        model = output / "tool_loc_convlstm.onnx"
        video = output / "surgical_video.rgb"
        model.write_bytes(b"existing model")
        video.write_bytes(b"E" * FRAME_BYTES)
        # A stale backup already holds the first preserved name, so the next one is used.
        (output / "tool_loc_convlstm.onnx.backup").write_bytes(b"stale backup")
        staged_model = staging / "tool_loc_convlstm.onnx"
        staged_model.write_bytes(b"new model")
        # The staged video is missing, so installing it fails after the model was installed, and
        # moving the previous model back over the new one fails too.
        pairs = [(staged_model, model), (staging / "surgical_video.rgb", video)]
        backup = staging / "previous-tool_loc_convlstm.onnx"
        replace = Path.replace

        def failing_restore(source: Path, target: Path) -> Path:
            if source == backup and Path(target) == model:
                raise PermissionError(13, "Permission denied", str(target))
            return replace(source, target)

        stderr = io.StringIO()
        with (
            mock.patch.object(Path, "replace", autospec=True, side_effect=failing_restore),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(prepare_data.PreparationError) as raised,
        ):
            prepare_data.install_assets(pairs, staging)

        preserved = output / "tool_loc_convlstm.onnx.backup.1"
        self.assertEqual(preserved.read_bytes(), b"existing model")
        self.assertEqual((output / "tool_loc_convlstm.onnx.backup").read_bytes(), b"stale backup")
        self.assertEqual(model.read_bytes(), b"new model")
        self.assertEqual(video.read_bytes(), b"E" * FRAME_BYTES)
        self.assertEqual(list(staging.iterdir()), [])
        message = str(raised.exception)
        self.assertIn("the previous assets could not be restored", message)
        self.assertIn(f"backups of the previous assets: {preserved}", message)
        self.assertIn(f"error: cannot restore {model}: ", stderr.getvalue())
        self.assertIn(
            f"note: the previous tool_loc_convlstm.onnx is preserved at {preserved}",
            stderr.getvalue(),
        )

    @needs_fake_ffmpeg
    def test_unpreservable_backup_keeps_the_staging_directory(self) -> None:
        archive = self._write_archive()
        output = self.root / "prepared"
        output.mkdir()
        model = output / "tool_loc_convlstm.onnx"
        video = output / "surgical_video.rgb"
        model.write_bytes(b"existing model")
        video.write_bytes(b"E" * FRAME_BYTES)
        replace = Path.replace

        def failing_replace(source: Path, target: Path) -> Path:
            staged = source.parent.name.startswith(".prepare-data-")
            # Installing the new video fails, after the new model was installed; the previous
            # model can then be neither moved back nor moved out of staging.
            if staged and source.name in ("surgical_video.rgb", "previous-tool_loc_convlstm.onnx"):
                raise PermissionError(13, "Permission denied", str(target))
            return replace(source, target)

        with mock.patch.object(Path, "replace", autospec=True, side_effect=failing_replace):
            status, _, stderr = self._main(
                "--archive", archive, "--output", output, "--frames", 1, "--force",
                "--ffmpeg", self.bin_dir / "ffmpeg",
            )  # fmt: skip

        self.assertEqual(status, 1, stderr)
        stagings = list(output.glob(".prepare-data-*"))
        self.assertEqual(len(stagings), 1, stderr)
        backup = stagings[0] / "previous-tool_loc_convlstm.onnx"
        self.assertEqual(backup.read_bytes(), b"existing model")
        self.assertEqual(model.read_bytes(), b"onnx fixture")
        self.assertEqual(video.read_bytes(), b"E" * FRAME_BYTES)
        self.assertIn(f"backups of the previous assets: {backup}", stderr)
        self.assertIn(f"it remains at {backup}, and its directory is kept", stderr)
        self.assertIn(f"note: kept the staging directory {stagings[0]}", stderr)

    @needs_fake_ffmpeg
    def test_a_failed_cleanup_does_not_hide_the_original_error(self) -> None:
        output = self.root / "prepared"
        missing = self.root / "missing.zip"

        def failing_rmtree(path, ignore_errors=False, **kwargs):
            # The staging directory cannot be removed: an error, unless errors are ignored.
            if not ignore_errors:
                raise PermissionError(13, "Permission denied", str(path))

        with mock.patch.object(prepare_data.shutil, "rmtree", side_effect=failing_rmtree):
            status, _, stderr = self._main(
                "--archive", missing, "--output", output, "--frames", 1,
                "--ffmpeg", self.bin_dir / "ffmpeg",
            )  # fmt: skip

        self.assertEqual(status, 1, stderr)
        self.assertIn(f"archive does not exist: {missing}", stderr)
        stagings = list(output.glob(".prepare-data-*"))
        self.assertEqual(len(stagings), 1, stderr)
        self.assertIn(f"note: could not remove the staging directory {stagings[0]}", stderr)

    @needs_fake_ffmpeg
    def test_successful_install_removes_the_staging_directory(self) -> None:
        archive = self._write_archive()
        output = self.root / "prepared"
        output.mkdir()
        (output / "tool_loc_convlstm.onnx").write_bytes(b"existing model")
        (output / "surgical_video.rgb").write_bytes(b"E" * FRAME_BYTES)

        status, _, stderr = self._main(
            "--archive", archive, "--output", output, "--frames", 1, "--force",
            "--ffmpeg", self.bin_dir / "ffmpeg",
        )  # fmt: skip

        self.assertEqual(status, 0, stderr)
        self.assertEqual((output / "tool_loc_convlstm.onnx").read_bytes(), b"onnx fixture")
        self.assertEqual(list(output.glob(".prepare-data-*")), [])

    @needs_fake_ffmpeg
    def test_a_failed_cleanup_after_success_still_succeeds(self) -> None:
        archive = self._write_archive()
        output = self.root / "prepared"

        def failing_rmtree(path, ignore_errors=False, **kwargs):
            # The staging directory cannot be removed: an error, unless errors are ignored.
            if not ignore_errors:
                raise PermissionError(13, "Permission denied", str(path))

        with mock.patch.object(prepare_data.shutil, "rmtree", side_effect=failing_rmtree):
            status, stdout, stderr = self._main(
                "--archive", archive, "--output", output, "--frames", 1,
                "--ffmpeg", self.bin_dir / "ffmpeg",
            )  # fmt: skip

        self.assertEqual(status, 0, stderr)
        self.assertEqual((output / "tool_loc_convlstm.onnx").read_bytes(), b"onnx fixture")
        self.assertIn("Prepared ", stdout)
        stagings = list(output.glob(".prepare-data-*"))
        self.assertEqual(len(stagings), 1, stderr)
        self.assertIn(f"note: could not remove the staging directory {stagings[0]}", stderr)

    def test_notes_a_kept_video_with_another_frame_count(self) -> None:
        output = self.root / "prepared"
        output.mkdir()
        (output / "tool_loc_convlstm.onnx").write_bytes(b"existing model")
        video = output / "surgical_video.rgb"
        video.write_bytes(b"E" * (2 * FRAME_BYTES))
        missing = self.root / "missing.zip"
        cases = {
            "default": ((), "--frames 300"),
            "other count": (("--frames", 1), "--frames 1"),
            "every frame": (("--frames", 0), "every frame (--frames 0)"),
        }
        for case, (frames, requested) in cases.items():
            with self.subTest(case=case):
                result = self._run("--archive", missing, "--output", output, *frames)

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    f"note: kept the existing {video} with 2 frames although {requested} was "
                    "requested; pass --force to convert the video again",
                    result.stdout,
                )
                self.assertEqual(video.read_bytes(), b"E" * (2 * FRAME_BYTES))

        result = self._run("--archive", missing, "--output", output, "--frames", 2)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("note:", result.stdout)

    @needs_fake_ffmpeg
    def test_notes_a_kept_video_when_only_the_model_is_prepared(self) -> None:
        archive = self._write_archive()
        output = self.root / "prepared"
        output.mkdir()
        video = output / "surgical_video.rgb"
        video.write_bytes(b"E" * (2 * FRAME_BYTES))

        result = self._run("--archive", archive, "--output", output, "--frames", 1)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((output / "tool_loc_convlstm.onnx").read_bytes(), b"onnx fixture")
        self.assertEqual(video.read_bytes(), b"E" * (2 * FRAME_BYTES))
        self.assertIn(
            f"note: kept the existing {video} with 2 frames although --frames 1 was requested",
            result.stdout,
        )

    @needs_fake_ffmpeg
    def test_model_only_preparation_does_not_run_ffmpeg(self) -> None:
        archive = self._write_archive()
        output = self.root / "prepared"
        output.mkdir()
        model = output / "tool_loc_convlstm.onnx"
        video = output / "surgical_video.rgb"
        video.write_bytes(b"E" * (2 * FRAME_BYTES))
        log = self.root / "ffmpeg.log"
        self._write_fake_ffmpeg(log=log)

        # The kept video needs no conversion, so an absent --ffmpeg is never looked up...
        status, stdout, stderr = self._main(
            "--archive", archive, "--output", output, "--frames", 1,
            "--ffmpeg", self.root / "absent" / "ffmpeg",
        )  # fmt: skip
        self.assertEqual(status, 0, stderr)
        self.assertEqual(model.read_bytes(), b"onnx fixture")
        self.assertEqual(video.read_bytes(), b"E" * (2 * FRAME_BYTES))
        self.assertIn(f"note: kept the existing {video} with 2 frames", stdout)

        # ...and the FFmpeg in PATH is never run, not even for its listings.
        model.unlink()
        result = self._run("--archive", archive, "--output", output, "--frames", 1)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(model.read_bytes(), b"onnx fixture")
        self.assertEqual(video.read_bytes(), b"E" * (2 * FRAME_BYTES))
        self.assertFalse(log.exists(), "FFmpeg ran although the video was kept")

        # The same FFmpeg runs, and is logged, once the video is converted.
        result = self._run("--archive", archive, "--output", output, "--frames", 1, "--force")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(video.stat().st_size, FRAME_BYTES)
        self.assertIn("-pix_fmt rgb24", log.read_text())

    @needs_symlinks
    def test_a_dangling_symlink_is_an_existing_asset(self) -> None:
        archive = self._write_archive()
        for name in ("tool_loc_convlstm.onnx", "surgical_video.rgb"):
            with self.subTest(asset=name):
                output = self.root / f"prepared-{name}"
                output.mkdir()
                (output / "tool_loc_convlstm.onnx").write_bytes(b"existing model")
                (output / "surgical_video.rgb").write_bytes(b"E" * FRAME_BYTES)
                link = output / name
                link.unlink()
                target = self.root / f"missing-{name}"
                link.symlink_to(target)

                # Without --force the dangling link is an invalid existing asset, kept and named.
                result = self._run("--archive", archive, "--output", output, "--frames", 1)

                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(
                    f"error: refusing to replace invalid existing assets without --force: {link}\n",
                    result.stderr,
                )
                self.assertTrue(link.is_symlink())
                self.assertEqual(link.readlink(), target)
                self.assertFalse(target.exists())
                self.assertEqual(list(output.glob(".prepare-data-*")), [])

    @needs_fake_ffmpeg
    def test_prepares_model_and_one_tightly_packed_rgb_frame_from_nested_members(
        self,
    ) -> None:
        archive = self._write_archive()
        output = self.root / "prepared"

        result = self._run("--archive", archive, "--output", output, "--frames", 1)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((output / "tool_loc_convlstm.onnx").read_bytes(), b"onnx fixture")
        rgb = (output / "surgical_video.rgb").read_bytes()
        self.assertEqual(len(rgb), FRAME_BYTES)
        self.assertEqual(rgb[:1], b"R")

    @needs_fake_ffmpeg
    def test_conversion_requests_and_enforces_the_frame_limit(self) -> None:
        archive = self._write_archive()
        default = f"-frames:v {prepare_data.DEFAULT_FRAMES}"
        # (--frames arguments, frames the source has, limit FFmpeg must be given, frames written)
        cases = {
            "default limit": ((), 2, default, 2),
            "smaller limit": (("--frames", 2), 5, "-frames:v 2", 2),
            "every frame": (("--frames", 0), 5, None, 5),
        }
        for case, (frames, available, limit, expected) in cases.items():
            with self.subTest(case=case):
                output = self.root / f"prepared-{case}"
                log = self.root / f"ffmpeg-{case}.log"
                self._write_fake_ffmpeg(log=log, available_frames=available)
                result = self._run("--archive", archive, "--output", output, *frames)
                self.assertEqual(result.returncode, 0, result.stderr)
                conversion = [line for line in log.read_text().splitlines() if "-i" in line.split()]
                self.assertEqual(len(conversion), 1, conversion)
                if limit is None:
                    self.assertNotIn("-frames:v", conversion[0])
                else:
                    self.assertIn(limit, conversion[0])
                video = output / "surgical_video.rgb"
                self.assertEqual(video.stat().st_size, expected * FRAME_BYTES)

        # An FFmpeg that writes more frames than requested fails the run; nothing is installed.
        output = self.root / "prepared-overproduced"
        self._write_fake_ffmpeg(available_frames=5, extra_frames=1)
        result = self._run("--archive", archive, "--output", output, "--frames", 2)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("ffmpeg produced more frames than requested", result.stderr)
        self.assertFalse((output / "surgical_video.rgb").exists())
        self.assertFalse((output / "tool_loc_convlstm.onnx").exists())
        self.assertEqual(list(output.glob(".prepare-data-*")), [])

    def test_rejects_negative_frame_limit_before_preparing_data(self) -> None:
        output = self.root / "prepared"

        result = self._run(
            "--archive", self.root / "missing.zip", "--output", output, "--frames", -1
        )

        self.assertEqual(result.returncode, 2)
        self.assertIn("non-negative", result.stderr)
        self.assertFalse(output.exists())

    @needs_fake_ffmpeg
    def test_rejects_missing_duplicate_and_unsafe_required_members(self) -> None:
        cases = {
            "missing": (
                [("data/tool_loc_convlstm.onnx", b"model")],
                "error: archive is missing surgical_video.264\n",
            ),
            "duplicate": (
                [
                    ("a/tool_loc_convlstm.onnx", b"model one"),
                    ("b/tool_loc_convlstm.onnx", b"model two"),
                    ("data/surgical_video.264", b"video"),
                ],
                "error: archive contains duplicate tool_loc_convlstm.onnx members\n",
            ),
            "unsafe": (
                [
                    ("../tool_loc_convlstm.onnx", b"model"),
                    ("data/surgical_video.264", b"video"),
                ],
                "error: unsafe archive member path: ../tool_loc_convlstm.onnx\n",
            ),
        }
        for case, (members, message) in cases.items():
            with self.subTest(case=case):
                archive = self._write_archive(members=members, name=f"{case}.zip")
                output = self.root / case

                result = self._run("--archive", archive, "--output", output, "--frames", 1)

                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(message, result.stderr)
                self.assertFalse((output / "tool_loc_convlstm.onnx").exists())
                self.assertFalse((output / "surgical_video.rgb").exists())

    def test_existing_valid_assets_are_left_unchanged_without_force(self) -> None:
        output = self.root / "prepared"
        output.mkdir()
        model = output / "tool_loc_convlstm.onnx"
        video = output / "surgical_video.rgb"
        model.write_bytes(b"existing model")
        video.write_bytes(b"E" * FRAME_BYTES)

        result = self._run("--archive", self.root / "missing.zip", "--output", output)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(model.read_bytes(), b"existing model")
        self.assertEqual(video.read_bytes()[:1], b"E")
        # The kept one-frame video differs from the default request, which the run notes.
        self.assertIn(
            f"note: kept the existing {video} with 1 frames although "
            f"--frames {prepare_data.DEFAULT_FRAMES} was requested; pass --force to convert the "
            "video again",
            result.stdout,
        )

    @needs_fake_ffmpeg
    def test_failed_forced_conversion_preserves_previous_valid_assets(self) -> None:
        archive = self._write_archive()
        output = self.root / "prepared"
        output.mkdir()
        model = output / "tool_loc_convlstm.onnx"
        video = output / "surgical_video.rgb"
        model.write_bytes(b"existing model")
        video.write_bytes(b"E" * FRAME_BYTES)
        self._write_fake_ffmpeg(fail=True)

        result = self._run("--archive", archive, "--output", output, "--frames", 1, "--force")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ffmpeg", result.stderr)
        self.assertEqual(model.read_bytes(), b"existing model")
        self.assertEqual(video.read_bytes()[:1], b"E")

    @needs_fake_ffmpeg
    def test_rejects_ffmpeg_without_scale_filter_before_preparing_data(self) -> None:
        archive = self._write_archive()
        output = self.root / "prepared"
        self._write_fake_ffmpeg(filters=("format", "scale_cuda", "nvbufsurftransform"))

        result = self._run("--archive", archive, "--output", output, "--frames", 1)

        self.assertEqual(result.returncode, 1)
        self.assertIn("does not have the 'scale' filter", result.stderr)
        self.assertIn("--ffmpeg", result.stderr)
        self.assertFalse(output.exists())

    @needs_fake_ffmpeg
    def test_rejects_ffmpeg_without_native_h264_decoder_before_preparing_data(self) -> None:
        archive = self._write_archive()
        output = self.root / "prepared"
        self._write_fake_ffmpeg(decoders=("h264_cuvid", "h264_nvv4l2dec"))

        result = self._run("--archive", archive, "--output", output, "--frames", 1)

        self.assertEqual(result.returncode, 1)
        self.assertIn("does not have the 'h264' decoder.", result.stderr)
        self.assertNotIn("filter", result.stderr.split(". Install")[0])
        self.assertFalse(output.exists())

    @needs_fake_ffmpeg
    def test_reports_missing_decoder_and_filter_together(self) -> None:
        archive = self._write_archive()
        output = self.root / "prepared"
        self._write_fake_ffmpeg(decoders=("h264_cuvid",), filters=("format",))

        result = self._run("--archive", archive, "--output", output, "--frames", 1)

        self.assertEqual(result.returncode, 1)
        self.assertIn("the 'h264' decoder and the 'scale' filter", result.stderr)
        self.assertFalse(output.exists())

    @needs_fake_ffmpeg
    def test_ffmpeg_option_selects_an_executable_outside_path(self) -> None:
        archive = self._write_archive()
        output = self.root / "prepared"
        self._write_fake_ffmpeg(filters=("format",))
        other = self.root / "other"
        other.mkdir()
        selected = self._write_fake_ffmpeg(directory=other)

        result = self._run(
            "--archive", archive, "--output", output, "--frames", 1, "--ffmpeg", selected
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((output / "surgical_video.rgb").stat().st_size, FRAME_BYTES)

        result = self._run(
            "--archive", archive, "--output", self.root / "missing", "--ffmpeg", other / "absent"
        )

        self.assertEqual(result.returncode, 1)
        self.assertIn("was not found", result.stderr)


if __name__ == "__main__":
    unittest.main()
