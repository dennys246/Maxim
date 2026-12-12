from __future__ import annotations
import logging
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
import wave
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import Any, Optional
import numpy as np
from maxim.utils.audio import resample_audio, run_in_own_process_group, to_int16
from maxim.utils.cancellation import register_stop_event, unregister_stop_event
from maxim.utils.data_management import CLIInputLogger, TrainingSampleLogger, build_home
from maxim.utils.logging import configure_logging, log_swallowed_exception, warn, warn_unless_refusal
from maxim.data.camera.display import prepare_display, show_photo
from maxim.inference.observation import display_detections, passive_observation
from maxim.inference.transcribe_audio import load_whisper_config, watch_and_transcribe
from maxim.exceptions import DeviceConnectRefused
from maxim.utils.optional_deps import OptionalDependencyError, optional_dependency_installed
from maxim.utils.gpu_compat import detect_blackwell
from maxim.embodied_runtime.workers import MotorQueue, QueuedMotion, run_motion
from maxim.hardware.controller import MotionOutcome, MotionTicket, RobotController

# act() waits this long for one move to complete: the controller's lock wait
# (25 s) plus a long split move. Past it the move is cancelled if it has not started.
_ACT_MOVE_WAIT_S = 60.0

_gpu_state = detect_blackwell()
_original_cuda_devices = _gpu_state.original_cuda_devices


class MediaLoopMixin:
    """Mixin providing the live media capture/playback loop and related helpers."""

    log: logging.Logger  # set by the host (Selfy.__init__)
    sleeping: bool  # the robot's sleep state; the host and the loop both write it
    _robot: Optional[RobotController]  # set by the host (Selfy.__init__); None without a robot
    # #1806 §4.5: the refusal that ended this run (ConnectionMixin._end_run_on_refusal sets it; the same declaration)
    _run_refusal: DeviceConnectRefused | None = None

    def live(
        self,
        home_dir: Optional[str] = None,
        *,
        epochs: int | None = None,
        parallel: bool = True,
        vision: bool = True,
        motor: bool = True,
        wake_up: bool = True,
        run_id: str | None = None,
    ):
        if not run_id:
            run_id = time.strftime("%Y-%m-%d_%H%M%S")

        if home_dir is not None:
            self.home_dir = home_dir
        if epochs is not None:
            self._set_epochs(epochs)

        build_home(self.home_dir)

        log_path = os.path.join(self.home_dir, "logs", f"reachy_log_{run_id}.log")
        configure_logging(self.verbosity, log_file=log_path)

        video_path = os.path.join(self.home_dir, "videos", f"reachy_video_{run_id}.mp4")
        audio_path = os.path.join(self.home_dir, "audio", f"reachy_audio_{run_id}.wav")
        transcript_path = os.path.join(self.home_dir, "transcript", f"reachy_transcript_{run_id}.jsonl")
        chunk_dir = os.path.join(self.home_dir, "audio", "chunks", run_id)  # per run: no stale chunks (#1436)
        cli_path = os.path.join(self.home_dir, "cli", f"cli_input_{run_id}.jsonl")
        vision_events_path = os.path.join(self.home_dir, "vision", f"vision_events_{run_id}.jsonl")

        self.run_id = run_id
        self.run_start_ts = time.time()
        self.log_path = log_path
        self.video_path = video_path
        self.audio_path = audio_path
        self.transcript_path = transcript_path
        self.cli_path = cli_path
        self.vision_events_path = vision_events_path

        # Create transcript directory and empty file early so readers can open it immediately
        try:
            os.makedirs(os.path.dirname(transcript_path), exist_ok=True)
            # Touch the file to create it if it doesn't exist
            with open(transcript_path, "a", encoding="utf-8"):
                pass
        except OSError as e:
            log_swallowed_exception(e, operation="create_transcript_dir", context={"path": transcript_path})

        try:
            prev_logger = getattr(self, "_training_logger", None)
            if prev_logger is not None:
                prev_logger.stop(timeout=0.5)
        except Exception as e:
            log_swallowed_exception(e, operation="stop_training_logger")

        try:
            training_dir = os.path.join(self.home_dir, "training")
            self._training_logger = TrainingSampleLogger(training_dir)
            self._training_logger.start()
        except Exception as e:
            self._training_logger = None
            warn("Failed to start training sample logger: %s", e, logger=self.log)

        try:
            prev_cli_logger = getattr(self, "_cli_logger", None)
            if prev_cli_logger is not None:
                prev_cli_logger.stop(timeout=0.5)
        except Exception as e:
            log_swallowed_exception(e, operation="stop_cli_logger")
        self._cli_logger = None

        try:
            prev_vision_logger = getattr(self, "_vision_event_logger", None)
            if prev_vision_logger is not None:
                self._stop_vision_event_stream(timeout=0.5)
        except Exception as e:
            log_swallowed_exception(e, operation="stop_vision_event_logger")
        self._vision_event_logger = None

        if bool(getattr(self, "interactive", True)):
            try:
                self._cli_logger = CLIInputLogger(cli_path)
                self._cli_logger.start()
                if int(getattr(self, "verbosity", 0) or 0) >= 1:
                    self.log.info("CLI input recording enabled: %s", cli_path)
            except Exception as e:
                self._cli_logger = None
                warn("Failed to start CLI input logger: %s", e, logger=self.log)

        # Capability truth (2026-08-01): under a no_media backend the robot
        # exposes no camera/audio device — the capture workers would poll
        # the SDK's absent devices at loop rate, and its per-call
        # "Camera/Audio system is not initialized." WARNING was a log
        # flood. Downgrade the effective flags before any worker spawns;
        # the connect-time INFO already named what's off.
        _caps = getattr(self, "_capabilities", None)
        if vision and _caps is not None and not getattr(_caps, "has_vision", True):
            vision = False
        if self.audio and _caps is not None and not getattr(_caps, "has_audio", True):
            self.audio = False

        epochs_label = "unlimited" if self.epochs is None else str(int(self.epochs))
        self.log.info(
            "Starting live loop (home_dir=%s, epochs=%s, observation_period=%s, mode=%s, audio=%s, audio_len=%.1fs)",
            self.home_dir,
            epochs_label,
            str(getattr(self, "observation_period", None)),
            str(getattr(self, "mode", "reflection")),
            str(bool(getattr(self, "audio", True))),
            float(getattr(self, "audio_len", 0.0) or 0.0),
        )
        if vision:
            self.log.info("Recording video: %s", video_path)
        if self.audio:
            self.log.info("Recording audio: %s", audio_path)
            self.log.info("Transcripts: %s", transcript_path)

        effective_wake_up = self._effective_wake_up(wake_up)
        mode = str(getattr(self, "mode", "") or "").strip().lower()
        self._build_speech_output()  # #1437: a --tts that cannot play refuses before the robot moves
        if self._robot is not None:
            self.awaken(vision=bool(vision), motor=bool(motor), audio=bool(self.audio), wake_up=effective_wake_up)
        if vision and self.verbose:
            # Keep OpenCV GUI calls on a dedicated process main thread (safer on Linux/WSL).
            prepare_display()

        # Create media lock BEFORE starting agentic runtime (CaptureManager needs it)
        media_lock = threading.Lock()
        self._media_lock = media_lock
        stop_event = self._open_live_stop_event()
        threads: list[threading.Thread] = []
        transcribe_process: Optional[mp.process.BaseProcess] = None
        transcribe_shutdown_file: Optional[str] = None
        entry_exc = sys.exc_info()[1]  # a caller's handled exception, if live runs inside an except
        try:  # from here on a raise still runs the teardown, which fences motion (#1499)
            # Phase 2: Start agentic runtime automatically when not in sleep mode
            # The agentic system handles all decision-making; live() just does I/O
            # Note: Must happen AFTER _media_lock is created for CaptureManager to use it
            audio_input_rate, audio_output_rate = self._start_media_audio()
            self._start_agentic_unless_head_still(mode)

            frame_obs_queue: queue.Queue = queue.Queue(maxsize=1)
            frame_save_queue: queue.Queue = queue.Queue(maxsize=512)
            audio_save_queue: queue.Queue = queue.Queue(maxsize=512) if self.audio else None

            motor_queue = self._open_motor_queue(active=parallel and motor)

            transcribe_process, transcribe_shutdown_file = self._start_transcription_worker(
                parallel=parallel, chunk_dir=chunk_dir, transcript_path=transcript_path, log_path=log_path
            )
            self.log.debug("Continuing with main loop setup after transcription worker...")

            # Import worker functions from workers module
            from maxim.embodied_runtime.workers import (
                motor_worker,
                frame_capture_worker,
                audio_capture_worker,
                video_writer_worker,
                audio_writer_worker,
            )

            cli_thread = self._start_cli_listener(stop_event)
            if cli_thread is not None:
                threads.append(cli_thread)
                cli_thread.start()

            key_thread = self._start_key_listener(stop_event)
            if key_thread is not None:
                threads.append(key_thread)
                key_thread.start()

            transcript_thread = self._start_transcript_listener(stop_event)
            if transcript_thread is not None:
                threads.append(transcript_thread)
                transcript_thread.start()

            has_robot = self._robot is not None
            if parallel:
                if vision and has_robot:
                    threads.append(
                        threading.Thread(
                            target=frame_capture_worker,
                            args=(stop_event, media_lock, self, frame_save_queue, frame_obs_queue),
                            name="maxim.capture.video",
                            daemon=True,
                        )
                    )
                    threads.append(
                        threading.Thread(
                            target=video_writer_worker,
                            args=(stop_event, self, frame_save_queue, video_path),
                            name="maxim.write.video",
                            daemon=True,
                        )
                    )
                if motor and has_robot:
                    threads.append(
                        threading.Thread(
                            target=motor_worker, args=(motor_queue, stop_event, self), name="maxim.motor", daemon=True
                        )
                    )
                if self.audio and has_robot:
                    threads.append(
                        threading.Thread(
                            target=audio_capture_worker,
                            args=(stop_event, media_lock, self, audio_save_queue, audio_input_rate, audio_output_rate),
                            name="maxim.capture.audio",
                            daemon=True,
                        )
                    )
                    threads.append(
                        threading.Thread(
                            target=audio_writer_worker,
                            args=(
                                stop_event,
                                self,
                                audio_save_queue,
                                audio_path,
                                chunk_dir,
                                audio_input_rate,
                                audio_output_rate,
                                transcribe_process,
                            ),
                            name="maxim.write.audio",
                            daemon=True,
                        )
                    )

                for t in threads:
                    if t is key_thread or t is transcript_thread or t is cli_thread:
                        continue
                    t.start()

            if not vision or not has_robot:
                if has_robot:
                    self.log.info("Audio-only mode: recording until Ctrl+C.")
                else:
                    self.log.info("Headless mode: agentic loop active, no media capture.")
                self._run_headless_loop(stop_event)
            else:
                while True:
                    if stop_event.is_set():
                        break
                    if self.epochs is not None and int(self.current_epoch) >= int(self.epochs):
                        self.log.info("Reached epochs limit (%d). Stopping.", int(self.epochs))
                        break

                    if parallel:
                        try:
                            frame_ts, photo = frame_obs_queue.get(timeout=2.0)
                        except queue.Empty:
                            if stop_event.is_set():
                                break
                            if self.verbosity >= 2:
                                self.log.debug("Waiting for camera frame...")
                            continue
                    else:
                        frame_ts = time.time()
                        photo = self.look(show=False)

                    if photo is None:
                        if self.verbosity >= 2:
                            self.log.debug("No frame captured.")
                        continue

                    try:
                        self._last_frame_ts = float(frame_ts)
                    except Exception:
                        self._last_frame_ts = None
                    try:
                        self._last_frame = photo
                    except Exception:
                        pass

                    self.current_epoch += 1

                    # Phase 3: Display-only observation loop
                    # Use CaptureManager frames when available (already segmented)
                    # Movement decisions are handled by the agentic runtime
                    if self.observation_period and self.current_epoch % self.observation_period == 0:
                        self._observe_frame(photo)
        finally:
            self._begin_live_teardown(stop_event, media_lock)
            for t in threads:
                if t.ident is not None:  # a raise in the setup can leave a thread in the list unstarted
                    t.join(timeout=2.0)

            self._stop_transcription_worker(transcribe_process, transcribe_shutdown_file)

            self._release_live_handles()
            self._shutdown_after_live(entry_exc)

    def _observe_frame(self, photo) -> None:
        """The display-only observation step for one frame; movement decisions belong to the agentic runtime."""
        try:
            with self._observation_lock:
                # Check if CaptureManager has a recent frame with detections
                capture_manager = getattr(self, "_capture_manager", None)
                if capture_manager is not None:
                    captured = capture_manager.get_latest_frame()
                    if captured is not None and captured.segmented:
                        # Use pre-segmented frame from CaptureManager
                        if self.verbosity >= 2:
                            self.log.debug(
                                "Display frame from CaptureManager (epoch=%d, detections=%d)",
                                self.current_epoch,
                                len(captured.detections or []),
                            )
                        target_info = (
                            display_detections(
                                captured.frame,
                                captured.detections,
                                segmenter=None,  # Already segmented
                                window_name="Maxim Observation",
                                wait_ms=1,
                                show_pose=True,
                            )
                            if self.verbose
                            else None
                        )
                    else:
                        # Fall back to passive_observation if no segmented frame
                        if self.verbosity >= 2:
                            self.log.debug(
                                "Display fallback to passive_observation (epoch=%d, captured=%s)",
                                self.current_epoch,
                                captured is not None,
                            )
                        target_info = passive_observation(self, photo, show=self.verbose)
                else:
                    # No CaptureManager, use legacy behavior
                    if self.verbosity >= 2:
                        self.log.debug(
                            "Display using legacy passive_observation (epoch=%d)",
                            self.current_epoch,
                        )
                    target_info = passive_observation(self, photo, show=self.verbose)

                # Store target info for agentic system to act on
                if target_info is not None:
                    try:
                        self._last_detection_target = target_info
                    except Exception:
                        pass
        except Exception as e:
            if self.verbosity >= 2:
                self.log.exception(
                    "Observation step failed (mode=%s)",
                    getattr(self, "mode", "reflection"),
                )
            else:
                self.log.error(
                    "Observation step failed (mode=%s): %s",
                    getattr(self, "mode", "reflection"),
                    e,
                )

    def _shutdown_after_live(self, entry_exc: BaseException | None) -> None:
        """The live teardown's last step. While an exception leaves ``live`` (a setup refusal, a loop error), a shutdown
        that also fails is logged, so the caller still gets the original: a ``LeaderRefusal`` keeps its exit code.

        ``entry_exc`` is what ``sys.exc_info`` held when ``live`` started: a caller that runs ``live`` inside an
        ``except`` block leaves its own exception there, which is not one leaving ``live``. A run a mid-run reconnect
        refused for good (``_run_refusal``, #1806 §4.5: another robot answers, or a local setting refuses) raises that
        refusal here, after the shutdown."""
        failing = sys.exc_info()[1] is not entry_exc  # read before the handler below replaces it
        try:
            self.shutdown()
        except Exception as e:
            if not failing:
                raise
            self.log.error("Shutdown after the failed live run also failed: %s", e, exc_info=True)
        refusal = getattr(self, "_run_refusal", None)
        if refusal is None:
            return
        self._run_refusal = None
        if failing:  # another exception is already leaving live(): it wins, but the refusal is never dropped unseen
            self.log.error("The run also ended on a refused reconnect (#1806 §4.5): %s", refusal)
            return
        # A mid-run reconnect was refused for good (#1806 §4.5, connection.py::_end_run_on_refusal): raised only after
        # the full teardown, so the run exits 2 with its fix hint rather than as finished.
        raise refusal

    def _open_live_stop_event(self) -> threading.Event:
        """The run's stop event, registered for the process stop request: a stop signal (#1344) ends the main
        thread's loops (headless ``wait(0.5)``, the frame loop's queue poll) and the run's own shutdown follows.

        Opening it clears the last loop's stop (``_live_stopped``), so that stop no longer holds a soft reconnect
        back (#1499)."""
        stop_event = threading.Event()
        self._live_stopped = False
        self._run_refusal = None  # a refusal from an earlier run never ends this one (#1806 §4.5)
        register_stop_event(stop_event)
        self._live_stop_event = stop_event
        return stop_event

    def _close_live_stop_event(self) -> None:
        stop_event = getattr(self, "_live_stop_event", None)
        if stop_event is not None:
            unregister_stop_event(stop_event)
        self._live_stop_event = None

    def _init_audio(self, audio: bool, audio_len: float, *, tts: bool, tts_model: str | None) -> None:
        """The audio settings: mic capture, chunk length, and the spoken-response request (#1437).

        ``tts``/``tts_model`` carry the CLI's ``--tts``/``--tts-model`` to the robot runtime, which builds
        speech through ``utils.response_output.build_speech_output`` in ``live()``, before ``awaken()``.
        """
        self.audio = bool(audio)
        try:
            self.audio_len = float(audio_len)
        except (TypeError, ValueError) as e:
            log_swallowed_exception(e, operation="parse_audio_len", context={"audio_len": audio_len})
            self.audio_len = 5.0
        if self.audio_len <= 0:
            self.audio_len = 5.0
        self.tts_requested = bool(tts)
        self.tts_model = tts_model

    def _build_speech_output(self) -> None:
        """Spoken responses (#1437): built, or refused, before the robot moves.

        ``live()`` calls this before ``awaken()``, so a ``--tts`` that cannot play stops the run before any
        motion, and before the agentic runtime, whose start is wrapped in ``warn_unless_refusal`` (which
        would turn the refusal into a warning). The agentic runtime reads ``self._speech_output``.
        """
        from maxim.utils.audio import device_speech_plays_locally
        from maxim.utils.response_output import build_speech_output

        self._speech_output = build_speech_output(
            requested=bool(getattr(self, "tts_requested", False)),
            model_name=getattr(self, "tts_model", None),
            sink=self.speak,
            log=self.log,
            sink_plays_locally=device_speech_plays_locally(getattr(self, "mini", None)),
        )

    def _start_agentic_unless_head_still(self, mode: str) -> None:
        """Start the agent loop unless ``mode`` keeps the head still (``HEAD_STILL_RUN_MODES``: ``sleep``), the rule
        ``maxim embody``'s plan block states (moved out of ``live``, #1806 PR 2b-ii, the touch rule)."""
        from maxim.modes.definitions import HEAD_STILL_RUN_MODES

        if mode in HEAD_STILL_RUN_MODES:
            return
        try:
            self._start_agentic_runtime()
        except Exception as e:
            warn_unless_refusal("Failed to start agentic runtime: %s", e, logger=self.log)

    def _effective_wake_up(self, wake_up: bool) -> bool:
        """Whether to run the wake-up motion: never in a head-still mode (``HEAD_STILL_RUN_MODES``: sleep), or when
        one was requested."""
        from maxim.modes.definitions import HEAD_STILL_RUN_MODES

        if str(getattr(self, "mode", "") or "").strip().lower() in HEAD_STILL_RUN_MODES:
            return False
        return str(getattr(self, "requested_mode", "") or "").strip().lower() not in HEAD_STILL_RUN_MODES and bool(
            wake_up
        )

    def _start_media_audio(self) -> tuple[int | None, int | None]:
        """Start the robot's speaker player, then read the mic/speaker rates (the live loop's media start).

        The embodied runtime is the speaker's lifecycle owner (#1435): it starts the
        player ONCE, wobbler disabled first, before the agentic runtime can speak, and
        gated on the media backend's audio OUTPUT capability, not the mic flag
        ``self.audio``. A speak call never starts it. Returns
        ``(input_rate, output_rate)``, both None unless ``self.audio``.
        """
        mini = self.mini
        if mini is not None and getattr(getattr(self, "_capabilities", None), "has_audio", True):
            from maxim.utils.audio import start_device_player

            start_device_player(mini, log=self.log)

        audio_input_rate = None
        audio_output_rate = None
        if self.audio and mini is not None:
            try:
                audio_input_rate = int(mini.media.get_input_audio_samplerate())
                audio_output_rate = int(mini.media.get_output_audio_samplerate())
            except Exception as e:
                warn("Failed to read audio sample rates: %s", e, logger=self.log)
        return audio_input_rate, audio_output_rate

    def _stop_media_io(self, media_lock) -> None:
        """The live loop's media teardown: stop recording, then release media (``_release_media`` stops the speaker player before the close)."""
        try:
            mini = getattr(self, "mini", None)
            if mini is not None:
                try:
                    mini.stop_recording()
                except Exception:
                    pass
        except Exception:
            pass
        try:
            with media_lock:
                self._release_media()
        except Exception:
            pass

    def _start_transcription_worker(
        self, *, parallel: bool, chunk_dir: str, transcript_path: str, log_path: str
    ) -> tuple[Optional[mp.process.BaseProcess], Optional[str]]:
        """Spawn the robot's voice-input transcriber; return ``(process, shutdown_file)`` or ``(None, None)``.

        Extracted from ``live()`` for #1436, which found this start importing a module deleted on
        2026-04-03, so every robot session ran deaf behind one warning. The split (owner decision
        2026-10-25): its maxim imports sit at module top level, so a missing maxim module fails at
        import, never here; a missing ``audio`` extra keeps the session running with ONE ERROR naming
        the fix; any other start failure is ONE ERROR too. A worker that dies later is reported by
        ``workers.py::audio_writer_worker``. The probe is spec-only: this parent hides its GPUs and
        must not load faster-whisper's native CUDA libraries itself.

        Interim: the embodied-device plan's step 5 Listener replaces this file-IPC path (and owns
        listening state); build nothing new on it.
        """
        if not (self.audio and parallel and self._robot is not None):
            return None, None
        if not optional_dependency_installed("faster_whisper"):
            self.log.error(
                "Voice input is OFF: speech-to-text needs faster-whisper. %s",
                OptionalDependencyError("faster_whisper").fix_hint,
            )
            return None, None
        os.makedirs(chunk_dir, exist_ok=True)
        try:
            # Load whisper config (from ~/.maxim/util/whisper.json)
            whisper_cfg = load_whisper_config()
            self.log.info(
                "Whisper config: model=%s, device=%s, compute_type=%s",
                whisper_cfg.model,
                whisper_cfg.device,
                whisper_cfg.compute_type,
            )

            # Use file-based IPC instead of multiprocessing Queues
            # Queues use shared memory which conflicts with TensorFlow+CUDA in parent
            # File watching completely isolates parent and child processes
            # See: https://github.com/tensorflow/tensorflow/issues/8220
            #      https://github.com/OpenNMT/CTranslate2/issues/1693
            ctx = mp.get_context("spawn")
            if self.log:
                self.log.debug("Using file-based IPC (no shared memory)")

            # Get config values (can be overridden by env vars)
            vad_filter = whisper_cfg.vad_filter
            compute_type = whisper_cfg.compute_type
            whisper_model = whisper_cfg.model
            whisper_device = whisper_cfg.device

            # Resolve "auto" device
            if whisper_device == "auto":
                whisper_device = "cuda"  # Default to CUDA

            # Blackwell GPUs (RTX 50 series): CTranslate2's int8 compute types fail with
            # CUBLAS_STATUS_NOT_SUPPORTED on sm_120, while float16 works on CUDA. Detected once
            # at import by utils.gpu_compat (nvidia-smi works even with CUDA_VISIBLE_DEVICES="").
            # See: https://github.com/OpenNMT/CTranslate2/issues/1865
            #      https://github.com/SYSTRAN/faster-whisper/issues/1260
            if _gpu_state.blackwell_detected and "int8" in compute_type.lower():
                compute_type = "float16"
                self.log.info("   Compute type auto-changed: int8 → float16 (int8 incompatible with Blackwell)")
                self.log.info("   Keeping CUDA device (float16 works on Blackwell)")

            # Build VAD parameters dict for fine-tuned voice detection
            # Lower threshold = more sensitive to speech (default Silero is 0.5)
            vad_parameters = (
                {
                    "threshold": whisper_cfg.vad_threshold,
                    "min_speech_duration_ms": whisper_cfg.vad_min_speech_duration_ms,
                    "min_silence_duration_ms": whisper_cfg.vad_min_silence_duration_ms,
                    "speech_pad_ms": whisper_cfg.vad_speech_pad_ms,
                }
                if vad_filter
                else None
            )

            self.log.info("Whisper model: %s", whisper_model)
            self.log.info("Transcription VAD filter: %s", "enabled" if vad_filter else "disabled")
            if vad_filter:
                self.log.info("VAD threshold: %.2f (lower = more sensitive)", whisper_cfg.vad_threshold)
            self.log.info("Whisper compute type: %s", compute_type)
            self.log.info("Whisper device: %s (will fallback to CPU if unavailable)", whisper_device)

            # Get original CUDA devices for subprocess (stored before we hid GPUs)
            cuda_devices_for_subprocess = None
            if whisper_device == "cuda":
                cuda_devices_for_subprocess = _original_cuda_devices
                if cuda_devices_for_subprocess:
                    self.log.info(
                        "Whisper subprocess will use GPU: CUDA_VISIBLE_DEVICES=%s", cuda_devices_for_subprocess
                    )

            # Set environment flag for CPU-only mode BEFORE spawning subprocess
            # This ensures CUDA_VISIBLE_DEVICES is set at module import time
            if whisper_device == "cpu":
                os.environ["MAXIM_TRANSCRIPTION_WORKER_CPU_ONLY"] = "1"
                self.log.debug("Set MAXIM_TRANSCRIPTION_WORKER_CPU_ONLY=1 for subprocess")

            # Create shutdown signal file path
            transcribe_shutdown_file = os.path.join(chunk_dir, ".shutdown")

            transcribe_process = ctx.Process(
                target=run_in_own_process_group,  # a terminal Ctrl-C must not stop it before the parent does
                args=(watch_and_transcribe, chunk_dir, transcript_path),
                kwargs={
                    "model_size_or_path": whisper_model,
                    "device": whisper_device,
                    "compute_type": compute_type,
                    "language": whisper_cfg.language,
                    "beam_size": whisper_cfg.beam_size,
                    "vad_filter": vad_filter,
                    "vad_parameters": vad_parameters,
                    "cleanup_chunks": whisper_cfg.cleanup_chunks,
                    "verbosity": int(self.verbosity or 0),
                    "log_file": log_path,
                    "shutdown_file": transcribe_shutdown_file,
                    "cuda_devices": cuda_devices_for_subprocess,
                },
                daemon=True,
            )
            transcribe_process.start()
            self.log.debug("Transcription process started, waiting for initialization...")
            time.sleep(0.1)
            if not transcribe_process.is_alive():
                self.log.error("Voice input is OFF: the transcription worker exited immediately (see its log)")
                return None, None
            self.log.debug("Transcription process alive and running")
            return transcribe_process, transcribe_shutdown_file
        except Exception as e:
            self.log.error("Voice input is OFF: failed to start the transcription worker: %s", e)
            return None, None

    def _stop_transcription_worker(
        self, transcribe_process: Optional[mp.process.BaseProcess], transcribe_shutdown_file: Optional[str]
    ) -> None:
        """The live teardown's transcriber stop: the shutdown file, then SIGTERM, then SIGKILL, then the file's cleanup."""
        # Signal transcription worker to shut down via file
        if transcribe_shutdown_file is not None:
            try:
                # Create shutdown signal file
                with open(transcribe_shutdown_file, "w") as f:
                    f.write("shutdown\n")
            except Exception:
                pass

        if transcribe_process is not None:
            # Phase 1: Wait briefly for graceful shutdown via file signal
            try:
                transcribe_process.join(timeout=2.0)
            except Exception:
                pass

            # Phase 2: Send SIGTERM if still alive
            if transcribe_process.is_alive():
                try:
                    transcribe_process.terminate()
                except Exception:
                    pass
                # Also send SIGTERM directly via os.kill for reliability
                try:
                    import signal

                    os.kill(transcribe_process.pid, signal.SIGTERM)
                except Exception:
                    pass
                try:
                    transcribe_process.join(timeout=1.0)
                except Exception:
                    pass

            # Phase 3: Force kill if still alive
            if transcribe_process.is_alive():
                self.log.warning("Transcription process did not respond to SIGTERM, sending SIGKILL")
                try:
                    transcribe_process.kill()
                except Exception:
                    pass
                # Also send SIGKILL directly for reliability
                try:
                    import signal

                    os.kill(transcribe_process.pid, signal.SIGKILL)
                except Exception:
                    pass
                try:
                    transcribe_process.join(timeout=1.0)
                except Exception:
                    pass

            # Final check
            if transcribe_process.is_alive():
                self.log.error("Transcription process could not be terminated (pid=%d)", transcribe_process.pid)

        # Cleanup shutdown file
        if transcribe_shutdown_file is not None:
            try:
                if os.path.exists(transcribe_shutdown_file):
                    os.remove(transcribe_shutdown_file)
            except Exception:
                pass

    def sleep(
        self,
        home_dir: Optional[str] = None,
        *,
        parallel: bool = True,
        run_id: str | None = None,
    ):
        """
        Audio-only loop: streams audio continuously (and transcribes when enabled),
        without waking the robot motors. Runs until interrupted.

        Movement behavior:
            - If self.sleeping is True, Reachy is already in sleep pose; no movement.
            - If self.sleeping is False, move Reachy to sleep pose first.

        Args:
            home_dir: Home directory for artifacts.
            parallel: Run in parallel mode.
            run_id: Run identifier for logging.
        """
        self.audio = True
        self.mode = "sleep"
        if int(getattr(self, "verbosity", 0) or 0) >= 2:
            try:
                self.log.debug("Entering sleep: reuse live loop (vision=False, motor=False).")
            except Exception:
                pass

        # Only move to sleep pose if not already sleeping
        if not self.sleeping:
            # A stop: nothing still queued may run behind it (#1499 gate 16).
            self._close_motor_queue()
            if self._robot is not None:
                self._robot.goto_sleep()
            self.sleeping = True

        return self.live(
            home_dir=home_dir,
            parallel=parallel,
            vision=False,
            motor=False,
            wake_up=False,
            run_id=run_id,
        )

    def _run_headless_loop(self, stop_event: threading.Event) -> None:
        """Keep the main thread alive in headless mode (no media capture) while the agentic thread runs.

        Wakes every 0.5 s (not 30 Hz) only to notice ``stop_event``. Inbound comms are NOT polled
        here: they are pushed by webhook (``runtime/bootstrap.py::build_comms_stack`` starts the API
        server; ``comms/api.py`` -> ``CommunicationGateway.receive_inbound`` -> the bus). A poll that
        called a nonexistent ``gateway.poll()`` on a never-assigned ``_gateway`` was removed (#1466).
        """
        while not stop_event.is_set():
            stop_event.wait(timeout=0.5)

    def _open_motor_queue(self, *, active: bool) -> MotorQueue:
        """The live loop's motor queue; Selfy enqueues on it only when *active* (parallel with motor) with a robot.

        The motor worker only starts with a robot, so without one (headless) a
        queue would hold every command until a tool's wait ran out; the
        synchronous path refuses at once instead.
        """
        motor_queue = MotorQueue(maxsize=4)
        self._motor_queue = motor_queue if active and self._robot is not None else None
        return motor_queue

    def _close_motor_queue(self) -> None:
        """A stop or the live teardown: every queued command resolves ``cancelled`` and none runs after it.

        The closed queue stays until the next ``live`` opens one, so a later
        command is cancelled too. ``_motor_queue`` being None runs a command
        synchronously, and DN keeps issuing until shutdown stops it. A loop
        with no queue (not parallel) gets a closed one for the same reason.
        """
        q = getattr(self, "_motor_queue", None)
        if q is None:
            q = MotorQueue(maxsize=4)
        q.close()
        self._motor_queue = q

    def _begin_live_teardown(self, stop_event: threading.Event, media_lock: Any) -> None:
        """The teardown's first step: stop the loop and fence motion before anything is joined (#1499).

        DN and the agentic thread keep issuing moves until shutdown stops
        them, seconds later. The closed queue cancels a queued one; the
        controller's latch refuses the rest (a body turn, a tool's direct
        dispatch) until the next wake.
        """
        # In this order: a soft reconnect reads the stop token, then checks the flag and the event, so a stop
        # either shows in that check or moves the token on (connection.py::_resume_after_reconnect).
        # The queue closes before the latch: the wake word takes its stop token and then reads the queue, so a token
        # taken after the latch always meets a closed queue. A failure in one step never skips the next.
        self._live_stopped = True
        stop_event.set()
        try:
            self._close_motor_queue()
        except Exception as e:
            self.log.error("Closing the motor queue at the live teardown failed: %s", e, exc_info=True)
        robot = getattr(self, "_robot", None)
        try:
            if robot is not None:
                robot.stop_motion()
        except Exception as e:  # a plugin's stop must not cost the rest of the teardown (the shutdown, the sleep)
            self.log.error("Stopping motion at the live teardown failed: %s", e, exc_info=True)
        self._stop_media_io(media_lock)

    def _release_live_handles(self) -> None:
        """The live teardown: close the motor queue (its commands resolve ``cancelled``), drop the loop's handles and
        unregister the stop event."""
        self._close_motor_queue()
        self._media_lock = None
        self._close_live_stop_event()

    def _enqueue_motor(self, fn, *args, _on_accept=None, **kwargs) -> MotionTicket:
        """Queue a motor command and return its ticket (#1499 5.6); with no queue, run it now.

        After a stop the queue is a closed one, so the command is cancelled.
        The synchronous path goes through the worker's own ``run_motion``, so
        the ticket, the learners and the mirror re-read behave the same either
        way, and the ticket it returns is already resolved. ``_on_accept`` runs
        when the move starts (the ticket's ``on_accept``).
        """
        q = getattr(self, "_motor_queue", None)
        if q is not None:
            return q.put(fn, *args, _on_accept=_on_accept, **kwargs)
        ticket = MotionTicket(on_accept=_on_accept)
        ticket.claim()
        run_motion(QueuedMotion(ticket, fn, args, kwargs), self)
        return ticket

    def _clear_motor_queue(self) -> int:
        """Clear all pending motor commands, each resolved ``superseded``; returns how many."""
        q = getattr(self, "_motor_queue", None)
        if q is None:
            return 0
        cleared = q.clear()
        if cleared > 0:
            self.log.debug("Cleared %d pending motor commands from queue", cleared)
        return cleared

    def act(self, action) -> MotionTicket:
        """Play a named action's moves in order, each waiting for the last to complete (#1499 5.5).

        Sleeping the requested time let a stretched move overlap the next, which
        the latest-wins queue then dropped. Returns the last move's ticket; a
        move that does not complete ends the action with its ticket.
        """
        ticket = MotionTicket.resolved(MotionOutcome(ok=True, reason="no moves"))
        for movement in self.actions[action]["movements"]:
            ticket = self.move(*movement[:6], duration=movement[6])
            try:
                outcome = ticket.completed.result(timeout=_ACT_MOVE_WAIT_S)
            except FuturesTimeout:
                ticket.cancel("act gave up waiting for the motor")
                self.log.warning("act(%s) stopped: a move did not complete within %.0f s", action, _ACT_MOVE_WAIT_S)
                break
            if not outcome.ok:
                self.log.warning("act(%s) stopped: %s (%s)", action, outcome.reason, outcome.kind)
                break
        return ticket

    def speak(self, samples, *, sample_rate: int):
        """Play audio samples on the Reachy Mini speaker, by ``utils.audio.push_audio_to_device``'s decision table.

        The robot's speaker when its player was started (``_start_media_audio``) and,
        over WebRTC, its send chain has been built; local speakers for WebRTC without one
        or no_media; otherwise False with a WARNING, never a silent drop (#1435).

        Args:
            samples: Audio samples as int16 numpy array.
            sample_rate: Sample rate of the audio; required, keyword-only (a silent 16 kHz
                default replayed #1435's slow speech for any caller that forgot it).

        Returns:
            True if audio was played successfully, False otherwise.
        """
        # Single device-speak implementation lives in utils.audio (it owns the
        # int16 -> float32 conversion the SDK requires and the WebRTC/local fallback),
        # so the pairing announcer can reach the same sink from a bare SDK handle
        # without the embodied runtime. This body just binds `self`.
        from maxim.utils.audio import push_audio_to_device

        return push_audio_to_device(
            self.mini,
            samples,
            sample_rate=sample_rate,
            log=self.log,
            on_failure=lambda e: self._note_connection_failure("audio", e),
        )

    def look(self, save_file=None, show=True, release=False):
        # Grab frame from reachy mini camera
        if self.mini is None:
            return None
        # Capability gate: no camera on this media backend (no_media) —
        # return None WITHOUT touching the SDK (whose per-call WARNING was
        # the 2026-08-01 log flood).
        if not getattr(getattr(self, "_capabilities", None), "has_vision", True):
            return None
        frame = None
        try:
            try:
                frame = self.mini.media.get_frame()
            except Exception as e:
                warn("Failed to capture frame: %s", e, logger=self.log)
                return None

            is_empty = frame is None
            if not is_empty and hasattr(frame, "size"):
                is_empty = frame.size == 0
            if is_empty:
                warn("Empty frame received.", logger=self.log)
                return None

            # Show frame if requested
            if show:
                try:
                    show_photo(frame)
                except Exception as e:
                    warn("Failed to display frame: %s", e, logger=self.log)
                finally:
                    self._release_cv2()

            # Save frame to file if specified
            if save_file is not None:
                os.makedirs(os.path.dirname(save_file) or ".", exist_ok=True)
                try:
                    import cv2

                    ok = cv2.imwrite(save_file, frame)
                    if not ok:
                        warn("Failed to write image to '%s'.", save_file, logger=self.log)
                except Exception as e:
                    warn("Failed to write image to '%s': %s", save_file, e, logger=self.log)

            return frame
        finally:
            if release:
                self._release_media()

    def listen(self, save_file: Optional[str] = None):
        # Grab audio samples from Reachy Mini microphone.
        if self.mini is None:
            return None
        # Capability gate — mirrors look(); see the no_media note there.
        if not getattr(getattr(self, "_capabilities", None), "has_audio", True):
            return None
        try:
            sample = self.mini.media.get_audio_sample()
        except Exception as e:
            warn("Failed to capture audio sample: %s", e, logger=self.log)
            return None

        if sample is None or len(sample) == 0:
            warn("Empty audio sample received.", logger=self.log)
            return None

        # Resample to local rate.
        input_rate = None
        output_rate = None
        try:
            input_rate = int(self.mini.media.get_input_audio_samplerate())
            output_rate = int(self.mini.media.get_output_audio_samplerate())
        except Exception:
            input_rate = None
            output_rate = None

        sample_arr = np.asarray(sample)
        sample_arr = resample_audio(sample_arr, input_rate, output_rate)

        if save_file:
            os.makedirs(os.path.dirname(save_file) or ".", exist_ok=True)
            try:
                wav_rate = int(output_rate or input_rate or 16000)
                wf = wave.open(save_file, "wb")
                try:
                    channels = 1 if sample_arr.ndim == 1 else int(sample_arr.shape[1])
                    wf.setnchannels(channels)
                    wf.setsampwidth(2)
                    wf.setframerate(wav_rate)
                    sample_i16 = to_int16(sample_arr)
                    wf.writeframes(np.ascontiguousarray(sample_i16).tobytes())
                finally:
                    wf.close()
            except Exception as e:
                warn("Failed to write audio to '%s': %s", save_file, e, logger=self.log)

        return sample_arr
