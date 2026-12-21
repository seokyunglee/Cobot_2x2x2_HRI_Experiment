"""Record a video stream and microphone audio on one real-time clock."""
from __future__ import annotations

import queue
import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path

import cv2
import numpy as np


class AudioVideoRecorder:
    def __init__(
        self,
        output_dir: str | Path,
        *,
        fps: float = 20.0,
        audio_sample_rate: int = 44100,
        audio_channels: int = 1,
        microphone_index: int | None = None,
        filename_prefix: str = "recording",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.audio_sample_rate = int(audio_sample_rate)
        self.audio_channels = int(audio_channels)
        self.microphone_index = microphone_index
        session_stamp = time.strftime("%Y%m%d_%H%M%S")
        self.silent_video_path = self.output_dir / f"{filename_prefix}_video_{session_stamp}.mp4"
        self.audio_path = self.output_dir / f"{filename_prefix}_audio_{session_stamp}.wav"
        self.final_path = self.output_dir / f"{filename_prefix}_with_audio_{session_stamp}.mp4"
        self._latest_frame: np.ndarray | None = None
        self._frame_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._video_thread: threading.Thread | None = None
        self._audio_thread: threading.Thread | None = None
        self._audio_queue: queue.Queue[bytes | None] = queue.Queue()
        self._audio_stream = None
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._stop_event.clear()
        self._start_audio()
        self._video_thread = threading.Thread(target=self._video_worker, name="recording-video", daemon=True)
        self._video_thread.start()

    def submit_frame(self, image_bgr: np.ndarray) -> None:
        if not self._started:
            return
        with self._frame_lock:
            # Publish an owned snapshot; the video worker only reads it.
            self._latest_frame = image_bgr.copy()

    def close(self) -> Path | None:
        if not self._started:
            return None
        self._stop_event.set()
        if self._audio_stream is not None:
            try:
                self._audio_stream.stop()
                self._audio_stream.close()
            except Exception as exc:
                print(f"[RECORDING AUDIO WARNING] {exc}")
            self._audio_stream = None
        self._audio_queue.put(None)
        if self._video_thread is not None:
            self._video_thread.join(timeout=5.0)
        if self._audio_thread is not None:
            self._audio_thread.join(timeout=5.0)
        self._started = False
        return self._mux_audio_video()

    def _start_audio(self) -> None:
        try:
            import sounddevice as sd

            def callback(indata, frames, time_info, status) -> None:
                self._audio_queue.put(bytes(indata))

            self._audio_thread = threading.Thread(target=self._audio_worker, name="recording-audio", daemon=True)
            self._audio_thread.start()
            self._audio_stream = sd.RawInputStream(
                samplerate=self.audio_sample_rate,
                channels=self.audio_channels,
                dtype="int16",
                device=self.microphone_index,
                callback=callback,
            )
            self._audio_stream.start()
            print(f"[RECORDING AUDIO] recording: {self.audio_path}")
        except Exception as exc:
            self._audio_queue.put(None)
            print(f"[RECORDING AUDIO WARNING] microphone recording disabled: {exc}")

    def _audio_worker(self) -> None:
        with wave.open(str(self.audio_path), "wb") as output:
            output.setnchannels(self.audio_channels)
            output.setsampwidth(2)
            output.setframerate(self.audio_sample_rate)
            while True:
                block = self._audio_queue.get()
                if block is None:
                    return
                output.writeframes(block)

    def _video_worker(self) -> None:
        writer: cv2.VideoWriter | None = None
        interval = 1.0 / max(1.0, self.fps)
        next_frame_time = time.monotonic()
        try:
            while not self._stop_event.is_set():
                with self._frame_lock:
                    frame = self._latest_frame
                if frame is not None:
                    if writer is None:
                        height, width = frame.shape[:2]
                        writer = cv2.VideoWriter(
                            str(self.silent_video_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            self.fps,
                            (width, height),
                        )
                        if not writer.isOpened():
                            raise RuntimeError(f"Failed to open video writer: {self.silent_video_path}")
                    writer.write(frame)
                next_frame_time += interval
                time.sleep(max(0.0, next_frame_time - time.monotonic()))
        except Exception as exc:
            print(f"[RECORDING VIDEO WARNING] {exc}")
        finally:
            if writer is not None:
                writer.release()

    def _mux_audio_video(self) -> Path | None:
        if not self.silent_video_path.exists():
            return None
        if not self.audio_path.exists() or self.audio_path.stat().st_size <= 44:
            print(f"[RECORDING VIDEO] saved without audio: {self.silent_video_path}")
            return self.silent_video_path
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            print(
                "[RECORDING MUX WARNING] ffmpeg was not found. "
                f"Video and audio were saved separately: {self.silent_video_path}, {self.audio_path}"
            )
            return self.silent_video_path
        command = [
            ffmpeg, "-y", "-i", str(self.silent_video_path), "-i", str(self.audio_path),
            "-c:v", "copy", "-c:a", "aac", "-shortest", str(self.final_path),
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            print(f"[RECORDING VIDEO] saved with audio: {self.final_path}")
            return self.final_path
        except Exception as exc:
            print(f"[RECORDING MUX WARNING] {exc}")
            return self.silent_video_path
