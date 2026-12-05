"""Assistant-authored video sink; no new Python packages required.

Use system ffmpeg for MP4 if present, otherwise Pillow for an animated GIF.
"""

import shutil
import subprocess
from pathlib import Path

from PIL import Image


class VideoOutput:
    def __init__(self, directory, fps, width, height):
        self.directory = Path(directory)
        self.fps = fps
        self.frames = []
        self.count = 0
        self.process = None
        self.log = None
        ffmpeg = shutil.which("ffmpeg")
        self.path = self.directory / ("policy.mp4" if ffmpeg else "policy.gif")
        if ffmpeg:
            self.log = (self.directory / "ffmpeg.log").open("wb")
            try:
                self.process = subprocess.Popen([
                    ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                    "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path),
                ], stdin=subprocess.PIPE, stdout=self.log, stderr=self.log)
            except Exception:
                self.log.close()
                raise
        else:
            print("ffmpeg not found: saving an animated GIF using existing Pillow.")

    def append(self, rgb):
        picture = Image.fromarray(rgb, "RGB")
        if not self.count:
            picture.save(self.directory / "first-frame.png")
        if self.process:
            try:
                self.process.stdin.write(rgb.tobytes())
            except BrokenPipeError as exc:
                raise RuntimeError("ffmpeg failed; inspect ffmpeg.log") from exc
        else:
            # Store palette frames to keep a short GIF's memory use bounded.
            self.frames.append(picture.convert("P", palette=Image.ADAPTIVE))
        self.count += 1

    def close(self, success=True):
        if self.process:
            self.process.stdin.close()
            result = self.process.wait()
            self.log.close()
            if success and result:
                raise RuntimeError("ffmpeg failed; inspect ffmpeg.log")
        elif success and self.frames:
            self.frames[0].save(
                self.path, save_all=True, append_images=self.frames[1:],
                duration=round(1000 / self.fps), loop=0, optimize=False,
            )
        self.frames.clear()
