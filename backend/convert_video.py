
import cv2
import subprocess
import imageio_ffmpeg
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

input_video = ROOT / "outputs" / "vehicle_detection.mp4"
output_video = ROOT / "outputs" / "vehicle_detection_web.mp4"

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

command = [
    ffmpeg,
    "-y",
    "-i", str(input_video),
    "-vcodec", "libx264",
    "-pix_fmt", "yuv420p",
    "-movflags", "+faststart",
    "-an",
    str(output_video)
]

print("Converting video for browser playback...")

subprocess.run(command, check=True)

cap = cv2.VideoCapture(str(output_video))

print("Converted video opens:", cap.isOpened())
print("Output video:", output_video)

cap.release()
print("Conversion completed!")
