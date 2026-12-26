"""Glare suppression driven by a threshold-switching device.

The I-V curve and the oscillation frequency of a device set how strongly the bright,
colourless veil around light sources is removed from an sRGB image.

    python glare_suppression.py input.png -o output.png --iv device.csv --frequency 5.42
    python glare_suppression.py input_video_part1.mkv input_video_part2.mkv -o output.mp4 --iv device.csv --frequency 5.42

device.csv holds the forward voltage sweep of the device: one header line, then the
voltage (V) and the current (any unit) in two columns. Several video files are joined.
The image width and height must be multiples of 4.
"""
import argparse
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

VOLTAGE_GAIN = 64.0    # V, Vdrive = VOLTAGE_GAIN * B
VEIL_CAP = 0.60        # upper bound of M(x, y)
DOWNSAMPLING = 4
WINDOW = 7             # pixels of the downsampled image
READOUT_WEIGHT = 3.5
PULSE_WIDTH = 0.05     # us


# ---------- sRGB ----------
def srgb_decode(rgb):
    """uint8 sRGB to linear RGB (0-1)."""
    x = np.arange(256, dtype=np.float32) / np.float32(255)
    linear = np.where(x <= 0.04045, x / np.float32(12.92), ((x + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4))
    return linear.astype(np.float32)[rgb]


def srgb_encode(linear):
    """Linear RGB (0-1) to uint8 sRGB."""
    x = np.clip(linear, 0, 1)
    return np.rint(255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)).astype(np.uint8)


# ---------- device ----------
class Device:
    """Cumulative response J(V) and oscillation frequency (MHz) of one device."""

    def __init__(self, iv_file, frequency):
        self.voltage, current = np.loadtxt(iv_file, delimiter=",", skiprows=1, usecols=(0, 1), unpack=True)
        if np.any(np.diff(self.voltage) < 0):
            raise ValueError(f"{iv_file}: the voltage must not decrease; keep the forward sweep only")
        area = np.r_[0, np.cumsum((current[1:] + current[:-1]) / 2 * np.diff(self.voltage))]
        self.response = area / (current[-1] * VOLTAGE_GAIN)
        self.frequency = frequency

    def cumulative_response(self, drive):
        """J(V): integral of the forward I-V sweep; linear beyond the end of the sweep."""
        end = self.voltage[-1]
        inside = np.interp(np.minimum(drive, end), self.voltage, self.response, left=0)
        return inside + np.maximum(drive - end, 0) / VOLTAGE_GAIN

    def suppression(self, reference):
        """s(x, y) from the spatial reference map B(x, y)."""
        return READOUT_WEIGHT * PULSE_WIDTH * self.frequency * self.cumulative_response(VOLTAGE_GAIN * reference)


# ---------- image ----------
def sliding(image, reduce):
    padded = np.pad(image, WINDOW // 2, mode="reflect")
    return reduce(np.lib.stride_tricks.sliding_window_view(padded, (WINDOW, WINDOW)), axis=(2, 3))


def spatial_reference(linear):
    """B(x, y): the smooth, large-scale part of the darkest colour channel."""
    veil = np.minimum(linear.min(axis=2), np.float32(VEIL_CAP))
    height, width = veil.shape
    if height % DOWNSAMPLING or width % DOWNSAMPLING:
        raise ValueError(f"image size {width} x {height} is not a multiple of {DOWNSAMPLING}")
    low = veil.reshape(height // DOWNSAMPLING, DOWNSAMPLING, width // DOWNSAMPLING, DOWNSAMPLING).mean(axis=(1, 3))
    low = sliding(sliding(low, np.min), np.max)
    for _ in range(3):
        low = sliding(low.astype(np.float64), np.mean).astype(np.float32)
    smooth = np.asarray(Image.fromarray(low).resize((width, height), Image.Resampling.BILINEAR))
    return np.minimum(smooth, veil).astype(np.float64)


def reconstruct(linear, s):
    """RGB_out = (RGB_in - s) / (1 - s), in linear RGB."""
    s = s[..., None]
    return np.clip((linear - s) / (1 - s), 0, 1)


def suppress_glare(rgb, device):
    """uint8 sRGB image in, uint8 sRGB image out."""
    linear = srgb_decode(rgb)
    return srgb_encode(reconstruct(linear, device.suppression(spatial_reference(linear))))


# ---------- files ----------
def read_video(path):
    """Yield (frame, frames per second) for each frame of a video."""
    frames = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    info = next(frames)
    width, height = info["size"]
    for raw in frames:
        yield np.frombuffer(raw, np.uint8).reshape(height, width, 3), info["fps"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, nargs="+", help="one image, or one or more video files")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--iv", type=Path, required=True, help="CSV file with the forward I-V sweep")
    parser.add_argument("--frequency", type=float, required=True, help="oscillation frequency in MHz")
    args = parser.parse_args()
    device = Device(args.iv, args.frequency)

    if args.input[0].suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        if len(args.input) > 1:
            parser.error("give one image at a time")
        rgb = np.asarray(Image.open(args.input[0]).convert("RGB"))
        Image.fromarray(suppress_glare(rgb, device)).save(args.output)
        return
    writer = None
    for path in args.input:
        for rgb, fps in read_video(path):
            if writer is None:
                writer = imageio_ffmpeg.write_frames(str(args.output), rgb.shape[1::-1], fps=fps, quality=9, macro_block_size=4)
                writer.send(None)
            writer.send(suppress_glare(rgb, device).tobytes())
    writer.close()


if __name__ == "__main__":
    main()
