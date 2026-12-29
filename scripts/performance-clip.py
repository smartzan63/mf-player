"""Generate the silent calibration clip with Python, Pillow and FFmpeg.

Run python3 scripts/performance-clip.py output.mp4. Use a new output path.
The generator takes no photos, video, fonts or other media as input.
"""
import math
import random
import subprocess
import sys

from PIL import Image, ImageDraw


WIDTH, HEIGHT = 1920, 1080
FRAMES = 72
rng = random.Random(325)


def skyline(speed, horizon, amplitude, color, trees):
    width = WIDTH + speed * FRAMES
    layer = Image.new("RGBA", (width, HEIGHT))
    draw = ImageDraw.Draw(layer)
    slopes = [(rng.random() * 6, k) for k in (1, 2, 4, 8, 16, 32, 64)]
    for x in range(width):
        y = horizon + int(amplitude * sum(
            math.sin(x * k / 184 + phase) / k for phase, k in slopes))
        draw.line((x, y, x, HEIGHT), fill=color)
        if trees and rng.random() < 0.13:
            h = rng.randint(8, trees)
            shade = rng.randint(-7, 7)
            ink = tuple(v + shade for v in color)
            draw.polygon([(x, y-h), (x-h//4, y+5), (x+h//4, y+5)], fill=ink)
    return layer, speed


def turbine(draw, x, y, size, angle):
    def points(*pairs):
        c, s = math.cos(angle), math.sin(angle)
        return [(x+size*(u*c-v*s), y+size*(u*s+v*c)) for u, v in pairs]

    draw.polygon([(x-7, y), (x+7, y), (x+17, 940), (x-17, 940)], "#afbbc4")
    draw.polygon([(x, y), (x+7, y), (x+17, 940), (x+4, 940)], "#556581")
    for _ in range(3):
        draw.polygon(points((0, 0), (.17, -.055), (1, 0), (.17, .025)), "#fff4d8")
        draw.polygon(points((0, 0), (1, 0), (.17, .025)), "#b0bacc")
        angle += math.tau / 3
    draw.ellipse((x-11, y-11, x+11, y+11), "#f8dbbd")


def render(stream):
    sky = Image.new("RGB", (WIDTH + 2 * FRAMES, HEIGHT))
    draw = ImageDraw.Draw(sky)
    for y in range(HEIGHT):
        t = min(y / 650, 1)
        draw.line((0, y, sky.width, y), tuple(
            int(a + (b-a)*t) for a, b in zip((47, 76, 136), (255, 171, 120))))
    draw.ellipse((1420, 310, 1680, 570), "#ffedb4")
    for _ in range(480):
        x, y = rng.randrange(sky.width), rng.randrange(120, 620)
        draw.ellipse((x, y, x+rng.randrange(10, 180), y+rng.randrange(1, 5)), "#edafaa")
    layers = [
        skyline(4, 606, 75, (159, 108, 132), 0),
        skyline(7, 710, 65, (101, 85, 123), 26),
        skyline(12, 827, 42, (44, 66, 94), 65),
        skyline(23, 1020, 38, (18, 38, 58), 185),
    ]
    for i in range(FRAMES):
        frame = sky.crop((2*i, 0, WIDTH+2*i, HEIGHT))
        for index, (layer, speed) in enumerate(layers):
            if index == 2:
                for j, x in enumerate((290, 1090, 1920, 2650)):
                    turbine(ImageDraw.Draw(frame), x-10*i, 434+45*(j%2),
                            287-25*(j%2), .046*i+j)
            frame.paste(layer, (-speed*i, 0), layer)
        stream.write(frame.tobytes())


if __name__ == "__main__":
    command = ["ffmpeg", "-n", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{WIDTH}x{HEIGHT}", "-framerate", "24000/1001", "-i", "-",
               "-an", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
               "-crf", "16", "-g", "8", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
               "-profile:v", "high", "-level:v", "4.0", sys.argv[1]]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        render(encoder.stdin)
    sys.exit(encoder.returncode)
