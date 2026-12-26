# Glare suppression with threshold-switching devices

Code and input video for the glare-suppression model in "A graphene interlayer redistributes oxygen vacancies and suppresses Joule heating in NbOx threshold-switching memristors".

The I–V curve and oscillation frequency of a device set how strongly the bright veil around light sources is removed from a night-time road video.

## Install

Python 3.10 or later:

```
pip install -r requirements.txt
```

## Use

```
python glare_suppression.py input_video_part1.mkv input_video_part2.mkv -o output.mp4 --iv device.csv --frequency 5.42
```

- `--iv`: the forward I–V sweep of the device at 275 K, as a CSV file with one header line and two columns, voltage (V) and current (any unit). In the paper it comes from the finite-element model described in Methods, with the parameters in Supplementary Table 1.
- `--frequency`: the oscillation frequency of the device in MHz (Fig. 5b; 3.58 without graphene, 5.42 with 6 nm graphene).

A single image works the same way: `python glare_suppression.py input.png -o output.png --iv device.csv --frequency 5.42`

## Model

1. Decode sRGB to linear RGB and take the minimum of the three channels, M(x,y), clipped at 0.60.
2. Average-pool M by 4, apply a 7 × 7 morphological opening and three 7 × 7 mean filters, upsample bilinearly, and take the pixel-wise minimum with M. The result is the spatial reference map B(x,y).
3. Map B to the equivalent driving voltage, V_drive = 64B (in volts).
4. J(V) is the cumulative integral of the forward I–V sweep divided by (end-point current × 64 V). Beyond the end of the sweep (1.0 V in the paper) it is extended linearly with the end-point current.
5. The suppression term is s = 3.5 × 0.05 µs × f × J(V_drive), where f is the oscillation frequency.
6. The output is RGB_out = (RGB_in − s)/(1 − s) in linear RGB, encoded back to sRGB.

## Input video

`input_video_part1.mkv` and `input_video_part2.mkv` hold frames 0–85 and 86–171 of the input video without compression loss (1280 × 720 pixels, 24 frames per second).

The video is taken from [On the Road: Foggy Ljubljana](https://commons.wikimedia.org/wiki/File:On_the_Road-_Foggy_Ljubljana.webm) by Renato Lozinšek, licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). It was adapted by selecting 172 frames from 646 s onwards.
