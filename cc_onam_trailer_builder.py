# cc_onam_trailer_builder.py
# Render a 60s 'CC Onam 2025' trailer from local assets using MoviePy.
# Install deps: pip install moviepy pillow numpy imageio-ffmpeg
from PIL import Image as _PILImage
if not hasattr(_PILImage, "ANTIALIAS"):
    try:
        _PILImage.ANTIALIAS = _PILImage.Resampling.LANCZOS
    except Exception:
        _PILImage.ANTIALIAS = _PILImage.LANCZOS
import os, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy.editor import VideoFileClip, ImageClip, CompositeVideoClip, vfx, AudioClip, AudioFileClip

# ---- CONFIG ----
VIDEO_IN = "/mnt/data/CC_Onam_2025_trailer.mp4"
MUSIC_OUT = "/mnt/data/cc_onam_fun_bg_music.mp3"
PREVIEW_OUT = "/mnt/data/CC_Onam_2025_trailer_FUN_preview.mp4"
FULL_OUT = "/mnt/data/CC_Onam_2025_trailer_FUN_full.mp4"

TARGET_H = 480        # downscale height for speed (keeps aspect)
FPS = 24
VOL = 0.9             # music final volume (0..1)

# ---- Helper: Safe font ----
def safe_font(size: int):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        try:
            return ImageFont.truetype(p, size)
        except:
            pass
    return ImageFont.load_default()

# ---- Helper: gradient text image with outline + shadow ----
def fun_text_rgba(text, w, h, fontsize=64, palette=("yellow","magenta"),
                  outline=6, shadow=(4,4), all_caps=True):
    if all_caps:
        text = text.upper()
    img = Image.new("RGBA", (w, h), (0,0,0,0))
    draw = ImageDraw.Draw(img)
    font = safe_font(fontsize)
    # measure
    bbox = draw.textbbox((0,0), text, font=font)
    tw, th = bbox[2]-bbox[0], bbox[3]-bbox[1]
    x = (w - tw)//2
    y = (h - th)//2 - int(0.05*h)

    # text mask for gradient fill
    mask = Image.new("L", (tw, th), 0)
    mdraw = ImageDraw.Draw(mask)
    # outline via stroke (Pillow >=8)
    mdraw.text((0,0), text, font=font, fill=255)

    # gradient fill
    grad = Image.new("RGBA", (tw, th), (0,0,0,0))
    gpx = grad.load()
    c1 = (255, 230, 30, 255) if palette[0]=="yellow" else (0,255,255,255)
    c2 = (230, 50, 140, 255) if palette[1]=="magenta" else (0,200,255,255)
    for j in range(th):
        t = j / max(1,(th-1))
        r = int(c1[0]*(1-t) + c2[0]*t)
        g = int(c1[1]*(1-t) + c2[1]*t)
        b = int(c1[2]*(1-t) + c2[2]*t)
        for i in range(tw):
            gpx[i,j] = (r,g,b,255)
    # composite: shadow, outline, gradient
    # shadow
    if shadow:
        sx, sy = shadow
        draw.text((x+sx, y+sy), text, font=font, fill=(0,0,0,120))
    # outline
    for dx, dy in [(-outline,0),(outline,0),(0,-outline),(0,outline),
                   (-outline,-outline),(outline,-outline),(-outline,outline),(outline,outline)]:
        draw.text((x+dx, y+dy), text, font=font, fill=(0,0,0,220))
    # fill
    img.alpha_composite(grad, (x, y), mask)

    return np.array(img)

# ---- Helper: create animated text clip (pop-in + gentle bounce) ----
def fun_text_clip(text, size, duration, palette=("yellow","magenta"), fontsize=64, y_shift=0):
    w,h = size
    rgba = fun_text_rgba(text, w, h, fontsize=fontsize, palette=palette)
    base = ImageClip(rgba).set_duration(duration)
    # add vertical shift
    base = base.set_position(("center", h//2 + y_shift))

    # scale pop-in at start, bounce via set_position
    def scale_func(t):
        # 0->1 easing overshoot
        if t < 0.3:
            s = 0.6 + 0.4*(t/0.3)  # from 0.6 to 1.0
        else:
            s = 1.0 + 0.02*np.sin(2*np.pi*1.5*(t-0.3)) * np.exp(-2*(t-0.3))
        return s
    pop = base.fx(vfx.resize, lambda t: scale_func(t))

    def pos_func(t):
        # gentle bounce up/down
        dy = int(8*np.sin(2*np.pi*1.2*t) * np.exp(-1.3*t))
        return ("center", h//2 + y_shift + dy)
    pop = pop.set_position(pos_func)
    return pop

# ---- Music generator: upbeat, 110 BPM, layered synth with simple drums ----
def make_music(total_dur=60.0, sr=44100, bpm=110.0):
    t = np.linspace(0, total_dur, int(sr*total_dur), endpoint=False)

    # chord progression (in Hz) Am (A3=220), F (F3=174.61), C (C3=130.81), G (G3=196)
    # We’ll build bass + pad + pluck + clicky drums
    def note(hz): return 2*np.pi*hz*t
    # sections length in bars (1 bar = 60/bpm * 4 beats)
    bar = 60.0/bpm * 4
    prog = [220.00, 174.61, 130.81, 196.00]  # A, F, C, G
    # Build per-sample chord root along timeline
    root = np.zeros_like(t)
    for i in range(len(prog)):
        start = int(i*bar*sr)
        end = int((i+1)*bar*sr)
        root[start:end] = prog[i]
    # loop progression
    cycle_len = int(4*bar*sr)
    for i in range(len(t)):
        root[i] = prog[(i // int(bar*sr)) % 4]

    # Bass: square-ish (add harmonics) with sidechain envelope
    bass = 0.25*np.sign(np.sin(note(root/2)))
    # Pad: triad (root, +3rd, +5th) smooth
    third = root * (2**(3/12))
    fifth = root * (2**(7/12))
    pad = 0.08*(np.sin(note(root)) + np.sin(note(third)) + np.sin(note(fifth)))
    # Pluck arpeggio
    arp_rate = 8  # Hz
    arp = 0.06*np.sin(2*np.pi*(root*2 + 0.001*np.sin(2*np.pi*arp_rate*t))*t) * (0.5+0.5*np.sin(2*np.pi*1.0*t))

    # Simple drums: kick (exponential sine), snare (noise burst), hat (short noise)
    kick = np.zeros_like(t)
    for n in range(int(total_dur/(60.0/bpm))+2):
        tt = int(n*(60.0/bpm)*sr)
        if tt >= len(t): break
        klen = int(0.18*sr)
        tt_end = min(tt+klen, len(t))
        tau = np.linspace(0, (tt_end-tt)/sr, tt_end-tt, endpoint=False)
        kick[tt:tt_end] += 0.9*np.sin(2*np.pi*(120*(1-3*tau))*tau) * np.exp(-8*tau)

    snare = np.zeros_like(t)
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(len(t))*0.15
    for n in range(int(total_dur/(60.0/bpm))+2):
        # 2nd and 4th beat
        beat_time = n*(60.0/bpm)
        for off in [0.5, 1.5, 2.5, 3.5]:
            tt = int((beat_time + off*(60.0/bpm)/4)*sr)
            if tt >= len(t): break
            slen = int(0.08*sr)
            snare[tt:tt+slen] += noise[tt:tt+slen] * np.hanning(slen)

    hat = np.zeros_like(t)
    for n in range(int(total_dur*8)):  # 8th notes
        tt = int(n*(60.0/bpm)/2*sr/2)
        if tt >= len(t): break
        hlen = int(0.03*sr)
        hat[tt:tt+hlen] += (rng.standard_normal(hlen)*0.05) * np.hanning(hlen)

    music = bass + pad + arp + kick + snare + hat
    # gentle sidechain-like dip on beats
    for n in range(int(total_dur/(60.0/bpm))+2):
        tt = int(n*(60.0/bpm)*sr)
        if tt >= len(t): break
        win = int(0.25*sr)
        if tt+win <= len(t):
            music[tt:tt+win] *= np.linspace(0.85,1.0,win)

    # normalize
    mx = np.max(np.abs(music)) + 1e-9
    music = VOL * (music / mx)
    return t, music

# ---- Load source video ----
if not os.path.exists(VIDEO_IN):
    raise FileNotFoundError(f"Video not found at {VIDEO_IN}")

src = VideoFileClip(VIDEO_IN)
# downscale for speed
scale = TARGET_H / src.h
bg = src.fx(vfx.resize, scale) if src.h != TARGET_H else src
W, H = bg.w, bg.h
dur = bg.duration

# ---- Build fun text overlays at key moments (relative timings) ----
# Schedule: (start_frac, dur, text, palette, fontsize, y_shift)
schedule = [
    (0.06, 2.8, "Crystal Cove Presents", ("yellow","magenta"), 44, -int(H*0.28)),
    (0.12, 3.8, "CC ONAM 2025", ("yellow","magenta"), 78, -int(H*0.22)),
    (0.28, 3.2, "Onam Sadhya • Pookalam • Performances", ("cyan","cyan"), 38, int(H*0.30)),
    (0.46, 2.8, "Culture that brings us together.", ("yellow","magenta"), 40, int(H*0.28)),
    (0.65, 3.4, "Families • Friends • Staff", ("cyan","cyan"), 40, int(H*0.30)),
    (0.88, 3.6, "JOIN THE CELEBRATION!", ("yellow","magenta"), 64, -int(H*0.12)),
]

overlays = []
for frac, d, txt, pal, fs, y in schedule:
    start = max(0, dur*frac)
    clip = fun_text_clip(txt, (W,H), d, palette=pal, fontsize=fs, y_shift=y).set_start(start)
    overlays.append(clip)

final = CompositeVideoClip([bg, *overlays]).set_duration(dur)

# ---- Music: generate & attach; also export as MP3 for you to download ----
sr = 44100
t, music = make_music(total_dur=dur, sr=sr, bpm=110.0)
audio_clip = AudioClip(lambda tt: np.interp(tt, t, music), duration=dur, fps=sr)

# write the music to an mp3 you can download
tmp_audio = AudioClip(lambda tt: np.interp(tt, t, music), duration=dur, fps=sr)
tmp_audio.write_audiofile(MUSIC_OUT, fps=sr, bitrate="192k")

# set audio onto final video
final = final.set_audio(AudioFileClip(MUSIC_OUT))

# ---- Export preview (first 20s) for immediate download ----
preview = final.subclip(0, min(20, dur))
preview.write_videofile(PREVIEW_OUT, fps=FPS, codec="libx264", audio_codec="aac",
                        ffmpeg_params=["-preset","ultrafast","-crf","23"])

# ---- Try full export (may be slow; if it runs out of time here, you already have music + preview) ----
try:
    final.write_videofile(FULL_OUT, fps=FPS, codec="libx264", audio_codec="aac",
                          ffmpeg_params=["-preset","ultrafast","-crf","23"])
except Exception as e:
    print("Full export skipped or failed due to runtime constraints:", e)

(PREVIEW_OUT, MUSIC_OUT)