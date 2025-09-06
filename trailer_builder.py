# cc_onam_trailer_builder.py
# CC Onam 2025 — 60s trailer builder
# Install: pip install moviepy pillow==9.5.0 numpy imageio-ffmpeg
# (Pillow 10+ removed ANTIALIAS; we patch below for safety.)

# ---- Pillow>=10 compatibility patch ----
from PIL import Image as _PILImage
if not hasattr(_PILImage, "ANTIALIAS"):
    try:
        _PILImage.ANTIALIAS = _PILImage.Resampling.LANCZOS
    except Exception:
        _PILImage.ANTIALIAS = _PILImage.LANCZOS
# ---------------------------------------

import os, glob, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from moviepy.editor import (
    VideoFileClip, ImageClip, CompositeVideoClip,
    concatenate_videoclips, vfx, AudioClip, AudioFileClip, ColorClip
)

# ============ CONFIG ============
MEDIA_DIR   = "/Users/abhiramnambiar/Downloads/Images:Videos"   # put your media here
MUSIC_OUT   = "/Users/abhiramnambiar/Desktop/Abhiram/CC-Onam-2025/cc_onam_fun_bg_music.mp3"
PREVIEW_OUT = "/Users/abhiramnambiar/Desktop/Abhiram/CC-Onam-2025/CC_Onam_2025_trailer_FUN_preview.mp4"
FULL_OUT    = "/Users/abhiramnambiar/Desktop/Abhiram/CC-Onam-2025/CC_Onam_2025_trailer_FUN_full.mp4"

FPS = 24
VOL = 0.9
TOTAL_DURATION = 60.0
TRANSITION = 0.6  # crossfade seconds

# Output canvas: "auto" | "landscape" | "vertical" | "square"
OUTPUT_MODE = "square"
RESOLUTIONS = {
    "landscape": (1280, 720),
    "vertical" : (1080, 1920),
    "square"   : (1080, 1080),
}

# ============ FONTS & TEXT ============
def safe_font(size:int):
    for p in [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Times.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        try: return ImageFont.truetype(p, size)
        except: pass
    return ImageFont.load_default()

def fun_text_rgba(text, w, h, fontsize=64, palette=("yellow","magenta"),
                  outline=6, shadow=(4,4), all_caps=True):
    if all_caps: text = text.upper()
    img = Image.new("RGBA", (w, h), (0,0,0,0))
    draw = ImageDraw.Draw(img)
    font = safe_font(fontsize)
    bbox = draw.textbbox((0,0), text, font=font)
    tw, th = bbox[2]-bbox[0], bbox[3]-bbox[1]
    x = (w - tw)//2
    y = (h - th)//2 - int(0.05*h)

    # gradient fill
    grad = Image.new("RGBA", (tw, th), (0,0,0,0))
    gpx = grad.load()
    c1 = (255, 230, 30, 255) if palette[0]=="yellow" else (0,255,255,255)
    c2 = (230, 50, 140, 255) if palette[1]=="magenta" else (0,200,255,255)
    for j in range(th):
        t = j/max(1,(th-1))
        r = int(c1[0]*(1-t)+c2[0]*t); g = int(c1[1]*(1-t)+c2[1]*t); b = int(c1[2]*(1-t)+c2[2]*t)
        for i in range(tw): gpx[i,j] = (r,g,b,255)

    # shadow + outline + fill
    if shadow:
        sx, sy = shadow
        draw.text((x+sx, y+sy), text, font=font, fill=(0,0,0,120))
    for dx,dy in [(-outline,0),(outline,0),(0,-outline),(0,outline),
                  (-outline,-outline),(outline,-outline),(-outline,outline),(outline,outline)]:
        draw.text((x+dx, y+dy), text, font=font, fill=(0,0,0,220))
    img.alpha_composite(grad, (x, y))
    return np.array(img)

def fun_text_clip(text, size, duration, palette=("yellow","magenta"), fontsize=64, y_shift=0):
    w,h = size
    rgba = fun_text_rgba(text, w, h, fontsize=fontsize, palette=palette)
    base = ImageClip(rgba).set_duration(duration).set_position(("center", h//2 + y_shift))
    def scale_func(t):
        if t < 0.25: return 0.6 + 0.4*(t/0.25)
        return 1.0 + 0.02*np.sin(2*np.pi*1.4*(t-0.25))*np.exp(-2*(t-0.25))
    pop = base.fx(vfx.resize, lambda t: scale_func(t))
    def pos_func(t):
        dy = int(8*np.sin(2*np.pi*1.1*t) * np.exp(-1.3*t))
        return ("center", h//2 + y_shift + dy)
    return pop.set_position(pos_func)

# ============ MUSIC ============
def make_music(total_dur=60.0, sr=44100, bpm=110.0, vol=0.9):
    t = np.linspace(0, total_dur, int(sr*total_dur), endpoint=False)
    bar = 60.0/bpm * 4
    prog = [220.00, 174.61, 130.81, 196.00]  # A, F, C, G
    root = np.zeros_like(t)
    for i in range(len(t)):
        root[i] = prog[(i // int(bar*sr)) % 4]
    bass  = 0.22*np.sign(np.sin(2*np.pi*(root/2)*t))
    third = root * (2**(3/12)); fifth = root * (2**(7/12))
    pad   = 0.08*(np.sin(2*np.pi*root*t)+np.sin(2*np.pi*third*t)+np.sin(2*np.pi*fifth*t))
    rng = np.random.default_rng(7)
    hats = np.zeros_like(t)
    for n in range(int(total_dur*8)):
        tt = int(n*(60.0/bpm)/2*sr/2)
        if tt >= len(t): break
        hlen = int(0.03*sr); hlen = min(hlen, len(t)-tt)
        hats[tt:tt+hlen] += (rng.standard_normal(hlen)*0.05) * np.hanning(hlen)
    music = bass + pad + hats
    music /= (np.max(np.abs(music)) + 1e-9)
    return t, vol*music

# ============ MEDIA HELPERS ============
def correct_video_rotation(v: VideoFileClip):
    rot = getattr(v, "rotation", 0)
    if rot in (90, -270):  v = v.rotate(-90)
    elif rot in (270, -90): v = v.rotate(90)
    elif rot in (180, -180): v = v.rotate(180)
    return v

def image_clip_from_file(path: str, duration: float):
    # correct EXIF orientation (iPhone etc.)
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    arr = np.array(img.convert("RGB"))
    return ImageClip(arr).set_duration(duration)

def choose_output_mode(file_list):
    if OUTPUT_MODE != "auto":
        return OUTPUT_MODE
    portraits = 0; landscapes = 0
    for p in file_list:
        try:
            if p.lower().endswith((".mp4",".mov",".avi",".m4v")):
                v = VideoFileClip(p)
                w,h = v.w, v.h
                v.close()
            else:
                with Image.open(p) as im:
                    im = ImageOps.exif_transpose(im)
                    w,h = im.size
            if h >= w: portraits += 1
            else: landscapes += 1
        except Exception:
            pass
    return "vertical" if portraits > landscapes else "landscape"

def fit_contain_with_pillars(clip, out_w, out_h, bg_color=(0,0,0)):
    scale = min(out_w/clip.w, out_h/clip.h)
    fitted = clip.resize(scale)
    # Pad to exact size without stretching
    return fitted.on_color(size=(out_w, out_h), color=bg_color, col_opacity=1, pos=("center","center"))

# ============ LOAD & TIMELINE ============
def build_timeline(media_dir: str, out_size=(1280,720), total_dur=60.0, transition=0.6):
    files = sorted(
        glob.glob(os.path.join(media_dir, "*.*")),
        key=lambda x: x.lower()
    )
    images = [f for f in files if f.lower().endswith((".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff"))]
    videos = [f for f in files if f.lower().endswith((".mp4",".mov",".avi",".m4v",".mkv"))]

    if not images and not videos:
        raise FileNotFoundError(f"No media found in {media_dir}")

    # fair timing per asset (videos get a bit more)
    total_files = len(images) + len(videos)
    if total_files == 0: raise ValueError("No valid media files")
    base = total_dur / (len(images) + 1.5*len(videos))

    out_w, out_h = out_size
    timeline = []
    t_cursor = 0.0

    # First videos, then images (you can change this ordering)
    sequence = [(p, "video") for p in videos] + [(p, "image") for p in images]

    for idx, (path, kind) in enumerate(sequence):
        try:
            if kind == "video":
                v = VideoFileClip(path)
                v = correct_video_rotation(v)
                dur = min(v.duration, base*1.5)
                v = v.subclip(0, dur)
                v = fit_contain_with_pillars(v, out_w, out_h, bg_color=(0,0,0))
                clip = v
            else:
                imc = image_clip_from_file(path, duration=base)
                imc = fit_contain_with_pillars(imc, out_w, out_h, bg_color=(0,0,0))
                clip = imc

            if idx == 0:
                clip = clip.set_start(t_cursor)
                t_cursor += clip.duration
                timeline.append(clip)
            else:
                # Crossfade-in the new clip over the previous one
                start = max(0.0, t_cursor - transition)
                clip = clip.set_start(start).crossfadein(transition)
                t_cursor = start + clip.duration
                timeline.append(clip)
        except Exception as e:
            print(f"Warning: skipping {path}: {e}")
            continue

    # Composite timeline and clamp duration
    canvas = CompositeVideoClip(timeline, size=(out_w, out_h))
    return canvas.subclip(0, min(total_dur, canvas.duration))

# ============ OVERLAYS ============
def add_overlays(bg: CompositeVideoClip):
    W,H = bg.w, bg.h; dur = bg.duration
    schedule = [
        (0.06, 2.8, "Crystal Cove Presents", ("yellow","magenta"), 44, -int(H*0.28)),
        (0.12, 3.8, "CC ONAM 2025", ("yellow","magenta"), 78, -int(H*0.22)),
        (0.28, 3.2, "Onam Sadhya • Pookalam • Performances", ("cyan","cyan"), 38, int(H*0.30)),
        (0.46, 2.8, "Culture that brings us together.", ("yellow","magenta"), 40, int(H*0.28)),
        (0.65, 3.4, "Families • Friends • Staff", ("cyan","cyan"), 40, int(H*0.30)),
        (0.88, 3.6, "JOIN THE CELEBRATION!", ("yellow","magenta"), 64, -int(H*0.12)),
    ]
    overlays=[]
    for frac, d, txt, pal, fs, y in schedule:
        start = max(0, dur*frac)
        overlays.append(fun_text_clip(txt, (W,H), d, palette=pal, fontsize=fs, y_shift=y).set_start(start))
    return CompositeVideoClip([bg, *overlays], size=(W,H)).set_duration(dur)

# ============ MAIN ============
def main():
    if not os.path.exists(MEDIA_DIR):
        raise FileNotFoundError(f"Media directory not found: {MEDIA_DIR}")

    all_files = sorted(glob.glob(os.path.join(MEDIA_DIR, "*.*")))
    mode = choose_output_mode(all_files)
    out_size = RESOLUTIONS[mode]
    print(f"[INFO] Output mode: {mode}  size: {out_size[0]}x{out_size[1]}")

    bg = build_timeline(MEDIA_DIR, out_size=out_size, total_dur=TOTAL_DURATION, transition=TRANSITION)
    final = add_overlays(bg)

    # Music
    sr = 44100
    t, music = make_music(total_dur=final.duration, sr=sr, bpm=110.0, vol=VOL)
    # write MP3 you can download/share
    AudioClip(lambda tt: np.interp(tt, t, music), duration=final.duration, fps=sr).write_audiofile(
        MUSIC_OUT, fps=sr, bitrate="192k"
    )
    final = final.set_audio(AudioFileClip(MUSIC_OUT).subclip(0, final.duration))

    # Quick 20s preview for fast iteration
    preview = final.subclip(0, min(20, final.duration))
    preview.write_videofile(PREVIEW_OUT, fps=FPS, codec="libx264", audio_codec="aac",
                            ffmpeg_params=["-preset","ultrafast","-crf","23"])

    # Full render
    final.write_videofile(FULL_OUT, fps=FPS, codec="libx264", audio_codec="aac",
                          ffmpeg_params=["-preset","faster","-crf","21"])

if __name__ == "__main__":
    main()
