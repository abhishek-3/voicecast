"""voicecast: give it one voice (a few short clips, one per mood) and a script; it speaks every line in that voice with the right mood.

  python voicecast.py script.txt --voices voices --out out            a whole script (model loads once)
  python voicecast.py --voice luna --mood excited --text "Wait, wait, wait. Look!" --out line.wav
  python voicecast.py --selftest                                      no model needed

Voices:  voices/<name>/<mood>.wav   (6-10 s each, clean speech; neutral.wav is required, other moods are optional and fall back to neutral)
Script:  one line each,  name (mood): text      e.g.   luna (excited): Wait, wait, wait. Look at that!
         The mood is optional; lines starting with # are skipped.

The speech engine is Chatterbox (Resemble AI, MIT). This file is the layer on top of it:
  1. mood by reference: each line is cloned from the clip recorded in that mood, so the delivery carries the mood
  2. filler joining: "Wait, wait, wait." -> "Wait-wait-wait," so repeated fillers run together instead of stopping after each word
  3. pause limits: silent gaps are capped per mood
  4. take picking (--takes N): makes N takes and keeps the one whose pitch is closest to the reference clip
  5. loudness is matched to the reference clip
Only clone voices you own or have permission to use."""
import argparse, os, re, sys, time
import numpy as np, soundfile as sf, librosa

# mood: (exaggeration, cfg_weight, longest silent gap in seconds). Exaggeration above 0.8 only raised the pitch in tests, so nothing here goes higher.
MOODS = {"neutral": (0.5, 0.5, 0.25), "happy": (0.7, 0.6, 0.22), "excited": (0.8, 0.7, 0.20), "surprised": (0.8, 0.6, 0.22), "annoyed": (0.6, 0.5, 0.22),
         "angry": (0.7, 0.5, 0.22), "sad": (0.4, 0.4, 0.40), "sleepy": (0.35, 0.3, 0.40), "thinking": (0.4, 0.4, 0.40), "shy": (0.4, 0.4, 0.35),
         "curious": (0.5, 0.5, 0.25)}


def join_fillers(text):
    """Immediate repeats of one short word are joined: 'No, no, no. Look' -> 'No-no-no, look'; 'Ooh, ooh, Luna!' -> 'Ooh-ooh, Luna!'."""
    def fix(m):
        run = "-".join(re.findall(r"[A-Za-z']+", m.group("run")))
        if m.group("end") == ".":  # a full stop after the run would bring the pause back
            return run + ", " + m.group("rest").lower()
        return run + m.group("end") + " " + m.group("rest")
    return re.sub(r"(?P<run>\b(?P<w>[A-Za-z']{1,6})(?:\s*,\s*(?P=w)\b)+)(?P<end>[.,!?])\s*(?P<rest>\S)", fix, text, flags=re.I)


def voiced(y, sr):
    return librosa.effects.split(y, top_db=38, frame_length=1024, hop_length=128)


def tighten(y, sr, max_gap, tail=0.15):
    """Keep every spoken stretch; shorten each silent gap to max_gap by cutting its middle with a 10 ms crossfade. Ends with a short silent tail."""
    iv = voiced(y, sr); f = int(0.01 * sr); out = [y[max(0, iv[0][0] - f):iv[0][1]]]
    for a, b in zip(iv[:-1], iv[1:]):
        g = y[a[1]:b[0]]; keep = int(max_gap * sr)
        if len(g) > keep + 2 * f:
            h, t = g[:keep // 2 + f].copy(), g[-(keep - keep // 2):].copy(); r = np.linspace(0, 1, f, dtype=np.float32)
            h[-f:] *= 1 - r; t[:f] = t[:f] * r + h[-f:]; g = np.concatenate([h[:-f], t])
        out += [g, y[b[0]:b[1]]]
    return np.concatenate(out + [y[iv[-1][1]:iv[-1][1] + f], np.zeros(int(tail * sr), np.float32)]).astype(np.float32)


def loudness(y, sr):
    return float(np.sqrt(np.mean(np.concatenate([y[a:b] for a, b in voiced(y, sr)]) ** 2)))


def pitch(y, sr):
    """Median pitch in Hz and pitch swing in semitones (5th to 95th percentile)."""
    f0, v, _ = librosa.pyin(y, fmin=70, fmax=700, sr=sr)
    f = f0[v & ~np.isnan(f0)]
    if len(f) < 10:
        return 0.0, 0.0
    return float(np.median(f)), float(12 * np.log2(np.percentile(f, 95) / np.percentile(f, 5)))


def score(take, sr, ref_pitch):
    """Lower is closer to the reference clip: semitones off in median pitch, plus half the difference in pitch swing."""
    med, swing = pitch(take, sr)
    if not med or not ref_pitch[0]:
        return 99.0
    return abs(12 * np.log2(med / ref_pitch[0])) + 0.5 * abs(swing - ref_pitch[1])


def reference(voices, voice, mood):
    d = os.path.join(voices, voice)
    for m in (mood, "neutral"):
        p = os.path.join(d, m + ".wav")
        if os.path.exists(p):
            return p, m
    sys.exit(f"voice '{voice}': no {mood}.wav and no neutral.wav in {d}")


def parse_script(path):
    lines = []
    for n, raw in enumerate(open(path, encoding="utf-8"), 1):
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        m = re.match(r"^([\w-]+)\s*(?:\(([\w-]+)\))?\s*:\s*(.+)$", raw)
        assert m, f"{path} line {n}: expected  name (mood): text   got  {raw[:60]}"
        lines.append((m.group(1).lower(), (m.group(2) or "neutral").lower(), m.group(3)))
    return lines


_engine = None


def synth(text, ref, ex, cfg, seed):
    """The only place that touches the speech engine: text + reference clip -> mono float32 audio, sample rate."""
    global _engine
    import torch
    if _engine is None:
        from chatterbox.tts import ChatterboxTTS
        _engine = ChatterboxTTS.from_pretrained(device="cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    wav = _engine.generate(text, audio_prompt_path=ref, exaggeration=ex, cfg_weight=cfg)
    return wav.squeeze().cpu().numpy().astype(np.float32), _engine.sr


def say(voices, voice, mood, text, out, takes=1):
    ref, used = reference(voices, voice, mood)
    ex, cfg, gap = MOODS.get(mood, MOODS["neutral"])
    r, rsr = sf.read(ref); r = (r if r.ndim == 1 else r.mean(1)).astype(np.float32)
    ref_pitch = pitch(r, rsr) if takes > 1 else (0.0, 0.0)
    best = None
    for seed in range(1, takes + 1):
        y, sr = synth(join_fillers(text), ref, ex, cfg, seed)
        s = score(y, sr, ref_pitch) if takes > 1 else 0.0
        if best is None or s < best[0]:
            best = (s, y, sr, seed)
    s, y, sr, seed = best
    y = tighten(y, sr, gap)
    y = 0.95 * np.tanh(y * loudness(r, rsr) / loudness(y, sr) / 0.95)  # match the reference loudness, soft limit
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    sf.write(out, y, sr, subtype="PCM_16")
    return dict(out=out, seconds=round(len(y) / sr, 1), ref_mood=used, take=seed, score=round(s, 1))


def selftest():
    assert join_fillers("Wait, wait, wait. Sunlight is nice.") == "Wait-wait-wait, sunlight is nice."
    assert join_fillers("Ooh, ooh, Luna! Look!") == "Ooh-ooh, Luna! Look!"
    assert join_fillers("No, no! Stop.") == "No-no! Stop." and join_fillers("I think, I know.") == "I think, I know."
    sr = 24000; t = np.arange(sr // 2) / sr; tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    y = np.concatenate([tone, np.zeros(sr, np.float32), tone])  # two half-second tones, one second apart
    z = tighten(y, sr, 0.2, tail=0.15)
    gap = (voiced(z, sr)[1][0] - voiced(z, sr)[0][1]) / sr
    assert 0.15 < gap < 0.27, gap
    assert abs(len(z) / sr - 1.35) < 0.08, len(z) / sr
    med, _ = pitch(tone, sr); assert abs(med - 220) < 5, med
    assert score(tone, sr, (220.0, 0.0)) < 0.5 < score(tone, sr, (330.0, 0.0))
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.txt"); open(p, "w", encoding="utf-8").write("# c\nluna (excited): Hi: there\npip: Hello\n")
        assert parse_script(p) == [("luna", "excited", "Hi: there"), ("pip", "neutral", "Hello")]
    print("SELFTEST_OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Speak a script in a cloned voice, one mood clip per emotion.")
    ap.add_argument("script", nargs="?"); ap.add_argument("--voices", default="voices"); ap.add_argument("--out", default="out")
    ap.add_argument("--voice"); ap.add_argument("--mood", default="neutral"); ap.add_argument("--text")
    ap.add_argument("--takes", type=int, default=1, help="takes per line; the one closest in pitch to the reference clip is kept")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.script:
        for i, (voice, mood, text) in enumerate(parse_script(a.script), 1):
            t0 = time.time(); r = say(a.voices, voice, mood, text, os.path.join(a.out, f"{i:03d}_{voice}_{mood}.wav"), a.takes)
            print("LINE_OK", r, "%.0fs" % (time.time() - t0), flush=True)
    else:
        assert a.voice and a.text, "give a script file, or --voice and --text"
        print("LINE_OK", say(a.voices, a.voice, a.mood, a.text, a.out if a.out.endswith(".wav") else os.path.join(a.out, "line.wav"), a.takes))
