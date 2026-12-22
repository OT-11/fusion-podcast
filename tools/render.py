# Renders a Coincidence episode script into a mixed WAV.
# python3 render.py <script.txt> <lexicon.txt> <out.wav> [max_lines]
# "[cut]" at the start of a line makes it interrupt the line before.
# "{Chapter title}" marks a chapter; "[drone heart]" adds a soft heartbeat to the bed.
# Script lines: "SPEAKER: text", "[sting]", "[theme]", "[theme_out]", "[drone]" (bed until next sting), "[beat 1.2]".
import sys, os, re, random, wave
import numpy as np, sherpa_onnx as so

SR = 24000
D = '/home/user/tts/kokoro-multi-lang-v1_0/'
CAST = {'MAYA': (3, 1.10, 1.00), 'ELI': (16, 1.04, 1.05), 'NADIA': (21, 1.03, 1.00), 'REID': (26, 1.05, 1.05), 'SAM': (17, 1.03, 1.05)}  # sid, speed, gain
rng = random.Random(7)
t = np.arange(int(SR * 12)) / SR

def env(n, a=0.01, r=0.2):
    e = np.ones(n); na, nr = int(a * SR), int(r * SR)
    e[:na] = np.linspace(0, 1, na); e[-nr:] *= np.linspace(1, 0, nr); return e

def saw(f, dur, det=0.004):
    tt = np.arange(int(dur * SR)) / SR; out = 0
    for d in (-det, 0, det):
        ph = (tt * f * (1 + d)) % 1.0; out = out + (2 * ph - 1)
    return out / 3

def lowpass(x, k):
    c = np.cumsum(np.concatenate([np.zeros(k), x])); return (c[k:] - c[:-k]) / k

def note(n): return 440 * 2 ** ((n - 69) / 12)

def kick(dur=0.45):
    tt = np.arange(int(dur * SR)) / SR
    f = 45 + 110 * np.exp(-tt * 28); ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-tt * 9)

def hat(dur=0.06):
    n = int(dur * SR); x = np.random.default_rng(1).standard_normal(n)
    x = x - lowpass(x, 4); return x * np.exp(-np.arange(n) / SR * 60) * 0.25

CHORDS = [[57, 60, 64], [53, 57, 60], [48, 52, 55], [55, 59, 62]]  # Am F C G
def theme(bars=4, bar=2.0, outro=False):
    n = int(bars * bar * SR) + SR * 2; x = np.zeros(n)
    for b in range(bars):
        ch = CHORDS[b % 4]; s0 = int(b * bar * SR)
        pad = sum(saw(note(m), bar + 0.3) for m in ch) / 3
        pad = lowpass(pad, 18) * env(len(pad), 0.25, 0.4) * 0.22
        x[s0:s0 + len(pad)] += pad
        for i in range(8):  # eighth-note bass pulse
            f = note(ch[0] - 12 - (12 if b % 2 else 0) + (12 if i % 4 == 3 else 0))
            p = lowpass(saw(f, bar / 8 * 0.9), 10) * env(int(bar / 8 * 0.9 * SR), 0.005, 0.08) * 0.32
            k = s0 + int(i * bar / 8 * SR); x[k:k + len(p)] += p
        for i in range(4):
            kk = kick(); k = s0 + int(i * bar / 4 * SR); x[k:k + len(kk)] += kk * 0.55
            h = hat(); k2 = k + int(bar / 8 * SR); x[k2:k2 + len(h)] += h
        # lead motif: A C E D over the first two bars
        if b < 2 or outro:
            for j, m in enumerate([69, 72, 76, 74] if b % 2 == 0 else [72, 71, 67, 69]):
                tone = np.sin(2 * np.pi * note(m) * np.arange(int(0.45 * SR)) / SR)
                tone = (tone + 0.3 * np.sin(4 * np.pi * note(m) * np.arange(len(tone)) / SR)) * env(len(tone), 0.01, 0.3) * 0.16
                k = s0 + int(j * bar / 4 * SR); x[k:k + len(tone)] += tone
    x[-int(2.5 * SR):] *= np.linspace(1, 0, int(2.5 * SR))
    return x

def sting():
    rise_n = int(0.7 * SR); r = np.random.default_rng(2).standard_normal(rise_n)
    r = (r - lowpass(r, 3)) * np.linspace(0, 1, rise_n) ** 2 * 0.18
    hit = kick(0.9) * 0.7
    ch = sum(lowpass(saw(note(m), 1.4), 8) for m in [57, 64, 69, 72]) / 4 * env(int(1.4 * SR), 0.005, 1.2) * 0.3
    ch *= np.exp(-np.arange(len(ch)) / SR * 2.2)
    out = np.zeros(rise_n + len(ch)); out[:rise_n] += r; out[rise_n:rise_n + len(hit)] += hit; out[rise_n:] += ch
    return out

def drone(dur):
    n = int(dur * SR); tt = np.arange(n) / SR
    x = (np.sin(2 * np.pi * 55 * tt) + 0.5 * np.sin(2 * np.pi * 82.4 * tt) + 0.3 * np.sin(2 * np.pi * 110.3 * tt)) * 0.06
    x *= 0.7 + 0.3 * np.sin(2 * np.pi * 0.1 * tt)
    return x * env(n, 1.5, 1.5)

def heartbeat(dur, bpm=58):
    # soft lub-dub that fades in under a cold open ("[drone heart]")
    n = int(dur * SR); out = np.zeros(n + SR); step = 60 / bpm
    def thump(f, g):
        tt = np.arange(int(0.16 * SR)) / SR
        return np.sin(2 * np.pi * f * tt) * np.exp(-tt * 28) * np.minimum(tt / 0.008, 1) * g
    for k in range(int(dur / step)):
        for off, f, g in ((0, 52, 0.30), (0.32, 66, 0.20)):
            i = int((k * step + off) * SR); x = thump(f, g); out[i:i + len(x)] += x
    return out[:n] * env(n, 3.0, 1.0)

def tts_engine(lexicon):
    cfg = so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(kokoro=so.OfflineTtsKokoroModelConfig(
        model=D + 'model.onnx', voices=D + 'voices.bin', tokens=D + 'tokens.txt', data_dir=D + 'espeak-ng-data',
        lexicon=lexicon, lang='en-us'), num_threads=4), max_num_sentences=1)
    return so.OfflineTts(cfg)

def clean(text):
    text = re.sub(r'\[[^\]]*\]', '', text)  # ElevenLabs performance tags
    text = text.replace('-', ' ').replace('?!', '!').replace('"', '')
    return re.sub(r'\s+', ' ', text).strip()

def main():
    script, lexicon, out = sys.argv[1:4]; maxl = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
    tts = None if os.environ.get('VOICE_DIR') else tts_engine(lexicon)
    items = [l.strip() for l in open(script) if l.strip() and not l.startswith('#')][:maxl]
    voice, music, chapters = [], [], []  # (start sample, array)
    pos = 0.0; prev = None; bed_start = None
    for it in items:
        if it.startswith('['):
            cue = it.strip('[]').split()
            if cue[0] == 'beat': pos += float(cue[1]); continue
            if cue[0] == 'drone': bed_start = pos; heart = 'heart' in cue; pos += 2.0; continue
            if bed_start is not None:
                music.append((int(bed_start * SR), drone(pos - bed_start + 1.0)))
                if heart: music.append((int(bed_start * SR), heartbeat(pos - bed_start)))
                bed_start = None
            if cue[0] == 'sting':
                s = sting(); music.append((int((pos + 0.15) * SR), s)); pos += 0.15 + 0.7 + 0.9; prev = None
            elif cue[0] == 'theme':
                th = theme(); music.append((int(pos * SR), th)); pos += 6.3; prev = None
                duck_from = pos
                music.append(('duck', duck_from, len(th) / SR - 6.3))
            elif cue[0] == 'theme_out':
                pos += 0.6; th = theme(outro=True); music.append((int(pos * SR), th)); pos += len(th) / SR
            continue
        if it.startswith('{'): chapters.append((pos, it.strip('{}'))); continue  # chapter marker
        who, _, text = it.partition(':'); who = who.strip()
        sid, speed, gain = CAST[who]
        text = clean(text)
        sp = speed + (0.05 if '!' in text else 0)
        vd = os.environ.get('VOICE_DIR')
        if vd:  # lines voiced by cb_lines.py (Chatterbox); key is over the raw line text, tags included
            import hashlib, soundfile
            raw = it.partition(':')[2].strip()
            a = soundfile.read(os.path.join(vd, hashlib.sha1(f'{who}|{raw}'.encode()).hexdigest()[:16] + '.wav'), dtype='float32')[0]
            a = a[np.argmax(np.abs(a) > 0.01):len(a) - np.argmax(np.abs(a[::-1]) > 0.01)]  # trim silence
        else:
            g = tts.generate(text, sid=sid, speed=sp)
            a = np.array(g.samples, dtype=np.float32)
        if len(a) == 0: print('EMPTY:', text, file=sys.stderr); continue
        a = a / (np.sqrt(np.mean(a ** 2)) + 1e-9) * 0.08 * gain
        gap = 0.0 if prev is None else (0.32 if prev == who else rng.uniform(0.10, 0.28))
        if '[cut]' in it and prev is not None: gap = -0.22  # interrupts the line before
        pos += gap
        voice.append((int(pos * SR), a)); pos += len(a) / SR; prev = who
    if bed_start is not None: music.append((int(bed_start * SR), drone(pos - bed_start + 1.0)))
    n = int((pos + 1.0) * SR)
    v = np.zeros(n, np.float32); m = np.zeros(n, np.float32)
    for s, a in voice: v[s:s + len(a)] += a[:max(0, n - s)]
    ducks = [x for x in music if x[0] == 'duck']
    for x in music:
        if x[0] == 'duck': continue
        s, a = x; a = a.astype(np.float32).copy()
        for _, df, dl in ducks:  # theme under the opening lines: fade to -16 dB
            if abs(s / SR + 6.3 - df) < 0.01:
                i = int(6.3 * SR); fall = int(0.8 * SR)
                g = np.ones(len(a)); g[i:i + fall] = np.linspace(1, 0.16, fall)[:len(g[i:i + fall])]; g[i + fall:] = 0.16
                a *= g
        m[s:s + len(a)] += a[:max(0, n - s)]
    mix = v + m * 0.55
    mix = mix / (np.max(np.abs(mix)) + 1e-9) * 0.9
    w = wave.open(out, 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype(np.int16).tobytes()); w.close()
    if chapters:  # ffmpeg metadata file, so podcast apps show chapters
        ends = [c[0] for c in chapters[1:]] + [n / SR]
        with open(out + '.chapters', 'w') as f:
            f.write(';FFMETADATA1\n')
            for (s, title), e in zip(chapters, ends):
                f.write(f'[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(s * 1000)}\nEND={int(e * 1000)}\ntitle={title}\n')
    print(f'{out}: {n / SR / 60:.1f} min, {len(voice)} lines')

if __name__ == '__main__':
    main()
