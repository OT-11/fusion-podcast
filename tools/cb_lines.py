# Voices each script line with Chatterbox (free, open source), cloning each character's timbre from a reference clip.
# /home/user/cb/bin/python cb_lines.py <script.txt> <cache_dir> [first_line] [n_lines]
# Writes <cache_dir>/<key>.wav (24 kHz) per line; key = line_key(who, text) as in render.py. Skips lines already done.
import sys, os, re, hashlib, time
import torch, torchaudio as ta
from chatterbox.tts import ChatterboxTTS
torch.set_num_threads(4)
DEVICE = os.environ.get('DEVICE') or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'voices') + '/'
BUILTIN = set()  # NADIA uses ref af_kore (Owen picked 2026-12-16)
HOT = {'excited', 'energetic', 'shocked', 'laughs', 'laughing', 'jumping in', 'fast', 'emphatic', 'incredulous', 'stunned',
       'delighted', 'eager', 'dramatic', 'surprised', 'realizing', 'groans', 'mock offended', 'teasing', 'playful', 'proudly'}
COOL = {'slow', 'quietly', 'slowly', 'serious', 'hesitant', 'dry', 'sighs', 'reluctantly', 'thinking', 'wry', 'warmly'}
def key(who, text): return hashlib.sha1(f'{who}|{text}'.encode()).hexdigest()[:16]
def chunks(text, lim=280):
    s = re.split(r'(?<=[.!?])\s+', text); out, cur = [], ''
    for x in s:
        if cur and len(cur) + len(x) > lim: out.append(cur); cur = x
        else: cur = (cur + ' ' + x).strip()
    if cur: out.append(cur)
    return out
def main():
    script, cache = sys.argv[1:3]; a = int(sys.argv[3]) if len(sys.argv) > 3 else 0; n = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
    os.makedirs(cache, exist_ok=True)
    lines = [l.strip() for l in open(script) if l.strip() and l[0] not in '#[{']
    m = ChatterboxTTS.from_pretrained(device=DEVICE)
    import copy; builtin = copy.deepcopy(m.conds) if BUILTIN else None  # Chatterbox's own voice, if any character uses it
    for i, l in enumerate(lines[a:a + n], a):
        who, _, raw = l.partition(':'); who = who.strip(); raw = raw.strip()
        p = os.path.join(cache, key(who, raw) + '.wav')
        if os.path.exists(p): continue
        tags = set(t.lower() for t in re.findall(r'\[([^\]]+)\]', raw))
        text = re.sub(r'\s+', ' ', re.sub(r'\[[^\]]*\]', '', raw)).strip()
        ex = 0.75 if tags & HOT else 0.4 if tags & COOL else 0.55
        if '!' in text: ex = max(ex, 0.7)
        cfg = 0.3 if 'slow' in tags else 0.45  # lower cfg = slower, calmer pacing (numbers)
        t0 = time.time(); parts = []
        for c in chunks(text):
            if who in BUILTIN:
                m.conds = copy.deepcopy(builtin)
                parts.append(m.generate(c, exaggeration=ex, cfg_weight=cfg, temperature=0.8))
            else:
                parts.append(m.generate(c, audio_prompt_path=REF + who + '.wav', exaggeration=ex, cfg_weight=cfg, temperature=0.8))
        wav = torch.cat(parts, dim=-1); ta.save(p, wav, m.sr)
        print(f'{i} {who} [{DEVICE}] {wav.shape[-1] / m.sr:.1f}s audio in {time.time() - t0:.0f}s', flush=True)
main()
