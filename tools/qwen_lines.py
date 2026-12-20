# Voices each script line with Qwen3-TTS (Apache 2.0, free), cloning each character from tools/voices_qwen/<NAME>.wav + .txt.
# Owen picked Qwen3 by ear over VibeVoice, Dia2 and Chatterbox (2026-12-20). The references were made with qwen_design.py.
# <venv>/bin/python tools/qwen_lines.py <script.txt> <cache_dir> [first_line] [n_lines]
# Writes <cache_dir>/<key>.wav per line, keyed exactly like render.py, so render.py mixes them unchanged. Skips lines already done.
import sys, os, re, hashlib, time
import torch, soundfile as sf
from qwen_tts import Qwen3TTSModel
torch.set_num_threads(int(os.environ.get('THREADS', '4')))
DEVICE = os.environ.get('DEVICE') or ('cuda:0' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'voices_qwen') + '/'
def key(who, text): return hashlib.sha1(f'{who}|{text}'.encode()).hexdigest()[:16]
def main():
    script, cache = sys.argv[1:3]; a = int(sys.argv[3]) if len(sys.argv) > 3 else 0; n = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
    os.makedirs(cache, exist_ok=True)
    lines = [l.strip() for l in open(script) if l.strip() and l[0] not in '#[']
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map=DEVICE,
                                      dtype=torch.float32 if DEVICE == 'cpu' else torch.bfloat16)
    for i, l in enumerate(lines[a:a + n], a):
        who, _, raw = l.partition(':'); who = who.strip(); raw = raw.strip()
        p = os.path.join(cache, key(who, raw) + '.wav')
        if os.path.exists(p): continue
        text = re.sub(r'\s+', ' ', re.sub(r'\[[^\]]*\]', '', raw)).strip()
        t0 = time.time()
        w, sr = m.generate_voice_clone(text=text, language="English", ref_audio=REF + who + '.wav',
                                       ref_text=open(REF + who + '.txt').read().strip())
        sf.write(p, w[0], sr)
        print(f'{i} {who} [{DEVICE}] {len(w[0]) / sr:.1f}s audio in {time.time() - t0:.0f}s', flush=True)
main()
