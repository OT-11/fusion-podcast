# Voices each script line with Qwen3-TTS (Apache 2.0, free), cloning each character from tools/voices_qwen/<NAME>.wav + .txt.
# Owen picked Qwen3 by ear over VibeVoice, Dia2 and Chatterbox (2026-12-20). The references were made with qwen_design.py.
# <venv>/bin/python tools/qwen_lines.py <script.txt> <cache_dir> [first_line] [n_lines]
# Writes <cache_dir>/<key>.wav per line, keyed exactly like render.py, so render.py mixes them unchanged. Skips lines already done.
import sys, os, re, hashlib, subprocess, time
import torch, soundfile as sf
from qwen_tts import Qwen3TTSModel
torch.set_num_threads(int(os.environ.get('THREADS', '4')))
DEVICE = os.environ.get('DEVICE') or ('cuda:0' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'voices_qwen') + '/'
def key(who, text): return hashlib.sha1(f'{who}|{text}'.encode()).hexdigest()[:16]
def main():
    script, cache = sys.argv[1:3]; a = int(sys.argv[3]) if len(sys.argv) > 3 else 0; n = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
    os.makedirs(cache, exist_ok=True)
    lines = [l.strip() for l in open(script) if l.strip() and l[0] not in '#[{']
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map=DEVICE,
                                      dtype=getattr(torch, os.environ.get('DTYPE', 'float32' if DEVICE == 'cpu' else 'bfloat16')))
    # Lines of similar length are voiced together (BATCH at a time), which is much faster than one by one.
    prompts, todo = {}, []
    for i, l in enumerate(lines[a:a + n], a):
        who, _, raw = l.partition(':'); who = who.strip(); raw = raw.strip()
        p = os.path.join(cache, key(who, raw) + '.wav')
        if os.path.exists(p) or any(p == x[3] for x in todo): continue
        if who not in prompts:
            prompts[who] = m.create_voice_clone_prompt(ref_audio=REF + who + '.wav', ref_text=open(REF + who + '.txt').read().strip())[0]
        todo.append((i, who, raw, p, re.sub(r'\s+', ' ', re.sub(r'\[[^\]]*\]', '', raw)).strip()))
    todo.sort(key=lambda x: len(x[4])); B = int(os.environ.get('BATCH', '1'))
    for b in range(0, len(todo), B):
        part = todo[b:b + B]; t0 = time.time()
        # the codec makes 12.5 tokens a second; the cap stops a runaway line
        wavs, sr = m.generate_voice_clone(text=[x[4] for x in part], language=["English"] * len(part),
                                          voice_clone_prompt=[prompts[x[1]] for x in part],
                                          max_new_tokens=60 + int(max(len(x[4]) for x in part) * 1.6))
        for (i, who, raw, p, _), w in zip(part, wavs):
            if '[slow]' in raw:  # the clone model ignores tags, so number lines are stretched afterwards (same pitch)
                sf.write(p + '.tmp.wav', w, sr)
                subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', p + '.tmp.wav', '-af', 'atempo=0.9', p + '.out.wav'], check=True)
                os.replace(p + '.out.wav', p); os.remove(p + '.tmp.wav')
            else: sf.write(p, w, sr)
        print(f'{b + len(part)}/{len(todo)} [{DEVICE}] {sum(len(w) for w in wavs) / sr:.1f}s audio in {time.time() - t0:.0f}s', flush=True)
main()
