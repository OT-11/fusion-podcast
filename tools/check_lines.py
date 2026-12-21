# Transcribes each voiced line with Whisper and lists lines whose words don't match the script (dropped, added or garbled words).
# <venv with transformers + jiwer>/bin/python tools/check_lines.py <script.txt> <cache_dir> [max_word_error=0.2]
import sys, re, os, hashlib
import torch, soundfile as sf, jiwer
from transformers import pipeline
script, cache = sys.argv[1:3]; lim = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
torch.set_num_threads(int(os.environ.get('THREADS', '4')))
asr = pipeline('automatic-speech-recognition', model='openai/whisper-small.en', device='cpu', chunk_length_s=30)
norm = lambda s: ' '.join(asr.tokenizer.normalize(s).split())  # also turns "forty five percent" into "45%"
bad = 0; part, parts = (int(x) for x in os.environ.get('PART', '0/1').split('/'))  # PART=0/2 and 1/2 split the work
for k, l in enumerate(open(script)):
    if k % parts != part: continue
    l = l.strip()
    if not l or l[0] in '#[{': continue
    who, _, raw = l.partition(':'); who = who.strip(); raw = raw.strip()
    p = os.path.join(cache, hashlib.sha1(f'{who}|{raw}'.encode()).hexdigest()[:16] + '.wav')
    if not os.path.exists(p): continue
    w, sr = sf.read(p, dtype='float32'); text = re.sub(r'\[[^\]]*\]', '', raw).strip()
    heard = asr({'raw': w, 'sampling_rate': sr})['text']
    e = jiwer.wer(norm(text) or 'x', norm(heard) or 'y')
    nums = lambda s: sorted(re.findall(r'\d+(?:\.\d+)?', norm(s)))  # any wrong number is flagged, however small the word error
    if e > lim or nums(text) != nums(heard): bad += 1; print(f'{e:.2f} {os.path.basename(p)} {len(w) / sr:.1f}s {who}\n   SAID  {text}\n   HEARD {heard.strip()}', flush=True)
print(bad, 'lines to look at')
