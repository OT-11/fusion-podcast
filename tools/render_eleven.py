# Renders a Fusion episode with ElevenLabs Text to Dialogue (Eleven v3): human-sounding multi-speaker audio.
# python3 tools/render_eleven.py <script.txt> <out.wav> [--dry]
# Auth: a Network secret on api.elevenlabs.io (header xi-api-key) is added by the proxy, or set ELEVENLABS_API_KEY.
# Same script format as render.py; inline [tags] such as [laughs] or [jumping in] are performed by v3.
# Each dialogue chunk (<= ~1800 characters, broken at music cues) is cached in .cache/eleven/ by hash, so a rerun
# only pays for chunks whose text changed.
import sys, os, json, hashlib, subprocess, urllib.request, wave
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render as R
R.SR = SR = 44100

API = 'https://api.elevenlabs.io'
# Preferred stock voices by name (first match wins); fallback ids are ElevenLabs default voices.
CAST = {
    'MAYA':  (['Jessica', 'Sarah', 'Laura'], 'cgSgspJ2msm6clMCkdW9'),
    'ELI':   (['Brian', 'Chris', 'Eric'], 'nPczCjzI2devNBz1zQrb'),
    'NADIA': (['Alice', 'Lily', 'Charlotte'], 'Xb7hH8MSUJpSbSDYk0k2'),
    'REID':  (['George', 'Daniel', 'Bill'], 'JBFqnCBsd6RMkjVDRZzb'),
}
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '.cache', 'eleven')

def req(path, body=None):
    h = {'Content-Type': 'application/json'}
    if os.environ.get('ELEVENLABS_API_KEY'): h['xi-api-key'] = os.environ['ELEVENLABS_API_KEY']
    r = urllib.request.Request(API + path, data=json.dumps(body).encode() if body else None, headers=h, method='POST' if body else 'GET')
    with urllib.request.urlopen(r, timeout=300) as f: return f.read()

def voices():
    ids = {k: v[1] for k, v in CAST.items()}
    try:
        vs = json.loads(req('/v1/voices'))['voices']
        names = {v['name'].split(' ')[0].split('-')[0].strip(): v['voice_id'] for v in vs}
        for k, (prefs, _) in CAST.items():
            for n in prefs:
                if n in names: ids[k] = names[n]; break
    except Exception as e:
        print('voice list unavailable, using default ids:', e, file=sys.stderr)
    return ids

def decode(mp3):
    pcm = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', '-', '-f', 's16le', '-ac', '1', '-ar', str(SR), '-'],
                         input=mp3, capture_output=True, check=True).stdout
    return np.frombuffer(pcm, np.int16).astype(np.float32) / 32768

def dialogue(lines, ids, dry):
    inputs = [{'text': t, 'voice_id': ids[w]} for w, t in lines]
    body = {'inputs': inputs, 'model_id': 'eleven_v3', 'seed': 7}
    key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:20]
    path = os.path.join(CACHE, key + '.mp3')
    if not os.path.exists(path):
        if dry:
            return np.zeros(int(SR * sum(len(t) for _, t in lines) / 15), np.float32)  # ~15 chars/s placeholder
        os.makedirs(CACHE, exist_ok=True)
        mp3 = req('/v1/text-to-dialogue?output_format=mp3_44100_128', body)
        open(path, 'wb').write(mp3)
    return decode(open(path, 'rb').read())

def main():
    script, out = sys.argv[1:3]; dry = '--dry' in sys.argv
    ids = voices() if not dry else {k: v[1] for k, v in CAST.items()}
    items = [l.strip() for l in open(script) if l.strip() and not l.startswith('#')]
    # group lines into chunks broken at cues
    seq, buf = [], []
    def flush():
        if buf: seq.append(('talk', list(buf))); buf.clear()
    for it in items:
        if it.startswith('['): flush(); seq.append(('cue', it.strip('[]').split()))
        else:
            w, _, t = it.partition(':'); t = t.strip()
            if buf and sum(len(x[1]) for x in buf) + len(t) > 1800: flush()
            buf.append((w.strip(), t))
    flush()
    chars = sum(len(t) for k, c in seq if k == 'talk' for _, t in c)
    print(f'{sum(1 for k, _ in seq if k == "talk")} dialogue chunks, {chars} characters', file=sys.stderr)
    voice, music, pos, bed = [], [], 0.0, None
    for k, c in seq:
        if k == 'talk':
            a = dialogue(c, ids, dry); voice.append((int(pos * SR), a)); pos += len(a) / SR + 0.25; continue
        if c[0] == 'beat': pos += float(c[1]); continue
        if c[0] == 'drone': bed = pos; pos += 2.0; continue
        if bed is not None: music.append((int(bed * SR), R.drone(pos - bed + 1.0))); bed = None
        if c[0] == 'sting': music.append((int((pos + 0.15) * SR), R.sting())); pos += 1.75
        elif c[0] == 'theme':
            th = R.theme(); g = np.ones(len(th)); i = int(6.3 * SR); f = int(0.8 * SR)
            g[i:i + f] = np.linspace(1, 0.16, f); g[i + f:] = 0.16
            music.append((int(pos * SR), th * g)); pos += 6.3
        elif c[0] == 'theme_out':
            pos += 0.6; th = R.theme(outro=True); music.append((int(pos * SR), th)); pos += len(th) / SR
    n = int((pos + 1) * SR); v = np.zeros(n, np.float32); m = np.zeros(n, np.float32)
    for s, a in voice: v[s:s + len(a)] += a[:max(0, n - s)]
    for s, a in music: m[s:s + len(a)] += a[:max(0, n - s)].astype(np.float32)
    if np.any(v): v = v / (np.sqrt(np.mean(v[v != 0] ** 2)) + 1e-9) * 0.08
    mix = v + m * 0.55; mix = mix / (np.max(np.abs(mix)) + 1e-9) * 0.9
    w = wave.open(out, 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype(np.int16).tobytes()); w.close()
    print(f'{out}: {n / SR / 60:.1f} min', file=sys.stderr)

if __name__ == '__main__':
    main()
