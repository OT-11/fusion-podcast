# Fusion: CT x Molecular Imaging

A private learning podcast. Feed: https://ot-11.github.io/fusion-podcast/feed.xml (unlisted: `itunes:block` keeps it out of Apple's directory).

- `episodes/` MP3s and `episodes.json` (titles, summaries, sources)
- `scripts/` episode scripts (`SPEAKER: line`, `[sting]`, `[theme]`, `[drone]`, `[beat 1.2]`, `[theme_out]`)
- `tools/` the pipeline

## Voices (current: Chatterbox, free)
Owen wants human-sounding voices at no cost. Each line is voiced by Chatterbox (ResembleAI, open source) cloning a reference clip in `tools/voices/` (Maya af_heart, Eli am_michael, Nadia af_kore, Reid bm_george, all made with Kokoro). Inline `[tags]` raise or lower expressiveness.
1. `uv venv --python 3.11 cb && VIRTUAL_ENV=cb uv pip install chatterbox-tts 'setuptools<81'` (Hugging Face hosts incl. us.aws.cdn.hf.co must be allowed).
2. `HF_HUB_DISABLE_XET=1 cb/bin/python tools/cb_lines.py scripts/epNN.txt /tmp/lines` (about 3.7x realtime on 4 CPU cores; cached per line, so it resumes).
3. `VOICE_DIR=/tmp/lines python3 tools/render.py scripts/epNN.txt /tmp/lexicon.txt /tmp/epNN.wav` mixes music and stings.

### Paid alternative (unused)
Human voices come from ElevenLabs Eleven v3 (Text to Dialogue): `python3 tools/render_eleven.py scripts/epNN.txt /tmp/epNN.wav`. The key is a Network secret on `api.elevenlabs.io` (header `xi-api-key`); the proxy adds it, so no key is in code. Inline tags like `[laughs]`, `[jumping in]`, `[sighs]` direct the performance; dashes mark interruptions. Chunks are cached in `.cache/eleven/` so reruns only pay for changed text. `--dry` checks the script without calling the API.

The free fallback is Kokoro (`render.py`, steps below), which strips the tags.

## Make an episode (Kokoro fallback)
1. `pip install sherpa-onnx numpy pillow`; download `kokoro-multi-lang-v1_0.tar.bz2` from the sherpa-onnx `tts-models` release and unpack it to `/home/user/tts/` (path is set in `render.py` and `lexgen.py`).
2. Write `scripts/epNN.txt`. Fact-check every number against a source; add sources to `episodes.json`.
3. `sed 's/-/ /g' scripts/epNN.txt > /tmp/x.txt && python3 tools/lexgen.py /tmp/x.txt /tmp/lexicon.txt` (adds missing words; Kokoro silently skips unknown words, so the list of missing words must be empty).
4. `python3 tools/render.py scripts/epNN.txt /tmp/lexicon.txt /tmp/epNN.wav`
5. `ffmpeg -i /tmp/epNN.wav -af loudnorm=I=-16:TP=-1.5:LRA=11 -ar 44100 -ac 1 -b:a 96k episodes/epNN.mp3`
6. Add the entry to `episodes.json`, run `python3 tools/build_feed.py`, commit, push to main.

Cast: Maya (host, product lens), Eli (physicist, intellectually honest, states confidence), Nadia (clinician, patient stakes), Reid (steelmans both sides then lands). Voices are set in CAST in render_eleven.py (ElevenLabs) and render.py (Kokoro).
