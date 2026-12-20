import torch, soundfile as sf, time
from qwen_tts import Qwen3TTSModel
torch.set_num_threads(4)
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.float32)
V = {
 'MAYA': ("Okay, so here's the thing. I've been thinking about this all week, and honestly? I think we've been asking the wrong question.",
          "A warm, bright American woman in her thirties, a podcast host. Energetic, curious and friendly, natural conversational delivery with lively intonation, like she is smiling while talking."),
 'ELI': ("Right, and this is the part I love. Because once you see it, you can't unsee it. The whole thing is just one equation.",
          "An enthusiastic American male physicist in his forties, mid-pitched, warm and slightly nerdy, speaks with excitement and genuine wonder, natural conversational rhythm."),
 'SAM': ("Look, I've been in that reading room at three in the morning. When the call comes in, you don't have time to think. You just move.",
          "A calm, deep-voiced American male doctor in his fifties, low and resonant, grounded and serious, measured pace with natural warmth, conversational."),
 'REID': ("Hold on. Let me push back on that, because I think the strongest version of the other side is actually pretty convincing.",
          "A dry-witted, confident man in his forties with a slightly raspy baritone, a debater, skeptical and sharp but friendly, natural conversational speech."),
}
for k,(t,ins) in V.items():
    t0=time.time(); w,sr=m.generate_voice_design(text=t, language="English", instruct=ins)
    sf.write(f'tools/voices_qwen/{k}.wav', w[0], sr); open(f'tools/voices_qwen/{k}.txt','w').write(t)
    print(k, len(w[0])/sr, 's in', round(time.time()-t0), 's', flush=True)
