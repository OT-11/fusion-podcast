# Builds extra lexicon lines for words the Kokoro lexicon lacks (plurals, past tense, names, acronyms).
import re, sys
LEX='/home/user/tts/kokoro-multi-lang-v1_0/lexicon-us-en.txt'
lex={}
for l in open(LEX):
    w,_,p=l.rstrip('\n').partition(' '); lex.setdefault(w,p)
MANUAL={"hounsfield":"h ˈ W n s f ˌ i l d","osman":"ˈ ɑ z m ə n","beyer":"b ˈ I ə ɹ","townsend":"t ˈ W n z ɛ n d",
 "hopkins":"h ˈ ɑ p k ɪ n z","nadia":"n ˈ ɑ d i ə","reid":"ɹ ˈ i d","non":"n ˈ ɑ n","quantitation":"k w ˌ ɑ n t ə t ˈ A ʃ ə n",
 "vol":"v ˈ ɑ l","restaged":"ɹ ˌ i s t ˈ A ʤ d","maya":"m ˈ I ə","eli":"ˈ i l I","dixon":"d ˈ ɪ k s ə n","zurich":"z ˈ ʊ ɹ ɪ k",
 "samarin":"s ə m ˈ ɑ ɹ ɪ n","ct":"s ˌ i t ˈ i","suv":"ˌ ɛ s j ˌ u v ˈ i","suvs":"ˌ ɛ s j ˌ u v ˈ i z","pet":"p ˈ ɛ t","spect":"s p ˈ ɛ k t",
 "mri":"ˌ ɛ m ˌ ɑ ɹ ˈ I","nac":"ˌ ɛ n ˌ A s ˈ i","fdg":"ˌ ɛ f d ˌ i ʤ ˈ i","kev":"k ˌ A ˌ i v ˈ i","mu":"m j ˈ u","ups":"ˈ ʌ p s"}
VL=set('ptkfθ'); SIB=set(['s','z','ʃ','ʒ','ʧ','ʤ'])
def last(p): return p.split()[-1].replace('ˈ','').replace('ˌ','')
def brit(w): return re.sub(r'tre(s?)$',r'ter\1',w).replace('paediatric','pediatric').replace('colour','color').replace('tumour','tumor').replace('favourite','favorite')
def look(w):
    if w in MANUAL: return MANUAL[w]
    if w in lex: return lex[w]
    b=brit(w)
    if b!=w and look(b): return look(b)
    for suf in ("'s","s"):
        if w.endswith(suf) and len(w)>3:
            base=w[:-len(suf)]
            for cand in (base, base[:-1] if base.endswith('e') and suf=='s' and w.endswith('es') else None, base[:-1]+'y' if w.endswith('ies') else None):
                if cand and cand!=w and (p:=look(cand) if cand!=base[:-1]+'y' else look(w[:-3]+'y')):
                    if w.endswith('ies'): return p+' z'
                    if cand!=base: return p+' ɪ z'
                    e=last(p); return p+(' ɪ z' if e in SIB else ' s' if e in VL else ' z')
    if w.endswith('ed') and len(w)>4:
        for base in (w[:-1], w[:-2], w[:-3] if w[-3]==w[-4] else None):
            if base and (p:=look(base)):
                e=last(p); return p+(' ɪ d' if e in 'td' else ' t' if e in VL|{'s','ʃ','ʧ'} else ' d')
    if w.endswith('ing') and len(w)>5:
        for base in (w[:-3], w[:-3]+'e'):
            if (p:=look(base)): return p+' ɪ ŋ'
    if w.startswith('re') and (p:=look(w[2:])): return 'ɹ ˌ i '+p
    return None
def words(text):
    out=set()
    for l in text.splitlines():
        if not l or l[0] in '#[': continue
        for w in re.findall(r"[A-Za-z][A-Za-z']*", l.split(':',1)[-1]): out.add(w.lower().strip("'"))
    return out
if __name__=='__main__':
    ws=words(open(sys.argv[1]).read()); extra={}; miss=[]
    for w in sorted(ws):
        if w in lex and w not in MANUAL: continue
        p=look(w)
        if p: extra[w]=p
        else: miss.append(w)
    open(sys.argv[2],'w').write(open(LEX).read().rstrip('\n')+'\n'+''.join(f'{k} {v}\n' for k,v in extra.items()))
    print('extra',len(extra),'missing',miss); print({k:extra[k] for k in list(extra)[:12]})
