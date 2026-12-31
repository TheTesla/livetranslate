"""Strittige Stellen prüfen: Was versteht Cohere bei ANDEREN Sprechern desselben Satzes? (GPU, ~2 min)"""
import sys,csv,io,re,tarfile,collections
sys.path[:0]=['.','tools']
from error_classes import *; import numpy as np, soundfile as sf
from livetranslate.asr.cohere_step import load_cohere
C=ROOT/'testaudio/fleurs_download'; rows=collections.defaultdict(list)
for r in csv.reader((C/'test.tsv').open(),delimiter='\t',quoting=csv.QUOTE_NONE): rows[r[2]].append(r[1])
ref=(ROOT/'testaudio/fleurs_holdout.txt').read_text().strip(); M=['cohere2','qwen3asr','parakeet','canary']
rt=norm(digits(ref)).split(); T=[norm(digits(' '.join(w.text for w in load('fleurs_holdout',m)))) for m in M]; h=T[0].split()
sent=[]; 
for s in rows:
    if s in ref: sent.append((norm(digits(s)),s))
has=lambda t,w: re.search(rf"\b{re.escape(' '.join(w))}\b",t)
items=[]
for op,i,j,k,l in difflib.SequenceMatcher(None,rt,h,autojunk=False).get_opcodes():
    if op=='equal' or canon(rt[i:j])==canon(h[k:l]): continue
    if all(has(t,rt[max(0,i-1):i]+h[k:l]+rt[j:j+1]) for t in T):
        s=[x for x in sent if has(x[0],rt[max(0,i-3):j+3])] or [x for x in sent if has(x[0],rt[max(0,i-3):j])] or [x for x in sent if has(x[0],rt[i:j+3])]
        items.append((rt[max(0,i-1):i],rt[i:j],h[k:l],rt[j:j+1],s[0][1] if s else None))
m=load_cohere(); ses=m.session(n_threads=4); need={f for it in items if it[4] for f in rows[it[4]]}; hyp={}; aud={}
with tarfile.open(C/'test.tar.gz') as t:
    for x in t:
        n=x.name.split('/')[-1]
        if n in need:
            a,_=sf.read(io.BytesIO(t.extractfile(x).read()),dtype='float32'); aud[n]=a; hyp[n]=norm(digits(ses.run(a,language='de').text))
c=collections.Counter()
for L,r,hh,R,s in items:
    if not s: v='Satz nicht gefunden'
    else:
        o=[hyp[f] for f in rows[s]]; a=sum(bool(has(x,L+r+R)) for x in o); b=sum(bool(has(x,L+hh+R)) for x in o)
        v=('anderer Sprecher ergibt Referenztext' if a else 'nur diese Lesart' if len(o)>1 else 'nur eine Aufnahme'); 
        print(' '.join(L),r,'->',hh,' '.join(R),'| Aufnahmen',len(o),'wie Referenz',a,'wie Modelle',b)
    c[v]+=max(len(r),len(hh))
print(c)
try:
    f=next(iter(aud)); print('Vokabular:',ses.run(aud[f],language='de',vocabulary=['Pohutukawa','Nyiragongo']).text[:80])
except Exception as e: print('Vokabular:',type(e).__name__,e)
