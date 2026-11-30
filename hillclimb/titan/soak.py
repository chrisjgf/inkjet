"""soak.py: concurrent long-context requests + short chats; all must succeed with exact needle retrieval."""
import json,sys,time,threading,urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,"."); from bench import Server, document
srv=Server({"base_url":"http://127.0.0.1:8011","model":"inkling-2-mini","temperature":1.0,"extra_body":{"reasoning_effort":"none"}})
def long(i, toks):
    p,codes=document(toks, seed=100+i); r=srv.chat(p,256,temperature=0.0)
    return f"long{i} {r['prompt_tokens']} tok ttft {r['ttft']:.0f}s retrieval {sum(c in r['text'] for c in codes)}/{len(codes)}"
def short(i):
    r=srv.chat("Write a haiku about rivers, number %d."%i,128); return f"short{i} ok {r['completion_tokens']} tok wall {r['wall']:.1f}s"
plan=[lambda i=i,t=t: long(i,t) for i,t in enumerate(eval(sys.argv[1]))]+[lambda i=i: short(i) for i in range(int(sys.argv[2]))]
t=time.monotonic()
with ThreadPoolExecutor(len(plan)) as ex:
    for f in [ex.submit(fn) for fn in plan]:
        try: print(f.result(), flush=True)
        except Exception as e: print("FAIL", repr(e)[:200], flush=True)
print(f"total {time.monotonic()-t:.0f}s")
