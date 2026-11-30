"""greedy.py OUT: temperature-0 outputs for a fixed prompt panel (+ greedy decode tok/s), saved to OUT json."""
import json,sys,time,urllib.request
sys.path.insert(0,"."); from bench import PROMPTS
B="http://127.0.0.1:8011/v1/chat/completions"; out=[]
for p in PROMPTS + ["What is 17*23? Answer with the number only.", "List the first 10 prime numbers."]:
    body={"model":"inkling-2-mini","messages":[{"role":"user","content":p}],"max_tokens":400,"temperature":0.0,"reasoning_effort":"none"}
    t=time.monotonic(); r=json.load(urllib.request.urlopen(urllib.request.Request(B,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"}))); dt=time.monotonic()-t
    m=r["choices"][0]["message"]; out.append({"p":p[:40],"text":(m.get("reasoning_content") or m.get("reasoning") or "")+"|"+(m.get("content") or ""),"ct":r["usage"]["completion_tokens"],"tps":round(r["usage"]["completion_tokens"]/dt,1)})
json.dump(out,open(sys.argv[1],"w"),indent=1); print([o["tps"] for o in out])
