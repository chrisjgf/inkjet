"""step.py LABEL: pure decode rate, fixed 512 tokens (ignore_eos), temperature 0, 4 reps after 1 warm-up; median."""
import json,sys,time,statistics,urllib.request
B="http://127.0.0.1:8011/v1/chat/completions"
def go():
    body={"model":"inkling-2-mini","messages":[{"role":"user","content":"Write a long essay about rivers."}],"max_tokens":512,"temperature":0.0,"ignore_eos":True,"reasoning_effort":"none","stream":True,"stream_options":{"include_usage":True}}
    t0=time.monotonic(); first=None; u=None
    for line in urllib.request.urlopen(urllib.request.Request(B,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})):
        s=line.decode().strip()
        if not s.startswith("data:") or s.endswith("[DONE]"): continue
        e=json.loads(s[5:])
        if e.get("usage"): u=e["usage"]
        if first is None and e.get("choices"): first=time.monotonic()
    return (u["completion_tokens"]-1)/(time.monotonic()-first)
go(); r=[round(go(),2) for _ in range(4)]
print(sys.argv[1], "median", statistics.median(r), r)
