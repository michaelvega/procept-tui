# Load test against a running procept-tui server (run with .procept/pyenv/bin/python on the server).
# usage: stress.py N:PROMPT_TOKENS:OUTPUT_TOKENS ...   random token ids (defeats prefix cache)
import asyncio, aiohttp, os, random, sys, time, json, subprocess, collections
KEY = open(os.environ.get('PROCEPT_HOME', os.path.join(os.path.dirname(__file__), '..', '.procept')) + '/api_key').read().strip()
H = {"Authorization": "Bearer " + KEY}
B = "http://127.0.0.1:8000"
def prom(t, n): return sum(float(l.split()[-1]) for l in t.splitlines() if l.startswith(n + "{"))
async def level(s, n, p, o):
    pk = collections.defaultdict(float); done = False
    async def mon():
        while not done:
            try:
                async with s.get(B + "/metrics", headers=H, timeout=aiohttp.ClientTimeout(total=5)) as r: t = await r.text()
                for k, m in (("run","vllm:num_requests_running"),("wait","vllm:num_requests_waiting"),("kv","vllm:kv_cache_usage_perc")): pk[k] = max(pk[k], prom(t, m))
                pk["preempt"] = prom(t, "vllm:num_preemptions_total")
                g = subprocess.run("nvidia-smi --query-gpu=memory.used,temperature.gpu,power.draw --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.split(",")
                for k, v in zip(("mem","temp","watt"), g): pk[k] = max(pk[k], float(v))
            except Exception: pass
            await asyncio.sleep(1)
    async def one():
        t = time.time(); first = None; tok = 0
        body = {"model": "qwen3.8-flash-next-nvfp4", "prompt": [random.randrange(1000, 90000) for _ in range(p)], "max_tokens": o, "ignore_eos": True, "stream": True}
        try:
            async with s.post(B + "/v1/completions", json=body, headers=H) as r:
                if r.status != 200: return ("HTTP %d %s" % (r.status, (await r.text())[:200]),)
                async for line in r.content:
                    if line.startswith(b"data: {"):
                        if b'"error"' in line[:20]: return ("stream error " + line[:200].decode(),)
                        first = first or time.time() - t; tok += 1
            return (None, first, time.time() - t, tok) if tok else ("empty reply",)
        except Exception as e: return (type(e).__name__ + " " + str(e)[:150],)
    m = asyncio.create_task(mon()); t0 = time.time()
    res = await asyncio.gather(*[one() for _ in range(n)]); wall = time.time() - t0; done = True; await m
    ok = [r for r in res if r[0] is None]; errs = collections.Counter(r[0] for r in res if r[0])
    try:
        async with s.get(B + "/health", timeout=aiohttp.ClientTimeout(total=10)) as r: alive = r.status == 200
    except Exception: alive = False
    ft = sorted(r[1] for r in ok)
    out = dict(n=n, prompt=p, output=o, ok=len(ok), failed=n-len(ok), wall_s=round(wall,1), out_tps=round(len(ok)*o/wall), in_tps=round(len(ok)*p/wall),
      per_req_tps=round(sum(o/max(r[2]-r[1],1e-3) for r in ok)/len(ok),1) if ok else 0, first_tok_p50=round(ft[len(ft)//2],1) if ft else None, first_tok_max=round(ft[-1],1) if ft else None,
      peak_running=int(pk["run"]), peak_waiting=int(pk["wait"]), peak_kv_pct=round(pk["kv"]*100), preemptions_total=int(pk["preempt"]), peak_mem_MiB=int(pk["mem"]), peak_temp=int(pk["temp"]), peak_watt=int(pk["watt"]), alive=alive)
    if errs: out["errors"] = errs.most_common(3)
    print(json.dumps(out), flush=True); return alive
async def main():
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=240)) as s:
        for a in sys.argv[1:]:
            if not await level(s, *map(int, a.split(":"))): print("SERVER DIED"); break
asyncio.run(main())
