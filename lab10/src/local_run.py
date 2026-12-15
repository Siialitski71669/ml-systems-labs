"""Exercise the ASGI interface without a network socket."""
import asyncio
import json
import time
import numpy as np
from monitor import check
from service import ROOT, app


def encode(x):
    return json.dumps({"image": x.tolist()}).encode()


async def request(body=None, expected=200):
    path = "/health" if body is None else "/predict"
    scope = dict(type="http", asgi={"version":"3.0","spec_version":"2.4"},
                 method="GET" if body is None else "POST", path=path,
                 scheme="http", http_version="1.1", query_string=b"",
                 headers=[(b"content-type", b"application/json")])
    sent = False
    messages = []

    async def receive():
        nonlocal sent
        if sent:
            await asyncio.Event().wait()
        sent = True
        return {"type":"http.request","body":body or b""}

    async def send(message):
        messages.append(message)

    start = time.perf_counter()
    await app(scope, receive, send)
    ms = (time.perf_counter()-start)*1000
    assert messages[0]["status"] == expected, messages
    data = json.loads(b"".join(m.get("body", b"") for m in messages))
    if body is None:
        assert data["ready"]
    elif expected == 200:
        p = data["probabilities"]
        assert len(p)==10 and min(p)>=0 and abs(sum(p)-1)<1e-5
    else:
        assert data["detail"]
    return ms


async def run():
    images = np.load(ROOT / "tests/fixed.npz")["images"] / 255
    async with app.router.lifespan_context(app):
        await request()
        for body in [b"{", b"{}", encode(images[0,:27]), encode(images[0]+1)]:
            await request(body, 400)
        events = []
        for shift in [0, .2]:
            for x in images[:500]:
                await request(encode(np.clip(x+shift,0,1)))
            events.append(dict(check(), shift=shift))
        assert [e["alert"] for e in events] == [False, True]
        (ROOT / "results/alerts.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))
        lines = app.state.log.read_text().splitlines(True)
        (ROOT / "results/requests_sample.jsonl").write_text("".join(lines[-1005:-999]+lines[-2:]))
        bodies = list(map(encode, images))

        async def worker(i, count):
            return [await request(bodies[(i+j)%1000]) for j in range(count)]

        with (ROOT / "results/asgi.csv").open("w") as f:
            print("clients,count,p50_ms,p95_ms,p99_ms",file=f)
            for n in [1,10,50,100]:
                samples = await asyncio.gather(*(worker(i,2000//n) for i in range(n)))
                row = [n, np.size(samples), *np.round(np.percentile(samples,[50,95,99]),3)]
                print(row,flush=True)
                print(*row,sep=",",file=f)


if __name__ == "__main__":
    asyncio.run(run())
