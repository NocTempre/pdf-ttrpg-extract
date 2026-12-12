"""The service's web page: what runs, what waits, and a few buttons (D121).

Served by the service itself from the standard library. It shows structure
only: names, states, counts, and the line a stage ended on. No book text, no
file of a book, and no key is served, and no button changes a limit on spend.
There is no login, so it is for a home network and not for the internet.
"""

from __future__ import annotations

import ipaddress
import json
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING

from . import paths, store

if TYPE_CHECKING:
    from .service import Service

LOCAL = (".local", ".lan", ".home", ".home.arpa", ".internal")


def _pages(worker: Service, now: dict) -> tuple[int, int] | None:
    """(pages read, pages in the book) while OCR runs."""
    if now.get("stage") != "ocr":
        return None
    if "pages" not in now:
        now["pages"] = len(store.load_blocks(worker.root, now["book"]).page_sizes)
    return sum(1 for _ in paths.ocr_dir(worker.root, now["book"]).glob("page-*.json")), now["pages"]


def state(worker: Service) -> dict:
    now, control, disk = worker.now, worker.control, shutil.disk_usage(worker.root)
    books = []
    for b in list(worker.books):
        skipped = b.alias in control.skip
        shown = "running" if now and now["book"] == b.alias else "left out" if skipped else worker.shown(b)
        books.append({
            "book": b.alias, "pdf": b.pdf.name, "state": shown, "needs_you": b.needs_you or worker.needs.get(b.alias, ""), "notes": "; ".join(b.notes),
            "skipped": skipped, "next": b.alias in control.first,
        })
    try:
        pages = _pages(worker, now)
    except (OSError, ValueError, KeyError):
        pages = None
    return {
        "paused": control.paused, "halt": worker.halt(), "away": [w for w in worker.away.values() if w],
        "now": {"book": now["book"], "stage": now["stage"], "seconds": round(time.time() - now["since"]), "pages": pages} if now else None,
        "books": books, "held_usd": round(worker.purse.held(), 4), "limit_usd": worker.settings.limit_usd,
        "free_gb": round(disk.free / 1e9, 1), "disk_gb": round(disk.total / 1e9, 1),
        "lines": [[time.strftime("%H:%M:%S", time.localtime(t)), line] for t, line in list(worker.lines)[-60:]],
    }


def _near(host: str) -> bool:
    """Whether the page was asked for by an address or a home network's name.
    A page elsewhere that points its own name at this machine is refused."""
    name = host.rsplit(":", 1)[0] if host.count(":") == 1 else host.split("]")[0].lstrip("[")
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return bool(name) and ("." not in name or name.lower().endswith(LOCAL))


def start(worker: Service, port: int, host: str = "0.0.0.0") -> ThreadingHTTPServer:
    """Serve the page from a thread that ends with the process."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, kind: str, body: bytes) -> None:
            self.send_response(code)
            for name, value in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                                ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, value: object) -> None:
            self._send(code, "application/json", json.dumps(value).encode())

        def do_GET(self) -> None:  # noqa: N802
            if not _near(self.headers.get("Host", "")):
                self._json(403, {"error": "open this page by its address"})
            elif self.path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE.encode())
            elif self.path == "/state":
                self._json(200, state(worker))
            else:
                self._json(404, {"error": "no such page"})

        def do_POST(self) -> None:  # noqa: N802
            # Another site's page cannot set this header without being allowed to, and nothing here allows it.
            if not _near(self.headers.get("Host", "")) or self.headers.get("X-Panel") != "1":
                self._json(403, {"error": "refused"})
                return
            try:
                asked = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", "0")), 10_000)))
                worker.control.ask(str(asked["action"]), str(asked.get("book", "")), {b.alias for b in list(worker.books)})
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                self._json(400, {"error": str(error)[:200]})
                return
            self._json(200, state(worker))

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="panel", daemon=True).start()
    return server


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Books</title>
<style>
:root{color-scheme:light dark;--line:light-dark(#d8d8d4,#3a3a38);--soft:light-dark(#f4f4f1,#242423);--quiet:light-dark(#62625c,#a3a39b);--go:light-dark(#1f6f54,#5fc09c);--look:light-dark(#a3480f,#f0a070)}
*{box-sizing:border-box}body{font:15px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1150px;padding:20px}
h1{font-size:21px;margin:0}header,.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
.box{border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin:14px 0}.quiet{color:var(--quiet)}.look{color:var(--look)}
.bar{height:8px;background:var(--soft);border-radius:4px;overflow:hidden;margin:8px 0}.bar i{display:block;height:100%;background:var(--go);transition:width .4s}
button,input,select{font:inherit;padding:5px 11px;border:1px solid var(--line);border-radius:6px;background:var(--soft);color:inherit}button{cursor:pointer}button:hover{border-color:var(--go)}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}td{overflow-wrap:anywhere}td:last-child{white-space:nowrap}td button{padding:2px 8px;font-size:13px;margin-right:4px}
pre{margin:0;max-height:220px;overflow:auto;font-size:13px;white-space:pre-wrap}.wide{overflow-x:auto}
</style></head><body>
<header><h1>Books</h1><div class="row"><button id="pause"></button><button id="again">Try all stopped again</button></div></header>
<div class="box"><div id="now"></div><div class="bar"><i id="nowbar"></i></div><div id="sum" class="quiet"></div><div class="bar"><i id="allbar"></i></div><div id="warn" class="look"></div></div>
<div class="row"><input id="find" placeholder="Find a book" aria-label="Find a book"><select id="which" aria-label="Which books"><option value="">All</option><option value="look">Needs you</option><option value="open">Not done</option><option value="done">Done</option><option value="out">Left out</option></select><span id="count" class="quiet"></span></div>
<div class="wide"><table><thead><tr><th>Book</th><th>File</th><th>State</th><th></th></tr></thead><tbody id="rows"></tbody></table></div>
<div class="box"><b>Log</b><pre id="log"></pre></div>
<script>
const $=id=>document.getElementById(id);let last=null;
const el=(tag,text,cls)=>{const e=document.createElement(tag);if(text)e.textContent=text;if(cls)e.className=cls;return e};
const time=s=>s<60?s+" s":s<3600?Math.floor(s/60)+" min":Math.floor(s/3600)+" h "+Math.floor(s%3600/60)+" min";
async function ask(action,book=""){try{const r=await fetch("/ask",{method:"POST",headers:{"X-Panel":"1","Content-Type":"application/json"},body:JSON.stringify({action,book})});if(r.ok)draw(await r.json())}catch{lost()}}
function lost(){$("warn").textContent="The service does not answer. It may be stopped or restarting."}
function draw(s){last=s;const done=s.books.filter(b=>b.state=="done").length,out=s.books.filter(b=>b.skipped).length,look=s.books.filter(b=>b.needs_you).length,n=s.now;
$("pause").textContent=s.paused?"Resume":"Pause";
$("now").textContent=n?`${n.book}: ${n.stage}, ${time(n.seconds)}${n.pages?`, page ${n.pages[0]} of ${n.pages[1]}`:""}${s.paused?" (pauses after this step)":""}`:s.paused?"Paused":"Nothing is running";
$("nowbar").style.width=n&&n.pages?100*n.pages[0]/Math.max(1,n.pages[1])+"%":"0";
$("sum").textContent=`${done} of ${s.books.length-out} done, ${look} need you, ${out} left out. Spent or out: $${s.held_usd.toFixed(2)} of $${s.limit_usd.toFixed(2)}. Disk: ${s.free_gb} of ${s.disk_gb} GB free.`;
$("allbar").style.width=100*done/Math.max(1,s.books.length-out)+"%";
$("warn").textContent=[s.paused?"":s.halt,...s.away].filter(Boolean).join(" ");
const f=$("find").value.toLowerCase(),w=$("which").value,rank=b=>b.state=="running"?0:b.needs_you?1:b.next?2:b.state=="done"?4:b.skipped?5:3;
const show=s.books.filter(b=>(b.book+" "+b.pdf).toLowerCase().includes(f)&&(!w||(w=="look"?b.needs_you:w=="done"?b.state=="done":w=="out"?b.skipped:b.state!="done"&&!b.skipped))).sort((a,b)=>rank(a)-rank(b)||a.book.localeCompare(b.book));
$("count").textContent=show.length+" shown";
$("rows").replaceChildren(...show.map(b=>{const r=el("tr"),st=el("td",b.state),act=el("td");if(b.needs_you)st.append(el("div",b.needs_you,"look"));if(b.notes)st.append(el("div",b.notes,"quiet"));
const add=(t,a)=>{const x=el("button",t);x.onclick=()=>ask(a,b.book);act.append(x)};
if(b.book){if(b.skipped)add("Include","include");else{if(b.needs_you)add("Try again","retry");if(b.state!="done"&&b.state!="running")add(b.next?"Is next":"Do next","first");if(b.state!="done")add("Leave out","skip")}}
r.append(el("td",b.book||"-"),el("td",b.pdf,"quiet"),st,act);return r}));
const log=$("log"),end=log.scrollTop+log.clientHeight>=log.scrollHeight-8;log.textContent=s.lines.map(l=>l.join("  ")).join("\\n");if(end)log.scrollTop=log.scrollHeight}
async function tick(){try{const r=await fetch("/state");if(!r.ok)throw 0;draw(await r.json())}catch{lost()}setTimeout(tick,3000)}
$("pause").onclick=()=>ask(last&&last.paused?"resume":"pause");$("again").onclick=()=>ask("retry");$("find").oninput=$("which").onchange=()=>last&&draw(last);tick();
</script></body></html>
"""
