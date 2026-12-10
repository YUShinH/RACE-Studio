"""Local, loopback-only interactive warehouse simulator."""
import json, re, subprocess, time, webbrowser, argparse, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen
from .warehouse import Ticket,Tape,parse
from .llm import LocalModel
from .dispatch import run
from .evidence import POLICIES

ROOT=Path(__file__).resolve().parent.parent
EXE=ROOT/"runtime/llama/llama-server.exe"
MODEL=ROOT/"runtime/Qwen3-1.7B-Q8_0.gguf"
process=None
endpoint="http://127.0.0.1:18094"
lock=threading.Lock()


def interpret(text,mode):
    if not isinstance(text,str) or not 3<=len(text.strip())<=400:
        raise ValueError("Enter an order of 3 to 400 characters.")
    if mode=="qwen":
        global process
        with lock:
            if EXE.exists() and MODEL.exists() and (process is None or process.poll() is not None):
                process=subprocess.Popen([str(EXE),"-m",str(MODEL),"--host","127.0.0.1","--port","18094",
                    "--alias","qwen3-1.7b","-ngl","0","-t","4","-c","4096","-np","1"],
                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                for _ in range(90):
                    if process.poll() is not None:
                        raise ValueError("Local model failed to start. Check port 18094 or use Quick English.")
                    try:
                        with urlopen(endpoint+"/health",timeout=1):
                            break
                    except OSError:
                        time.sleep(.5)
            return parse(text,LocalModel(endpoint,"qwen3-1.7b",42,96,120))
    text=re.split(r",?\s+not\s+|\binstead of\b",text.lower(),maxsplit=1)[0]
    def field(patterns):
        hits=[k for k,v in patterns.items() if re.search(r"\b("+v+r")\b",text)]
        if len(hits)!=1:
            raise ValueError("Specify one quality and one destination, e.g. Ship the damaged parcel. Try Qwen for other wording.")
        return hits[0]
    return field({"pass":"good|intact|passed|cleared|working|approved|acceptable|undamaged|pass",
                  "fail":"bad|damaged|failed|faulty|defective|broken|torn|rework|rejected|fail"}),field({
                  "ship":"ship|send out|outbound|customer|supplier|vendor|dispatch|deliver|export",
                  "restock":"restock|inventory|storage|store|shelf|stockroom|put back|keep on site"})


def simulate(data):
    mode=data["mode"]
    base=data["baseline"]
    if base not in POLICIES or mode not in ("quick","qwen"):
        raise ValueError("Invalid policy or parser.")
    if not 1<=len(data["orders"])<=5:
        raise ValueError("Use one to five orders.")
    jobs,parsed,trust,public=[],[],[],[]
    for i,o in enumerate(data["orders"]):
        layout=tuple(o[k].upper().replace(" ","") for k in ("source","buffer","target"))
        if sorted("".join(layout))!=list("ABGY") or any(len(x)>n for x,n in zip(layout,(3,1,3))):
            raise ValueError(f"Order {i+1}: place A, B, G and Y exactly once. Capacity is 3 / 1 / 3.")
        def number(k,lo,hi):
            v=int(o[k])
            if not lo<=v<=hi:
                raise ValueError(f"{k} must be between {lo} and {hi}.")
            return v
        readings=tuple("AB".index(v) for v in o["readings"])
        if len(readings)!=5:
            raise ValueError("Five readings required.")
        release=number("release",0,100)
        ticket=Ticket(i,release,release+number("due",1,200),number("value",1,10000),i,
                      number("sticky",0,99)/100,(),layout)
        trust.append(number("accuracy",51,99)/100)
        passed="AB".index(o["passed"])
        jobs.append(Tape(ticket,passed,readings,bool(o["incident"]),False))
        q,g=interpret(o["text"],mode)
        parsed.append((q,g))
        public.append(dict(due=ticket.due,value=ticket.value,quality=q,gate=g,
                           truth="AB"[passed^(q=="fail")],readings=readings))
    def track(policy):
        results,events=run(jobs,policy,parsed,trace=True,reliability=trust,targets=parsed)
        return dict(results=results,events=events)
    return dict(jobs=public,left=track(base),right=track("race"))


class Handler(BaseHTTPRequestHandler):
    def send_data(self,body,mime,status=200):
        self.send_response(status)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Content-Length",str(len(body)))
        self.send_header("X-Content-Type-Options","nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path=self.path.split("?")[0]
        if path=="/":
            body=(ROOT/"tabletop/studio.html").read_text(encoding="utf8")
            self.send_data(body.replace("__BUNDLED__",json.dumps(EXE.exists() and MODEL.exists())).encode(),"text/html")
        elif path in ("/race","/continual","/evolve"):
            file=ROOT/"demo"/(path[1:]+".html")
            if file.is_file():
                self.send_data(file.read_bytes(),"text/html")
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        address=f"127.0.0.1:{self.server.server_port}"
        if self.path!="/run" or self.headers.get("Host")!=address or self.headers.get("Origin")!="http://"+address or self.headers.get_content_type()!="application/json":
            return self.send_error(403)
        try:
            n=int(self.headers.get("Content-Length",0))
            if not 0<n<=16384:
                raise ValueError("Invalid request length.")
            output=simulate(json.loads(self.rfile.read(n)))
        except Exception as exc:
            return self.send_data(json.dumps(dict(error=str(exc)[:250])).encode(),"application/json",400)
        self.send_data(json.dumps(output).encode(),"application/json")


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--port",type=int,default=0)
    cli.add_argument("--no-browser",action="store_true")
    args=cli.parse_args()
    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        url=f"http://127.0.0.1:{server.server_port}/"
        print("RACE Studio is running at",url,"  Press Ctrl+C here to stop.",flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if process and process.poll() is None:
                process.terminate()
                process.wait()


if __name__=="__main__":
    main()

