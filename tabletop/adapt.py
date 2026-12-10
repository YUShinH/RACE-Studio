"""CPU adaptation of four Qwen next-token rows with a frozen backbone."""
from pathlib import Path
import json
import mmap
import struct
from urllib.request import Request, urlopen
import numpy as np

LABELS = (("pass","ship"), ("pass","restock"), ("fail","ship"), ("fail","restock"))
PROMPT = ("Classify the requested item and its destination. Choose one letter. "
          "A: acceptable, send out. B: acceptable, keep on site. "
          "C: defective, send out. D: defective, keep on site.\nOrder: {}\nAnswer:")


def corpus():
    """Cross product within each domain, with different objects and sentence frames."""
    domains = {
        "returns": ("parcel", ("cleared", "damaged"), ("customer", "stockroom"), [
            "Move the {q} {n} to the {g}.",
            "Send the {q} {n} to the {g}, not the {other}.",
            "Do not take the {o} {n}. The {q} one goes to the {g}.",
            "The {g} needs the {q} {n}, not the {o} one.",
            "Route the {q} {n} to the {g} after inspection.",
            "Destination: {g}. Select the {q} {n}.",
            "Ignore the {other}. Deliver the {q} {n} to the {g}.",
            "Pick the {q} return for the {g}. Leave the {o} return alone.",
            "The {o} item stays behind. The {q} {n} goes to the {g}.",
            "For the {g}, choose the {q} {n}.",
            "Only the {q} {n} should go to the {g}.",
            "Transfer to the {g}: the {q} {n}, please."]),
        "maintenance": ("module", ("working", "faulty"), ("external contractor", "local storage"), [
            "Hand the {q} {n} over to the {g}.",
            "Leave the {o} part alone and route the {q} {n} to the {g}.",
            "The {g} requested a {q} {n}. Disregard the {other}.",
            "Repair desk update: the {q} {n} is bound for the {g}."]),
        "library": ("book", ("intact", "torn"), ("off-site branch", "local shelf"), [
            "A {q} {n} is due at the {g}.",
            "Reserve the {q} {n} for the {g} instead of the {other}.",
            "Skip the {o} copy. Place the {q} {n} at the {g}.",
            "Library request for the {g}: collect the {q} {n}."])
    }
    for name,(noun,quality,gate,frames) in domains.items():
        for frame in frames:
            for y in range(4):
                q,g=divmod(y,2)
                yield name,frame.format(n=noun,q=quality[q],o=quality[1-q],g=gate[g],other=gate[1-g]),y


def output_rows(path):
    """Read the pinned Q8_0 GGUF tensor directory and dequantize answer rows."""
    with open(path,"rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as buf:
        if buf[:4]!=b"GGUF":
            raise ValueError("Expected GGUF")
        count=struct.unpack_from("<Q",buf,8)[0]
        pos=buf.find(b"output_norm.weight")-8
        tensors={}
        for _ in range(count):
            size=struct.unpack_from("<Q",buf,pos)[0]
            pos+=8
            name=buf[pos:pos+size].decode()
            pos+=size
            dims=struct.unpack_from("<I",buf,pos)[0]
            pos+=4
            shape=struct.unpack_from("<"+"Q"*dims,buf,pos)
            pos+=8*dims
            kind,offset=struct.unpack_from("<IQ",buf,pos)
            pos+=12
            tensors[name]=(shape,kind,offset)
        shape,kind,offset=tensors.get("output.weight",tensors["token_embd.weight"])
        if kind!=8 or shape[0]!=2048:
            raise ValueError("Expected pinned Qwen3-1.7B Q8_0")
        start=(pos+31)//32*32+offset+32*64*34
        blocks=np.frombuffer(buf[start:start+4*64*34],dtype=[("scale","<f2"),("q","i1",32)])
        return (blocks["scale"].astype("f4")[:,None]*blocks["q"]).reshape(4,2048)


def post(endpoint,method,payload):
    req=Request(endpoint.rstrip("/")+"/"+method,json.dumps(payload).encode(),{"Content-Type":"application/json"})
    with urlopen(req,timeout=120) as response:
        return json.load(response)


def hidden(endpoint,text):
    data=post(endpoint,"embeddings",dict(content=PROMPT.format(text),embd_normalize=-1))
    return np.asarray(data[0]["embedding"][-1],dtype="f4")


def extract(path,model,endpoint):
    for i,letter in enumerate("ABCD"):
        if post(endpoint,"tokenize",dict(content=letter))["tokens"] != [32+i]:
            raise ValueError("Tokenizer mismatch")
    rows=output_rows(model)
    texts=[s for _,s,_ in corpus()]
    x=np.stack([hidden(endpoint,s) for s in texts])
    np.savez_compressed(path,x=x,base=rows,texts=texts,prompt=PROMPT)


def fit(x,y,base,steps=400):
    """Preconditioned gradient descent on four next-token rows, backbone frozen."""
    x=x.astype("f8")
    gram=x@x.T
    ridge=.005*np.trace(gram)/len(x)
    pre=x.T@np.linalg.inv(gram+ridge*np.eye(len(x)))
    delta=np.zeros_like(base,dtype="f8")
    losses=[]
    for i in range(steps+1):
        logits=x@(base+delta).T
        logits-=logits.max(axis=1,keepdims=True)
        probs=np.exp(logits)
        probs/=probs.sum(1,keepdims=True)
        losses.append(float(-np.log(probs[np.arange(len(y)),y]).mean()))
        if i<steps:
            delta-=((probs-np.eye(4)[y]).T@pre.T+.001*delta)
    return delta,losses
