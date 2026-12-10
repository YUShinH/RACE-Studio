"""Optional Windows x64 model download. Verify before extraction."""
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import hashlib

root=Path(__file__).resolve().parent/"runtime"
root.mkdir(exist_ok=True)

def fetch(url,digest):
    path=root/url.split("/")[-1]
    def valid(p):
        with p.open("rb") as f:
            return hashlib.file_digest(f,"sha256").hexdigest()==digest.lower()
    if path.exists() and valid(path):
        return path
    temp=path.with_suffix(".part")
    print("Downloading",path.name,flush=True)
    urlretrieve(url,temp)
    if not valid(temp):
        raise ValueError("SHA-256 mismatch: "+path.name)
    temp.replace(path)
    return path

if __name__=="__main__":
    archive=fetch("https://github.com/ggml-org/llama.cpp/releases/download/b12977/llama-b12977-bin-win-cpu-x64.zip",
                  "1C61E1B217253870CD32B1F8B066C8D9873776B30A3F26720F33468361DD78F8")
    with ZipFile(archive) as z:
        z.extractall(root/"llama")
    fetch("https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/90862c4b9d2787eaed51d12237eafdfe7c5f6077/Qwen3-1.7B-Q8_0.gguf",
          "061B54DAADE076B5D3362DAC252678D17DA8C68F07560BE70818CACE6590CB1A")
    print("Model ready. Restart Studio.")
