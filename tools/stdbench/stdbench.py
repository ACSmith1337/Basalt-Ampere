#!/usr/bin/env python3
"""stdbench.py LABEL PORT GPUS [SHARE]  -- standardized Basalt engine benchmark.

Replicates the proven t4_* launch shape: CUDA_VISIBLE_DEVICES narrows the view
to the chosen cards, --gpu counts within that view (0,1,2,...). Waits for real
readiness, captures engine identity, runs a correctness gate (temp-0 determinism
x3 + strict JSON), measures decode speed by grepping the server log's "done"
lines (3x 320-token + 1x 1000-token), samples per-GPU util/mem at 1 Hz, and
writes a JSON summary. Kills the whole engine tree before returning.
"""
import hashlib, json, os, re, signal, subprocess, sys, threading, time, urllib.request

# Paths resolve relative to this repo by default; override with env vars for a
# custom install. The config JSONs and log dir are host-specific — set
# BASALT_CFG_MULTI / BASALT_CFG_SOLO / BASALT_LOGDIR to point at your own files.
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BIN = os.environ.get("BASALT_BIN", os.path.join(_REPO, "bin", "basalt"))
PY  = os.environ.get("BASALT_PY", sys.executable)
CFG_MULTI = os.environ.get("BASALT_CFG_MULTI", os.path.join(_REPO, "basalt_config", "std.json"))        # gpu-mode peer
CFG_SOLO  = os.environ.get("BASALT_CFG_SOLO", os.path.join(_REPO, "basalt_config", "std-solo.json"))   # single card
LOGDIR = os.environ.get("BASALT_LOGDIR", os.path.join(_REPO, "logs"))
ALIAS = os.environ.get("BASALT_ALIAS", "Qwen3.8-FN-NVFP4")
MODEL = os.environ.get("BASALT_MODEL", "Qwen3.8-FN-UD-IQ3_XXS")

def post(url, body, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode()

def chat(port, body):
    return json.loads(post(f"http://127.0.0.1:{port}/v1/chat/completions", body))

def content(resp):
    return resp["choices"][0]["message"]["content"]

def kill_tree(proc):
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass
    subprocess.run(["pkill", "-9", "-f", "serve.server"], capture_output=True)
    subprocess.run(["pkill", "-9", "-f", "bin/basalt"], capture_output=True)
    time.sleep(2)

def main():
    label, port, gpus = sys.argv[1], sys.argv[2], sys.argv[3]
    share = sys.argv[4] if len(sys.argv) > 4 else ""
    log = f"{LOGDIR}/std-{label}.log"
    out = f"{LOGDIR}/stdbench-{label}.json"
    cards = gpus.split(",")
    n = len(cards)
    cfg = CFG_MULTI if n > 1 else CFG_SOLO
    inner = ",".join(str(i) for i in range(n))   # --gpu counts within CUDA_VISIBLE_DEVICES

    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpus

    args = [BIN, "serve", "--config", cfg, "--python", PY, "--port", port, "--gpu", inner]
    if n > 1:
        args += ["--gpu-mode", "peer"]
        if share:
            args += ["--gpu-share", share]

    open(log, "wb").close()               # one leg per file
    lf = open(log, "ab")
    eng = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    try:
        ver = ""
        for _ in range(80):
            try:
                m = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=3).read())
                if m.get("engine", {}).get("version"):
                    ver = m["engine"]["version"]; break
            except Exception:
                pass
            time.sleep(3)
        if not ver:
            json.dump({"label": label, "error": "not ready"}, open(out, "w")); return 1
        time.sleep(2)
        m = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5).read())
        e = m.get("engine", {})
        ident = {"version": e.get("version"), "commit": e.get("commit"), "gpus_bdf": e.get("gpus")}

        det_prompt = "Write a 200-word technical summary of RAID levels, numbered. Answer only the summary."
        det_body = {"model": ALIAS, "messages": [{"role": "user", "content": det_prompt}],
                    "max_tokens": 256, "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False}}
        det = [content(chat(port, det_body)) for _ in range(3)]
        determinism = det[0] == det[1] == det[2] and len(det[0]) > 50
        det_hashes = [hashlib.sha256(d.encode()).hexdigest()[:12] for d in det]

        jbody = {"model": ALIAS,
                 "messages": [{"role": "user", "content": "Return a strict JSON object with keys a (integer 1) and b (string xyz). Output only JSON."}],
                 "max_tokens": 64, "temperature": 0,
                 "chat_template_kwargs": {"enable_thinking": False},
                 "response_format": {"type": "json_object"}}
        try:
            o = json.loads(content(chat(port, jbody)))
            json_ok = (o.get("a") == 1 and o.get("b") == "xyz")
        except Exception:
            json_ok = False

        def sample(stop):
            rows = []
            while not stop.is_set():
                r = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                                    "--format=csv,noheader"], capture_output=True, text=True)
                rows.append(r.stdout.strip()); time.sleep(1)
            return rows

        stop = threading.Event(); rows = []
        t = threading.Thread(target=lambda: rows.extend(sample(stop))); t.start()

        def log_rates():
            data = open(log, "rb").read().decode(errors="replace")
            return re.findall(r"done\s+[^\n]*?tg=\d+\s+([\d.]+)t/s", data)

        speed320, log320 = [], []
        for i in range(1, 4):
            b = {"model": ALIAS,
                 "messages": [{"role": "user", "content": f"Write a detailed 300-word technical explanation of how KV cache quantization works, with numbered steps. Prompt {i}."}],
                 "max_tokens": 320, "temperature": 0,
                 "chat_template_kwargs": {"enable_thinking": False}}
            t0 = time.time(); r = chat(port, b); wall = time.time() - t0
            ctok = r.get("usage", {}).get("completion_tokens", 0)
            speed320.append(round(ctok / wall, 1) if wall > 0 else None)

        b = {"model": ALIAS,
             "messages": [{"role": "user", "content": "Write a 1200-word essay explaining the OSI model in detail."}],
             "max_tokens": 1000, "temperature": 0,
             "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.time(); r = chat(port, b); wall = time.time() - t0
        ctok = r.get("usage", {}).get("completion_tokens", 0)
        speed1000 = round(ctok / wall, 1) if wall > 0 else None
        stop.set(); t.join()

        pu, pm = {}, {}
        for line in rows:
            for m in re.finditer(r"(\d+),\s*(\d+)\s*%,\s*(\d+)\s*MiB", line):
                i, u, mm = int(m.group(1)), int(m.group(2)), int(m.group(3))
                pu[i] = max(pu.get(i, 0), u); pm[i] = max(pm.get(i, 0), mm)

        # decode truth from the engine's own "done" lines (serve.server buffers them; flush by killing it)
        kill_tree(eng); lf.flush(); lf.close()
        data = open(log, "rb").read().decode(errors="replace")
        dlog = re.findall(r"done\s+[^\n]*?tg=\d+\s+([\d.]+)t/s", data)
        # order: 3x determinism, 1x json, 3x 320, 1x 1000
        log320 = [float(dlog[i]) for i in (4, 5, 6)] if len(dlog) >= 7 else [None, None, None]
        log1000 = float(dlog[7]) if len(dlog) >= 8 else None
        hp = re.findall(r"hit=([\d.]+)%\s+pcie=([\d.]+)%", data)
        hit_pcie = {"hit": hp[-1][0], "pcie": hp[-1][1]} if hp else {}

        result = {"label": label, "model": MODEL, "gpus": gpus, "share": share or "default",
                  **ident, "speed_320": speed320, "speed_1000": speed1000,
                  "log_tg_320": log320, "log_tg_1000": log1000,
                  "determinism": determinism, "det_hashes": det_hashes, "json_parse": json_ok,
                  "util_peaks": {str(k): v for k, v in sorted(pu.items())},
                  "mem_peaks": {str(k): v for k, v in sorted(pm.items())},
                  **hit_pcie}
        json.dump(result, open(out, "w"), indent=2)
        print(json.dumps(result))
        return 0
    finally:
        try:
            kill_tree(eng)
        except Exception:
            pass
        try:
            lf.close()
        except Exception:
            pass
        # block until the port is actually free so the next leg cannot collide
        for _ in range(20):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=2)
                time.sleep(2)
            except Exception:
                break

if __name__ == "__main__":
    sys.exit(main())
