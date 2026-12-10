# Jev OS in JEV Lab

Jev OS is a local decision model with the same `POST /v1/systemone` request format as Jev.
It runs on the CPU, reads a text state plus typed questions (`choice`, `noul`, `score`) and
returns probabilities without generating text. JEV Lab uses it as a third decider next to our
trained JEV gate and a local LLM (Ollama).

## Set up (once)

From the `jevos-v5` release of github.com/feder-cr/jev, download `jev-windows-x64.zip` and
`jevos-v5-openvino-int8.zip`, check them against the release's `SHA256SUMS.txt`, then:

```
vendor/jevos/jev/jev.exe                 <- from jev-windows-x64.zip
vendor/jevos/jev/model/...               <- from jevos-v5-openvino-int8.zip
```

`vendor/` is in `.gitignore`. The model needs about 1 GB of RAM.

## Run

```powershell
.\scripts\start-jevos.ps1          # Jev OS on http://127.0.0.1:8017 (keep this window open)
uv run jev-lab                     # the dashboard; the sidebar shows "Jev OS: ready"
uv run jev-lab-speed --jevos --llm llama3.2:3b   # the same comparison in a terminal
```

Set `JEVOS_HOST` to use another address, and `JEV_API_KEY` if the server requires a key.

## What we measured (Intel Core Ultra 5 125H, CPU only)

| Decision | JEV (ours) | Jev OS | llama3.2:3b |
|---|---|---|---|
| Agent's next step (400 held-out states) | **0.43 ms, 96% correct** | 0.6–1.3 s, 10% correct | 2–6 s, 0% correct |
| Ask JEV routing: domain + needs calculator (20 questions) | n/a | **0.4–0.8 s, 95% fully right** | 3.1 s, 60% fully right |

Reading: a general decision model (Jev OS) beats a general LLM on quick text decisions, faster
and more accurate. For the specialised control decision our agent needs, the model trained for
it (JEV) is about 1,700x faster than Jev OS and far more accurate. On this laptop a Jev OS call
takes at least ~250 ms; its project reports 28–130 ms on faster CPUs.
