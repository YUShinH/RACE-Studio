# RACE Studio

**HeYuxin** · DASE7506 · [Project paper](paper/main.pdf) · [Repository](https://github.com/YUShinH/RACE-Studio)

**When should a robot check again?** Compare a warehouse agent with a simpler policy on the same order. Change the stacks, instruction, deadline and sensor readings. Watch each decision and inspect the final cost.

![Warehouse Studio](demo/preview.png)

## Start here

- **Windows x64 portable release** — Extract the entire ZIP to a writable folder. Double-click **START.cmd**. Python, the Qwen model and numerical dependencies are included. No network or administrator access is needed. Keep the terminal open. Close the browser tab and press Ctrl+C in the terminal to stop the service.
- **GitHub source** — Install Python 3.13.5. For the simulator alone run `python -m tabletop.studio` from this folder. Quick English runs without additional packages. On Windows, **SETUP.cmd** creates a local virtual environment, installs the analysis dependencies and opens Studio. The source ZIP does not contain the 1.83 GB model.
- **View without installing** — Open [Decision replay](demo/race.html), [Continual learning](demo/continual.html) or [Transfer](demo/evolve.html) from your extracted copy. These three HTML files work offline. Custom simulations use the local Python service. GitHub Pages can serve the static files but cannot run Python or Qwen.

## Try a comparison

1. Load **Stuck scanner**. The scanner repeatedly identifies B as passing even though A passed. The instruction asks for the damaged parcel, so the correct target is B.
2. Click **Run comparison**. A repeated-scan vote releases A. RACE asks for a separate assessment and releases B. The example is deliberately chosen to illustrate a failure. Try **Accurate first scan** or **Rush hour** for different outcomes.
3. Choose **Add order** for up to five cells sharing one robot. Choose an order to edit it. Each cell has exactly two candidate parcels A and B plus two handling boxes G and Y. Type box letters bottom to top. Intake, Buffer and Handoff hold 3, 1 and 3 boxes. A blank field means an empty stack. Each letter must appear exactly once.
4. Set arrival and time allowance in simulation ticks. An optional disruption relocates one box after the first move if a move is needed. Expand **Sensor settings** to edit the trust estimate, stuck probability and five readings. Each reading reports which item passed inspection. These are scripted potential observations, not automatic draws when a slider changes.
5. Try “Restock the approved item”, “Ship the damaged parcel to the supplier” or “Send the faulty return to the vendor”. Quick English expects one clear quality and one gate. Select **Qwen3** for flexible English within this same task. Loading the model takes a moment. Confirm the displayed interpretation. Both policies share it, and interactive scoring measures execution relative to that interpretation. The research benchmarks score against separate authored labels.
6. Click any step to inspect the trace. **Finish** jumps to the outcome. **Save run** exports the inputs, time-stamped decisions and scores as JSON. Changes take effect on the next run.

Loss is the cost of checks plus 0.2 per move, 0.8 per late tick and the specified penalty for an incorrect delivery. Sensor costs are 0.45 for a rescan, 1.35 for weighing and 3.8 for asking. The visualization is an animated projection of a discrete simulator. It does not control real equipment.

## Reproduce the paper

Windows portable users can double-click **REPRODUCE.cmd**. For a source checkout use the following commands in a clean environment.

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The script runs 39 tests, regenerates the static rule, cached Qwen, guarded Qwen, continual rule, continual Qwen and transfer experiments, compares seven CSV tables with reference values (absolute tolerance 0.000001), and rebuilds the figures and paired bootstrap intervals. It writes generated files under runs/ and paper/. The expected final line starts with “All reference tables matched”. Existing results at these locations are regenerated. The paper reports the original 37 research tests. Two additional tests exercise Studio.

For individual experiments:

```sh
python -m tabletop.race --out runs/race
python -m tabletop.race --cache examples/race_qwen.json --out runs/race-qwen
python -m tabletop.race --cache examples/race_qwen.json --guard --out runs/race-guarded
python -m tabletop.continual --out runs/continual
python -m tabletop.continual --cache examples/race_qwen.json --out runs/continual-qwen
python -m tabletop.evolve --out runs/evolve
python paper/analysis.py
```

The generator requires no external dataset. Replay uses the checked-in Qwen predictions, feature cache and operator notes. The continual experiment uses five streams with delayed audits. To verify resumption run `python -m tabletop.continual --steps 60 --out runs/partial`, then `python -m tabletop.continual --resume runs/partial/checkpoint.json --out runs/resumed`. Transfer training updates four answer rows. It uses 48 source instructions and two target domains of 16 instructions each. Six initial movement skills reuse the same layout family. No rejected policy override is applied.

## Optional live model for source users

Install the official [llama.cpp b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977) server and [Qwen3-1.7B Q8_0](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/tree/90862c4b9d2787eaed51d12237eafdfe7c5f6077). On Windows run `python install_model.py` from the source folder. This downloads and verifies both files and extracts them under runtime/. Restart Studio and select Qwen3. The portable package already contains them. Model inference stays on localhost. The server uses port 18094. The studio prints its own URL on launch.

Alternatively start an external llama-server with the same model and alias on port 18094 for Studio if the bundled files are absent. For fresh **research** predictions use a separate terminal on port 8080:

```powershell
runtime\llama\llama-server.exe -m runtime\Qwen3-1.7B-Q8_0.gguf --alias qwen3-1.7b --host 127.0.0.1 --port 8080 -ngl 0 -c 4096 -np 1 -t 4
python -m tabletop.race --live --out runs/fresh
python -m tabletop.evolve --reflect --out runs/notes
```

For fresh transfer features restart that server with **--embedding --pooling none**, then run `python -m tabletop.evolve --extract runtime/Qwen3-1.7B-Q8_0.gguf --out runs/features`. Replace python with python\python.exe in the portable package. Fresh model outputs may vary across platforms.

## Files and publication

The current article is [paper/main.pdf](paper/main.pdf). Compile paper/main.tex using IEEEtran with Tectonic or Overleaf. The paper and source include citations. See Apache-2.0.txt for the Qwen model license and llama-license.txt for llama.cpp. Python and included wheels retain their own license files in the portable release.

