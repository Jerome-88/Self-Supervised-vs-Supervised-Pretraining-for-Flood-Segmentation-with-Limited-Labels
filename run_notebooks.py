"""Jalankan notebook berurutan dengan kernel mopad_gpu; output disimpan ke file notebook selama berjalan.

python run_notebooks.py 03 04 05      # nomor notebook yang dijalankan, berurutan
python run_notebooks.py 04:6:1,3 05   # notebook 04 mulai sel kode ke-6; sel 1 dan 3 dijalankan dulu tanpa disimpan
"""
import copy
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import asyncio

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

NB_DIR = Path(__file__).parent / "notebooks"
LOG = Path(__file__).parent / "logs" / "run_notebooks.log"
LOG.parent.mkdir(parents=True, exist_ok=True)


def log(msg):
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(line + "\n")


def run(path, start=1, prelude=()):
    nb = nbformat.read(path, as_version=4)
    lock = threading.Lock()
    stop = threading.Event()

    def save():
        with lock:
            try:
                nbformat.write(nb, path)
            except Exception as e:
                log(f"  gagal simpan sementara: {e}")

    def saver():
        while not stop.wait(60):
            save()

    n_code = sum(c.cell_type == "code" for c in nb.cells)
    state = {"i": 0, "t": time.time()}

    def on_start(cell, cell_index, **kw):
        if cell.cell_type == "code" and cell is nb.cells[cell_index]:
            state["i"] += 1; state["t"] = time.time()
            log(f"  sel {state['i']}/{n_code} mulai: {cell.source.splitlines()[0][:70] if cell.source else ''}")

    def on_done(cell, cell_index, execute_reply, **kw):
        if cell.cell_type == "code" and cell is nb.cells[cell_index]:
            log(f"  sel {state['i']}/{n_code} selesai ({(time.time() - state['t']) / 60:.1f} mnt)")
            save()

    client = NotebookClient(nb, kernel_name="mopad_gpu", timeout=None, record_timing=True,
                            resources={"metadata": {"path": str(NB_DIR)}},
                            on_cell_start=on_start, on_cell_executed=on_done)
    th = threading.Thread(target=saver, daemon=True); th.start()
    try:
        if start == 1 and not prelude:
            client.execute()
            return True
        code = [(i, c) for i, c in enumerate(nb.cells) if c.cell_type == "code"]
        with client.setup_kernel():
            for k, (i, c) in enumerate(code, 1):
                if k in prelude:
                    log(f"  sel {k}/{n_code} dijalankan ulang tanpa disimpan")
                    client.execute_cell(copy.deepcopy(c), i)
                    continue
                if k < start:
                    continue
                state["i"] = k - 1
                client.execute_cell(c, i)
        return True
    except CellExecutionError as e:
        log(f"  ERROR di {path.name}:\n{str(e)[-2000:]}")
        return False
    finally:
        stop.set(); save()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    jobs = {}
    for a in sys.argv[1:]:
        parts = a.split(":")
        start = int(parts[1]) if len(parts) > 1 else 1
        prelude = tuple(int(x) for x in parts[2].split(",")) if len(parts) > 2 else ()
        jobs[parts[0]] = (start, prelude)
    paths = sorted(p for p in NB_DIR.glob("*.ipynb") if not jobs or p.name[:2] in jobs)
    for p in paths:
        start, prelude = jobs.get(p.name[:2], (1, ()))
        log(f"=== {p.name} ===" + (f" (mulai sel {start})" if start > 1 else ""))
        t = time.time()
        if not run(p, start, prelude):
            log("berhenti karena error"); sys.exit(1)
        log(f"=== {p.name} selesai ({(time.time() - t) / 60:.1f} mnt) ===")
    log("semua selesai")
