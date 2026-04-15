"""
Tkinter GUI for the Simple Genetic Algorithm framework.

Lets the user pick a benchmark, edit GA parameters, run the optimizer in a
background thread, and watch the convergence curve update live.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import List, Optional

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ga_core import BENCHMARKS, GAConfig, GenerationReport, run_ga


class GAApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Simple GA Optimizer")
        self.root.geometry("1120x680")
        self.root.minsize(960, 600)

        self.queue: "queue.Queue[tuple]" = queue.Queue()
        self.worker: Optional[threading.Thread] = None
        self.stop_flag = threading.Event()

        self.history_gen: List[int] = []
        self.history_best: List[float] = []
        self.history_mean: List[float] = []

        self._build_layout()
        self._poll_queue()

    # ------------------------------------------------------------------ UI
    def _build_layout(self) -> None:
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        left = ttk.LabelFrame(main, text="Parameters", padding=10)
        left.pack(side=tk.LEFT, fill=tk.Y)

        right = ttk.Frame(main)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0))

        self.var_bench = tk.StringVar(value="Rosenbrock")
        self.var_nvar = tk.IntVar(value=16)
        self.var_bits = tk.IntVar(value=24)
        self.var_npop = tk.IntVar(value=200)
        self.var_gens = tk.IntVar(value=1000)
        self.var_cx = tk.DoubleVar(value=0.8)
        self.var_mut = tk.DoubleVar(value=0.05)
        self.var_elite = tk.BooleanVar(value=True)
        self.var_seed = tk.StringVar(value="")

        row = 0
        ttk.Label(left, text="Benchmark").grid(row=row, column=0, sticky="w")
        ttk.Combobox(
            left,
            textvariable=self.var_bench,
            values=list(BENCHMARKS.keys()),
            state="readonly",
            width=14,
        ).grid(row=row, column=1, pady=2, sticky="ew")
        row += 1

        for label, var in (
            ("Variables (n)", self.var_nvar),
            ("Bits / variable", self.var_bits),
            ("Population", self.var_npop),
            ("Generations", self.var_gens),
            ("Crossover rate", self.var_cx),
            ("Mutation rate", self.var_mut),
            ("Random seed", self.var_seed),
        ):
            ttk.Label(left, text=label).grid(row=row, column=0, sticky="w")
            ttk.Entry(left, textvariable=var, width=16).grid(
                row=row, column=1, pady=2, sticky="ew"
            )
            row += 1

        ttk.Checkbutton(left, text="Elitism", variable=self.var_elite).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=4
        )
        row += 1

        self.btn_run = ttk.Button(left, text="Run", command=self.on_run)
        self.btn_run.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(8, 2))
        row += 1
        self.btn_stop = ttk.Button(left, text="Stop", command=self.on_stop, state=tk.DISABLED)
        self.btn_stop.grid(row=row, column=0, columnspan=2, sticky="ew", pady=2)
        row += 1
        self.btn_clear = ttk.Button(left, text="Clear plot", command=self.on_clear)
        self.btn_clear.grid(row=row, column=0, columnspan=2, sticky="ew", pady=2)
        row += 1

        self.lbl_status = ttk.Label(left, text="Idle", foreground="gray")
        self.lbl_status.grid(row=row, column=0, columnspan=2, pady=(8, 0))

        self.fig = Figure(figsize=(6, 4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("Generation")
        self.ax.set_ylabel("Objective value")
        self.ax.grid(True, alpha=0.3)
        (self.line_best,) = self.ax.plot([], [], label="Best", color="#1f77b4")
        (self.line_mean,) = self.ax.plot([], [], label="Mean", color="#ff7f0e", alpha=0.7)
        self.ax.legend(loc="upper right")
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        log_frame = ttk.LabelFrame(right, text="Result", padding=6)
        log_frame.pack(fill=tk.X, pady=(8, 0))
        self.txt_log = tk.Text(log_frame, height=10, wrap=tk.WORD, font=("Courier", 9))
        self.txt_log.pack(fill=tk.BOTH, expand=True)

    # -------------------------------------------------------------- actions
    def on_run(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        try:
            seed_str = self.var_seed.get().strip()
            cfg = GAConfig(
                benchmark=self.var_bench.get(),
                nvariable=int(self.var_nvar.get()),
                bits_per_var=int(self.var_bits.get()),
                npop=int(self.var_npop.get()),
                generations=int(self.var_gens.get()),
                crossover_rate=float(self.var_cx.get()),
                mutation_rate=float(self.var_mut.get()),
                elitism=bool(self.var_elite.get()),
                seed=int(seed_str) if seed_str else None,
            )
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("Invalid parameter", str(exc))
            return

        self.on_clear()
        self.stop_flag.clear()
        self.btn_run.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.lbl_status.config(text="Running...", foreground="blue")
        self.worker = threading.Thread(target=self._worker, args=(cfg,), daemon=True)
        self.worker.start()

    def on_stop(self) -> None:
        self.stop_flag.set()

    def on_clear(self) -> None:
        self.history_gen.clear()
        self.history_best.clear()
        self.history_mean.clear()
        self.line_best.set_data([], [])
        self.line_mean.set_data([], [])
        self.ax.set_yscale("linear")
        self.ax.relim()
        self.ax.autoscale_view()
        self.canvas.draw_idle()
        self.txt_log.delete("1.0", tk.END)

    # -------------------------------------------------------- worker thread
    def _worker(self, cfg: GAConfig) -> None:
        try:
            last: Optional[GenerationReport] = None
            for report in run_ga(cfg):
                if self.stop_flag.is_set():
                    self.queue.put(("stopped", report))
                    return
                self.queue.put(("progress", report))
                last = report
            self.queue.put(("done", last))
        except Exception as exc:
            self.queue.put(("error", str(exc)))

    def _poll_queue(self) -> None:
        try:
            while True:
                tag, payload = self.queue.get_nowait()
                if tag == "progress":
                    self._update_plot(payload)
                elif tag == "done":
                    if payload is not None:
                        self._update_plot(payload)
                    self._finish("Finished", payload)
                elif tag == "stopped":
                    if payload is not None:
                        self._update_plot(payload)
                    self._finish("Stopped", payload)
                elif tag == "error":
                    messagebox.showerror("Run failed", payload)
                    self._finish("Error", None)
        except queue.Empty:
            pass
        self.root.after(50, self._poll_queue)

    def _update_plot(self, report: GenerationReport) -> None:
        self.history_gen.append(report.generation)
        self.history_best.append(report.best_objective)
        self.history_mean.append(report.mean_objective)
        self.line_best.set_data(self.history_gen, self.history_best)
        self.line_mean.set_data(self.history_gen, self.history_mean)

        bench = BENCHMARKS[self.var_bench.get()]
        if bench.minimize and min(self.history_best) > 0:
            self.ax.set_yscale("log")
        else:
            self.ax.set_yscale("linear")

        self.ax.relim()
        self.ax.autoscale_view()
        self.canvas.draw_idle()
        self.lbl_status.config(
            text=f"Gen {report.generation}  best = {report.best_objective:.6g}",
            foreground="blue",
        )

    def _finish(self, status: str, report: Optional[GenerationReport]) -> None:
        self.btn_run.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        color = "green" if status == "Finished" else "gray"
        self.lbl_status.config(text=status, foreground=color)
        if report is None:
            return
        lines = [
            f"Status      : {status}",
            f"Benchmark   : {self.var_bench.get()}",
            f"Generation  : {report.generation}",
            f"Best value  : {report.best_objective:.10g}",
            f"Mean value  : {report.mean_objective:.10g}",
            "Best X      :",
        ]
        for i, v in enumerate(report.best_x):
            lines.append(f"  x[{i:02d}] = {v: .8f}")
        self.txt_log.delete("1.0", tk.END)
        self.txt_log.insert(tk.END, "\n".join(lines))


def main() -> None:
    root = tk.Tk()
    GAApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
