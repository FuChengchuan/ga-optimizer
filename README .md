# GA Optimizer 

A lightweight Genetic Algorithm (GA) framework with a Tkinter GUI. Supports multiple benchmark functions (Rosenbrock, Arakawa) through a single configuration object, written in pure Python with `matplotlib` as the only external dependency.


## Features

The framework uses Gray-coded binary chromosomes with configurable bit length per variable, roulette-wheel selection, single-point crossover, bit-flip mutation, and optional elitism. The GUI lets you choose the benchmark, edit every GA parameter, run the optimization in a background thread, watch the convergence curve update in real time, and inspect the final solution vector.

## Benchmarks 

**Rosenbrock (paired form)**: classic narrow-valley function used as a minimization benchmark. Global minimum is `f = 0` at `x = (1, 1, ..., 1)`.

**Arakawa**: multi-modal Gaussian-modulated sine surface used as a maximization benchmark in surrogate-modeling literature.

## Requirements 

Python 3.10 or later, plus `matplotlib`. Tkinter is bundled with the official Python installer on Windows and macOS. On Debian/Ubuntu install it via `sudo apt install python3-tk`.

## Installation 

```bash
git clone https://github.com/Fuchengchuan/ga-optimizer.git
cd ga-optimizer
pip install -r requirements.txt
```

## Usage

Launch the GUI:

```bash
python ga_gui.py
```


## Project Structure

```
.
├── ga_core.py        # GA engine and benchmark functions
├── ga_gui.py         # Tkinter + matplotlib GUI
├── requirements.txt
└── README.md
```


