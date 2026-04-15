"""
Simple Genetic Algorithm (SGA) core engine.

Gray-coded binary chromosome, roulette-wheel selection, single-point crossover,
bit-flip mutation and optional elitism. Multiple benchmark functions can be
selected through a single configuration object.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Generator, List, Optional


# ---------------------------------------------------------------------------
# Benchmark functions
# ---------------------------------------------------------------------------

def rosenbrock(x: List[float]) -> float:
    """Generalized Rosenbrock (paired form). Global minimum f = 0 at x = (1, 1, ...)."""
    total = 0.0
    n_pairs = len(x) // 2
    for i in range(n_pairs):
        x1 = x[2 * i]
        x2 = x[2 * i + 1]
        total += 100.0 * (x2 - x1 ** 2) ** 2 + (x1 - 1.0) ** 2
    return total


def arakawa(x: List[float]) -> float:
    """
    Arakawa multi-modal benchmark (paired form).
    f(x) = sum_i 10 * exp(-0.01*(x_{2i}-10)^2 - 0.01*(x_{2i+1}-15)^2) * sin(2*x_{2i})
    Goal: maximize.
    """
    total = 0.0
    n_pairs = len(x) // 2
    for i in range(n_pairs):
        a = x[2 * i]
        b = x[2 * i + 1]
        total += (
            10.0
            * math.exp(-0.01 * (a - 10.0) ** 2 - 0.01 * (b - 15.0) ** 2)
            * math.sin(2.0 * a)
        )
    return total


@dataclass
class Benchmark:
    name: str
    func: Callable[[List[float]], float]
    minimize: bool
    xmin: float
    xmax: float
    target: Optional[float] = None
    description: str = ""


BENCHMARKS = {
    "Rosenbrock": Benchmark(
        name="Rosenbrock",
        func=rosenbrock,
        minimize=True,
        xmin=-5.12,
        xmax=5.12,
        target=1e-6,
        description="Classic narrow-valley function. Minimum 0 at x = (1, ..., 1).",
    ),
    "Arakawa": Benchmark(
        name="Arakawa",
        func=arakawa,
        minimize=False,
        xmin=0.0,
        xmax=30.0,
        target=None,
        description="Multi-modal Gaussian-modulated sine surface (maximization).",
    ),
}


# ---------------------------------------------------------------------------
# Configuration & individual
# ---------------------------------------------------------------------------

@dataclass
class GAConfig:
    benchmark: str = "Rosenbrock"
    nvariable: int = 16
    bits_per_var: int = 24
    npop: int = 200
    generations: int = 1000
    crossover_rate: float = 0.8
    mutation_rate: float = 0.05
    elitism: bool = True
    seed: Optional[int] = None


class Individual:
    __slots__ = ("genes", "fitness", "objective")

    def __init__(self, gene_length: int):
        self.genes: List[int] = [random.randint(0, 1) for _ in range(gene_length)]
        self.fitness: float = -float("inf")
        self.objective: float = float("nan")


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def gray_to_binary(gray: List[int]) -> List[int]:
    if not gray:
        return []
    out = [gray[0]]
    for i in range(1, len(gray)):
        out.append(gray[i] ^ out[i - 1])
    return out


def bits_to_int(bits: List[int]) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | b
    return v


def decode(ind: Individual, cfg: GAConfig, xmin: float, xmax: float) -> List[float]:
    bits = cfg.bits_per_var
    max_int = (1 << bits) - 1
    span = xmax - xmin
    out: List[float] = []
    idx = 0
    for _ in range(cfg.nvariable):
        seg = ind.genes[idx: idx + bits]
        integer = bits_to_int(gray_to_binary(seg))
        out.append(xmin + span / max_int * integer)
        idx += bits
    return out


# ---------------------------------------------------------------------------
# Genetic operators
# ---------------------------------------------------------------------------

def roulette_select(population: List[Individual]) -> Individual:
    fits = [ind.fitness for ind in population]
    min_f = min(fits)
    adj = [(f - min_f) + 1e-12 for f in fits]
    total = sum(adj)
    if total <= 0:
        return random.choice(population)
    pick = random.uniform(0, total)
    acc = 0.0
    for ind, w in zip(population, adj):
        acc += w
        if acc >= pick:
            return ind
    return population[-1]


def crossover(p1: Individual, p2: Individual, rate: float):
    L = len(p1.genes)
    c1 = Individual(L)
    c2 = Individual(L)
    if random.random() < rate:
        pt = random.randint(1, L - 1)
        c1.genes = p1.genes[:pt] + p2.genes[pt:]
        c2.genes = p2.genes[:pt] + p1.genes[pt:]
    else:
        c1.genes = p1.genes[:]
        c2.genes = p2.genes[:]
    return c1, c2


def mutate(ind: Individual, rate: float) -> None:
    for i in range(len(ind.genes)):
        if random.random() < rate:
            ind.genes[i] = 1 - ind.genes[i]


# ---------------------------------------------------------------------------
# GA runner (generator-based for live GUI updates)
# ---------------------------------------------------------------------------

@dataclass
class GenerationReport:
    generation: int
    best_objective: float
    mean_objective: float
    best_x: List[float]


def run_ga(cfg: GAConfig) -> Generator[GenerationReport, None, None]:
    if cfg.seed is not None:
        random.seed(cfg.seed)

    bench = BENCHMARKS[cfg.benchmark]
    xmin, xmax = bench.xmin, bench.xmax
    gene_length = cfg.nvariable * cfg.bits_per_var
    population = [Individual(gene_length) for _ in range(cfg.npop)]

    def evaluate(ind: Individual) -> None:
        x = decode(ind, cfg, xmin, xmax)
        obj = bench.func(x)
        ind.objective = obj
        ind.fitness = -obj if bench.minimize else obj

    for ind in population:
        evaluate(ind)

    for gen in range(cfg.generations):
        best = max(population, key=lambda i: i.fitness)
        mean_obj = sum(i.objective for i in population) / len(population)
        yield GenerationReport(
            generation=gen,
            best_objective=best.objective,
            mean_objective=mean_obj,
            best_x=decode(best, cfg, xmin, xmax),
        )

        if bench.target is not None:
            if bench.minimize and best.objective <= bench.target:
                return
            if (not bench.minimize) and best.objective >= bench.target:
                return

        new_pop: List[Individual] = []
        if cfg.elitism:
            elite = Individual(gene_length)
            elite.genes = best.genes[:]
            elite.fitness = best.fitness
            elite.objective = best.objective
            new_pop.append(elite)

        while len(new_pop) < cfg.npop:
            p1 = roulette_select(population)
            p2 = roulette_select(population)
            c1, c2 = crossover(p1, p2, cfg.crossover_rate)
            mutate(c1, cfg.mutation_rate)
            mutate(c2, cfg.mutation_rate)
            evaluate(c1)
            evaluate(c2)
            new_pop.append(c1)
            if len(new_pop) < cfg.npop:
                new_pop.append(c2)

        population = new_pop

    best = max(population, key=lambda i: i.fitness)
    mean_obj = sum(i.objective for i in population) / len(population)
    yield GenerationReport(
        generation=cfg.generations,
        best_objective=best.objective,
        mean_objective=mean_obj,
        best_x=decode(best, cfg, xmin, xmax),
    )


if __name__ == "__main__":
    cfg = GAConfig(benchmark="Rosenbrock", generations=500, seed=42)
    last = None
    for report in run_ga(cfg):
        if report.generation % 50 == 0:
            print(f"Gen {report.generation:4d}  best = {report.best_objective:.6e}")
        last = report
    if last is not None:
        print("Final best:", last.best_objective)
        print("Final x   :", last.best_x)
