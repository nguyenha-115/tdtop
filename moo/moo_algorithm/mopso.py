import os as _os, sys as _sys
_MOO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # moo/ (population.py, utils.py)
if _MOO_ROOT not in _sys.path:
    _sys.path.insert(0, _MOO_ROOT)
import multiprocessing
import sys
import os
import numpy as np
from copy import deepcopy
from population import Population, Individual
from metric import cal_hv_front

V_MAX = 0.2 * (2 * np.pi)  # kẹp vận tốc: 20% độ rộng miền [-pi, pi]


class MOPSOPopulation(Population):
    def __init__(self, pop_size):
        super().__init__(pop_size)
        self.ParetoFront = []
        self.velocity = []
        self.personal_best = []
        self.personal_best_objectives = []
        self.global_best = None

    def initialize(self):
        self.velocity = [np.zeros_like(ind.chromosome) for ind in self.indivs]
        self.personal_best = [deepcopy(ind) for ind in self.indivs]
        self.personal_best_objectives = [ind.objectives for ind in self.indivs]
        self.update_global_best()

    def update_global_best(self):
        # chỉ tính mặt Pareto; leader được chọn riêng cho từng hạt trong update_velocity_and_position
        self.ParetoFront = self.fast_nondominated_sort(self.indivs)
        if len(self.ParetoFront) > 0:
            self.global_best = np.random.choice(self.ParetoFront[0])

    def fast_nondominated_sort(self, indi_list):
        ParetoFront = [[]]
        for individual in indi_list:
            individual.domination_count = 0
            individual.dominated_solutions = []
            for other_individual in indi_list:
                if individual.dominates(other_individual):
                    individual.dominated_solutions.append(other_individual)
                elif other_individual.dominates(individual):
                    individual.domination_count += 1
            if individual.domination_count == 0:
                individual.rank = 0
                ParetoFront[0].append(individual)
        i = 0
        while len(ParetoFront[i]) > 0:
            temp = []
            for individual in ParetoFront[i]:
                for other_individual in individual.dominated_solutions:
                    other_individual.domination_count -= 1
                    if other_individual.domination_count == 0:
                        other_individual.rank = i + 1
                        temp.append(other_individual)
            i = i + 1
            ParetoFront.append(temp)
        return ParetoFront

    def update_personal_best(self):
        for i, individual in enumerate(self.indivs):
            if individual.dominates(self.personal_best[i]):
                self.personal_best[i] = deepcopy(individual)
                self.personal_best_objectives[i] = individual.objectives
            elif not self.personal_best[i].dominates(individual) and np.random.rand() < 0.5:
                # không trội nhau -> chọn ngẫu nhiên
                self.personal_best[i] = deepcopy(individual)
                self.personal_best_objectives[i] = individual.objectives

    def update_velocity_and_position(self, w, c1, c2):
        # sao chép vị trí các leader TRƯỚC khi di chuyển: leader là phần tử của self.indivs,
        # nếu không thì các hạt sau sẽ bị kéo về vị trí đã bị thay đổi của leader
        leaders = [np.array(ind.chromosome, dtype=float) for ind in self.ParetoFront[0]]
        for i, individual in enumerate(self.indivs):
            leader = leaders[np.random.randint(len(leaders))]  # leader riêng cho từng hạt
            r1 = np.random.rand(len(individual.chromosome))
            r2 = np.random.rand(len(individual.chromosome))
            cognitive = c1 * r1 * (self.personal_best[i].chromosome - individual.chromosome)
            social = c2 * r2 * (leader - individual.chromosome)
            v = np.clip(w * self.velocity[i] + cognitive + social, -V_MAX, V_MAX)
            x = individual.chromosome + v
            v[(x < -np.pi) | (x > np.pi)] = 0.0  # chạm biên -> vận tốc chiều đó về 0
            self.velocity[i] = v
            individual.chromosome = x
            individual.repair()


def run_mopso(processing_number, problem, indi_list, pop_size, max_gen, w, c1, c2, cal_fitness):
    print("MOPSO")
    history = {}
    mopso_pop = MOPSOPopulation(pop_size)
    mopso_pop.pre_indi_gen(indi_list)
    pool = multiprocessing.Pool(processing_number)
    arg = [(problem, individual) for individual in mopso_pop.indivs]
    result = pool.starmap(cal_fitness, arg)
    for individual, fitness in zip(mopso_pop.indivs, result):
        individual.objectives = fitness
    mopso_pop.initialize()

    print("Generation 0: Done")
    Pareto_store = [list(indi.objectives) for indi in mopso_pop.ParetoFront[0]]
    history[0] = Pareto_store

    for gen in range(max_gen):
        mopso_pop.update_velocity_and_position(w, c1, c2)

        arg = [(problem, individual) for individual in mopso_pop.indivs]
        result = pool.starmap(cal_fitness, arg)
        for individual, fitness in zip(mopso_pop.indivs, result):
            individual.objectives = fitness

        mopso_pop.update_personal_best()
        mopso_pop.update_global_best()
        # không gọi natural_selection: nó sắp lại self.indivs làm lệch chỉ số với velocity / personal_best

        print(f"Generation {gen + 1}: Done")
        Pareto_store = [list(indi.objectives) for indi in mopso_pop.ParetoFront[0]]
        history[gen + 1] = Pareto_store

    pool.close()
    return history


if __name__ == "__main__":
    # Chạy trên TD-TOP: python mopso.py --subfolder S/N10 [--filename ...] [--max-gen ...] (xem moo/utils.py)
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from utils import main
    main(algo="mopso")
