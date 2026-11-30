import os as _os, sys as _sys
_MOO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # moo/ (population.py, utils.py)
if _MOO_ROOT not in _sys.path:
    _sys.path.insert(0, _MOO_ROOT)
import numpy as np
import random
import multiprocessing
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/..")
from moo_algorithm.metric import cal_hv_front
from population import Population, Individual

# Các hàm dưới đây được vector hóa bằng numpy nhưng cho kết quả giống hệt bản vòng lặp gốc (cùng giá trị, cùng thứ
# tự cá thể, cùng lượng số ngẫu nhiên tiêu thụ) -> cùng seed cho ra đúng lời giải như trước, chỉ nhanh hơn.


def _objectives_matrix(indi_list):
    return np.asarray([ind.objectives for ind in indi_list], dtype=float)


def _dominance_matrix(F):
    """D[i, j] <=> cá thể i trội cá thể j (giống Individual.dominates, tolerance = 0)."""
    A, B = F[:, None, :], F[None, :, :]
    return (A <= B).all(axis=2) & (A < B).any(axis=2)


def cal_knee_point(pop):
    return np.minimum(_objectives_matrix(pop.indivs).min(axis=0), 1e9)


def cal_nadir_point(pop):
    nadir_point = np.maximum(_objectives_matrix(pop.indivs).max(axis=0), -1e9)
    # Bản gốc lấy thêm max trên mặt không trội của một mẫu 1/3 quần thể; mẫu là tập con của quần thể nên không thể
    # làm nadir tăng -> bỏ phép sắp xếp không trội (O(n^2) + deepcopy), chỉ giữ lời gọi random.sample để chuỗi số
    # ngẫu nhiên (và do đó kết quả) không đổi.
    random.sample(pop.indivs, int(len(pop.indivs) / 3))
    return nadir_point


def NonDominatedSort(SP):
    """Các cá thể không bị trội trong SP (theo thứ tự trong SP)."""
    if not SP:
        return []
    D = _dominance_matrix(_objectives_matrix(SP))
    return [SP[i] for i in np.flatnonzero(~D.any(axis=0))]


def Generation_PFG(pop, GK, knee_point, nadir_point, sigma):
    knee_point = np.asarray(knee_point, dtype=float)
    d = (np.asarray(nadir_point, dtype=float) - knee_point + 2 * sigma) / GK
    grid = np.floor_divide(_objectives_matrix(pop.indivs) - knee_point + sigma, d)
    PFG = [[[] for _ in range(GK)] for _ in range(len(knee_point))]
    for j in range(len(knee_point)):
        cells, col = PFG[j], grid[:, j]
        for idx in np.flatnonzero((col >= 0) & (col < GK)):
            cells[int(col[idx])].append(pop.indivs[idx])
    return PFG


def fast_nondominated_sort(indi_list):
    """Các front (danh sách cá thể), thứ tự trong mỗi front giống bản vòng lặp gốc (kể cả front rỗng ở cuối).
    Gán `rank`; không lưu `dominated_solutions` lên cá thể."""
    if len(indi_list) == 0:
        return [[]]
    D = _dominance_matrix(_objectives_matrix(indi_list))
    count = D.sum(axis=0)
    # Bản gốc: q vào front kế tiếp khi duyệt tới kẻ trội cuối cùng của nó trong front hiện tại (p theo thứ tự
    # front), các q cùng p theo chỉ số tăng -> sắp theo (vị trí kẻ trội cuối, chỉ số).
    current = np.flatnonzero(count == 0)
    fronts_idx = [current]
    while len(current) > 0:
        sub = D[current]
        count = count - sub.sum(axis=0)
        cand = np.flatnonzero((count == 0) & sub.any(axis=0))
        if len(cand) > 1:
            last = len(current) - 1 - np.argmax(sub[::-1][:, cand], axis=0)
            cand = cand[np.lexsort((cand, last))]
        current = cand
        fronts_idx.append(current)

    fronts = []
    for r, idx in enumerate(fronts_idx):
        front = [indi_list[i] for i in idx]
        for ind in front:
            ind.rank = r
            ind.domination_count = 0
            ind.dominated_solutions = None
        fronts.append(front)
    return fronts


def find_nearest_knee(knee_point, indi_list):
    """Cá thể gần knee_point nhất (khoảng cách Euclid bình phương; hòa -> cá thể đứng trước, như bản gốc)."""
    diff = np.asarray(knee_point, dtype=float) - _objectives_matrix(indi_list)
    dist = (diff ** 2).sum(axis=1)
    i = int(np.argmin(dist))
    return indi_list[i] if dist[i] < 1e9 else None


def _de_trial(base, trial, CR):
    """Kẹp trial về [-pi, pi] (= Individual.repair) rồi lai nhị thức với base: gen i giữ base[i] nếu
    random.random() > CR. Gọi random.random() đúng len(base) lần theo thứ tự gen, như vòng lặp gốc."""
    new_indi = Individual()
    trial = np.clip(trial, -np.pi, np.pi)
    n = len(base)
    rnd = random.random
    keep = np.fromiter((rnd() > CR for _ in range(n)), dtype=bool, count=n)
    trial[keep] = np.asarray(base)[keep]
    new_indi.chromosome = trial
    return new_indi


def rand_1(indi : Individual, indi1: Individual, indi2: Individual, F, CR):
    return _de_trial(indi.chromosome, indi.chromosome + F*(indi1.chromosome - indi2.chromosome), CR)

def best_1(indi : Individual, indi1: Individual, indi2: Individual, best: Individual, F, CR):
    return _de_trial(indi.chromosome, best.chromosome + F*(indi1.chromosome - indi2.chromosome), CR)

def current_to_best_1(indi : Individual, indi1: Individual, indi2: Individual, best: Individual, F, CR):
    return _de_trial(indi.chromosome, indi.chromosome + F*(best.chromosome - indi.chromosome)
                     + F*(indi1.chromosome - indi2.chromosome), CR)

def rand_best_1(indi: Individual, indi1: Individual, best: Individual, F, CR):
    return _de_trial(indi.chromosome, indi.chromosome + F*(best.chromosome - indi1.chromosome), CR)


class PFGMOEAPopulation(Population):
    def __init__(self, pop_size):
        super().__init__(pop_size)
        self.ParetoFront = []


    def fast_nondominated_sort_crowding_distance(self, indi_list):
        ParetoFront = fast_nondominated_sort(indi_list)
        for front in ParetoFront:
            self.calculate_crowding_distance(front)
        return ParetoFront

    def calculate_crowding_distance(self, front):
        # front.sort (ổn định) theo từng mục tiêu quyết định thứ tự cá thể về sau -> giữ nguyên cách làm gốc
        if len(front) > 0:
            solutions_num = len(front)
            for individual in front:
                individual.crowding_distance = 0

            for m in range(len(front[0].objectives)):
                front.sort(key=lambda individual: individual.objectives[m])
                front[0].crowding_distance = 10 ** 9
                front[solutions_num - 1].crowding_distance = 10 ** 9
                scale = front[-1].objectives[m] - front[0].objectives[m]   # = max - min (front đã sắp)
                if scale == 0: scale = 1
                for i in range(1, solutions_num - 1):
                    front[i].crowding_distance += (front[i + 1].objectives[m] - front[i - 1].objectives[m]) / scale

    # Crowding Operator
    def crowding_operator(self, individual, other_individual):
        if (individual.rank < other_individual.rank) or \
                ((individual.rank == other_individual.rank) and (
                        individual.crowding_distance > other_individual.crowding_distance)):
            return 1
        else:
            return -1

    def natural_selection(self):
        # Crowding chỉ tính cho các front được xét (bản gốc tính cho mọi front rồi bỏ phần lớn); kết quả như nhau vì
        # crowding / thứ tự của một front không phụ thuộc front khác, còn các front sau bị loại.
        fronts = fast_nondominated_sort(self.indivs)
        new_indivs = []
        new_fronts = []
        front_num = 0
        self.calculate_crowding_distance(fronts[0])
        while len(new_indivs) + len(fronts[front_num]) <= self.pop_size:
            new_indivs.extend(fronts[front_num])
            new_fronts.append(fronts[front_num])
            if len(new_indivs) == self.pop_size:
                break
            front_num += 1
            self.calculate_crowding_distance(fronts[front_num])
        self.calculate_crowding_distance(fronts[front_num])
        fronts[front_num].sort(key=lambda individual: individual.crowding_distance, reverse=True)
        number_remain = self.pop_size - len(new_indivs)
        new_indivs.extend(fronts[front_num][0:number_remain])
        new_fronts.append(fronts[front_num][0:number_remain])
        self.ParetoFront = new_fronts
        self.indivs = new_indivs


def run_pfgmoea(processing_number, problem, indi_list, pop_size, max_gen, GK, sigma, crossover_operator, mutation_operator, 
            crossover_rate, mutation_rate, cal_fitness):
    print("PFG MOEA")
    pop = PFGMOEAPopulation(pop_size)
    pop.pre_indi_gen(indi_list)

    pool = multiprocessing.Pool(processing_number)
    arg = []
    for individual in pop.indivs:
        arg.append((problem, individual))
    result = pool.starmap(cal_fitness, arg)
    for individual, fitness in zip(pop.indivs, result):
        individual.objectives = fitness

    pop.natural_selection()
    history_hv = []
    history_hv.append(cal_hv_front(pop.ParetoFront[0], np.ones(len(pop.ParetoFront[0][0].objectives))))
    print("Generation 0: ", history_hv[-1])
    history = {}
    # history[0] = [calculate_fitness(problem, i) for i in pop.ParetoFront[0]]

    for gen in range(max_gen):
        knee_point = cal_knee_point(pop)
        nadir_point = cal_nadir_point(pop)
        PFG = Generation_PFG(pop, GK, knee_point, nadir_point, sigma)
        offspring = []

        for j in range(len(knee_point)):
            for i in range(GK - 1):
                if len(PFG[j][i]) > 1:
                    for indi in PFG[j][i]:
                        if (random.random() < crossover_rate) and (len(PFG[j][i+ 1]) >1):
                            other_indi = random.choice(PFG[j][i + 1])
                            off1, off2 = crossover_operator(problem, indi, other_indi)
                            if random.random() < mutation_rate:
                                off1 = mutation_operator(problem, off1)
                                off2 = mutation_operator(problem, off2)
                            offspring.append(off1)
                            offspring.append(off2)

        arg = []
        for individual in offspring:
            arg.append((problem, individual))
        result = pool.starmap(cal_fitness, arg)
        for individual, fitness in zip(offspring, result):
            individual.objectives = fitness
        pop.indivs.extend(offspring)
        pop.natural_selection()
        history_hv.append(cal_hv_front(pop.ParetoFront[0], np.ones(len(pop.ParetoFront[0][0].objectives))))
        print("Generation {}: ".format(gen + 1), history_hv[-1])

        # history[gen + 1] = [calculate_fitness(problem, i) for i in pop.ParetoFront[0]]

    pool.close()

    # return pop.ParetoFront[0]

    # result = []
    # for each in pop.ParetoFront[0]:
    #     result.append(each.objectives)
    # return result

    # print(history)
    return history_hv

def run_pfgmoea_rand_1(processing_number, problem, indi_list, pop_size, max_gen, GK, sigma, F, CR, cal_fitness):
    print("PFG MOEA rand 1")
    pop = PFGMOEAPopulation(pop_size)
    pop.pre_indi_gen(indi_list)
    history = {}
    pool = multiprocessing.Pool(processing_number)
    arg = []
    for individual in pop.indivs:
        arg.append((problem, individual))
    result = pool.starmap(cal_fitness, arg)
    for individual, fitness in zip(pop.indivs, result):
        individual.objectives = fitness

    pop.natural_selection()
    print("Generation 0: Done")
    Pareto_store = []
    for indi in pop.ParetoFront[0]:
        Pareto_store.append(list(indi.objectives))
    history[0] = Pareto_store

    for gen in range(max_gen):
        knee_point = cal_knee_point(pop)
        nadir_point = cal_nadir_point(pop)
        PFG = Generation_PFG(pop, GK, knee_point, nadir_point, sigma)
        offspring = []

        for j in range(len(knee_point)):
            for i in range(GK - 1):
                 for indi in PFG[j][i]:
                    if (len(PFG[j][i+ 1]) >1):
                        indi1 = random.choice(PFG[j][i + 1])
                        indi2 = random.choice(PFG[j][i + 1])
                        new_indi = rand_1(indi, indi1, indi2, F, CR)
                        offspring.append(new_indi)
        arg = []
        for individual in offspring:
            arg.append((problem, individual))
        result = pool.starmap(cal_fitness, arg)
        for individual, fitness in zip(offspring, result):
            individual.objectives = fitness
        pop.indivs.extend(offspring)
        pop.natural_selection()
        print("Generation {}: Done".format(gen + 1))
        Pareto_store = []
        for indi in pop.ParetoFront[0]:
            Pareto_store.append(list(indi.objectives))
        history[gen + 1] = Pareto_store


    pool.close()
    print("PFG MOEA rand 1 Done: ", cal_hv_front(pop.ParetoFront[0], np.ones(len(pop.ParetoFront[0][0].objectives))))
    return history

def run_pfgmoea_best_1(processing_number, problem, indi_list, pop_size, max_gen, GK, sigma, F, CR, cal_fitness):
    print("PFG MOEA best 1")
    pop = PFGMOEAPopulation(pop_size)
    pop.pre_indi_gen(indi_list)

    pool = multiprocessing.Pool(processing_number)
    arg = []
    for individual in pop.indivs:
        arg.append((problem, individual))
    result = pool.starmap(cal_fitness, arg)
    for individual, fitness in zip(pop.indivs, result):
        individual.objectives = fitness

    pop.natural_selection()
    history_hv = []
    history_hv.append(cal_hv_front(pop.ParetoFront[0], np.ones(len(pop.ParetoFront[0][0].objectives))))
    print("Generation 0: ", history_hv[-1])
    history = {}
    # history[0] = [calculate_fitness(problem, i) for i in pop.ParetoFront[0]]

    for gen in range(max_gen):
        knee_point = cal_knee_point(pop)
        nadir_point = cal_nadir_point(pop)
        PFG = Generation_PFG(pop, GK, knee_point, nadir_point, sigma)
        offspring = []
        best_indi = find_nearest_knee(knee_point, pop.indivs)

        for j in range(len(knee_point)):
            for i in range(GK - 1):
                 for indi in PFG[j][i]:
                    if (len(PFG[j][i+ 1]) >1):
                        indi1 = random.choice(PFG[j][i + 1])
                        indi2 = random.choice(PFG[j][i + 1])
                        new_indi = best_1(indi, indi1, indi2, best_indi, F, CR)
                        offspring.append(new_indi)
        arg = []
        for individual in offspring:
            arg.append((problem, individual))
        result = pool.starmap(cal_fitness, arg)
        for individual, fitness in zip(offspring, result):
            individual.objectives = fitness
        pop.indivs.extend(offspring)
        pop.natural_selection()
        history_hv.append(cal_hv_front(pop.ParetoFront[0], np.ones(len(pop.ParetoFront[0][0].objectives))))
        print("Generation {}: ".format(gen + 1), history_hv[-1])

        # history[gen + 1] = [calculate_fitness(problem, i) for i in pop.ParetoFront[0]]

    pool.close()

    # return pop.ParetoFront[0]

    # result = []
    # for each in pop.ParetoFront[0]:
    #     result.append(each.objectives)
    # return result

    # print(history)
    return history_hv


def run_pfgmoea_best_1_pareto(processing_number, problem, indi_list, pop_size, max_gen, GK, sigma, F, CR, cal_fitness):
    print("PFG MOEA best 1")
    pop = PFGMOEAPopulation(pop_size)
    pop.pre_indi_gen(indi_list)

    pool = multiprocessing.Pool(processing_number)
    arg = []
    for individual in pop.indivs:
        arg.append((problem, individual))
    result = pool.starmap(cal_fitness, arg)
    for individual, fitness in zip(pop.indivs, result):
        individual.objectives = fitness

    pop.natural_selection()
    history = {}
    print("Generation 0: Done")
    Pareto_store = []
    for indi in pop.ParetoFront[0]:
        Pareto_store.append(list(indi.objectives))
    history[0] = Pareto_store

    for gen in range(max_gen):
        knee_point = cal_knee_point(pop)
        nadir_point = cal_nadir_point(pop)
        PFG = Generation_PFG(pop, GK, knee_point, nadir_point, sigma)
        offspring = []
        for j in range(len(knee_point)):
            for i in range(GK - 1):
                 for indi in PFG[j][i]:
                    if (len(PFG[j][i+ 1]) >1):
                        best_indi = np.random.choice(pop.ParetoFront[0])
                        indi1 = random.choice(PFG[j][i + 1])
                        indi2 = random.choice(PFG[j][i + 1])
                        new_indi = best_1(indi, indi1, indi2, best_indi, F, CR)
                        offspring.append(new_indi)
        arg = []
        for individual in offspring:
            arg.append((problem, individual))
        result = pool.starmap(cal_fitness, arg)
        for individual, fitness in zip(offspring, result):
            individual.objectives = fitness
        pop.indivs.extend(offspring)
        pop.natural_selection()
        print("Generation {}: Done".format(gen + 1))
        Pareto_store = []
        for indi in pop.ParetoFront[0]:
            Pareto_store.append(list(indi.objectives))
        history[gen + 1] = Pareto_store


    pool.close()
    print("PFG MOEA best 1 Done: ", cal_hv_front(pop.ParetoFront[0], np.ones(len(pop.ParetoFront[0][0].objectives)))  )

        # history[gen + 1] = [calculate_fitness(problem, i) for i in pop.ParetoFront[0]]

    pool.close()

    # return pop.ParetoFront[0]

    # result = []
    # for each in pop.ParetoFront[0]:
    #     result.append(each.objectives)
    # return result

    # print(history)
    return history

def run_pfgmoea_current_to_best_1(processing_number, problem, indi_list, pop_size, max_gen, GK, sigma, F, CR, cal_fitness):
    print("PFG MOEA current to best 1")
    pop = PFGMOEAPopulation(pop_size)
    pop.pre_indi_gen(indi_list)

    pool = multiprocessing.Pool(processing_number)
    arg = []
    for individual in pop.indivs:
        arg.append((problem, individual))
    result = pool.starmap(cal_fitness, arg)
    for individual, fitness in zip(pop.indivs, result):
        individual.objectives = fitness

    pop.natural_selection()
    history_hv = []
    history_hv.append(cal_hv_front(pop.ParetoFront[0], np.ones(len(pop.ParetoFront[0][0].objectives))))
    print("Generation 0: ", history_hv[-1])
    history = {}
    # history[0] = [calculate_fitness(problem, i) for i in pop.ParetoFront[0]]

    for gen in range(max_gen):
        knee_point = cal_knee_point(pop)
        nadir_point = cal_nadir_point(pop)
        PFG = Generation_PFG(pop, GK, knee_point, nadir_point, sigma)
        offspring = []
        best_indi = find_nearest_knee(knee_point, pop.indivs)

        for j in range(len(knee_point)):
            for i in range(GK - 1):
                 for indi in PFG[j][i]:
                    if (len(PFG[j][i+ 1]) >1):
                        indi1 = random.choice(PFG[j][i + 1])
                        indi2 = random.choice(PFG[j][i + 1])
                        new_indi = current_to_best_1(indi, indi1, indi2, best_indi, F, CR)
                        offspring.append(new_indi)
        arg = []
        for individual in offspring:
            arg.append((problem, individual))
        result = pool.starmap(cal_fitness, arg)
        for individual, fitness in zip(offspring, result):
            individual.objectives = fitness
        pop.indivs.extend(offspring)
        pop.natural_selection()
        history_hv.append(cal_hv_front(pop.ParetoFront[0], np.ones(len(pop.ParetoFront[0][0].objectives))))
        print("Generation {}: ".format(gen + 1), history_hv[-1])
        
        # history[gen + 1] = [calculate_fitness(problem, i) for i in pop.ParetoFront[0]]

    pool.close()
    return history_hv


def run_pfgmoea_rand_best_1(processing_number, problem, indi_list, pop_size, max_gen, GK, sigma, F, CR, cal_fitness):
    print("PFG MOEA rand best 1")
    pop = PFGMOEAPopulation(pop_size)
    pop.pre_indi_gen(indi_list)

    pool = multiprocessing.Pool(processing_number)
    arg = []
    for individual in pop.indivs:
        arg.append((problem, individual))
    result = pool.starmap(cal_fitness, arg)
    for individual, fitness in zip(pop.indivs, result):
        individual.objectives = fitness

    pop.natural_selection()
    history_hv = []
    history_hv.append(cal_hv_front(pop.ParetoFront[0], np.ones(len(pop.ParetoFront[0][0].objectives))))
    print("Generation 0: ", history_hv[-1])
    history = {}
    # history[0] = [calculate_fitness(problem, i) for i in pop.ParetoFront[0]]

    for gen in range(max_gen):
        knee_point = cal_knee_point(pop)
        nadir_point = cal_nadir_point(pop)
        PFG = Generation_PFG(pop, GK, knee_point, nadir_point, sigma)
        offspring = []
        best_indi = find_nearest_knee(knee_point, pop.indivs)

        for j in range(len(knee_point)):
            for i in range(GK - 1):
                 for indi in PFG[j][i]:
                    if (len(PFG[j][i+ 1]) >1):
                        indi1 = random.choice(PFG[j][i + 1])
                        new_indi = rand_best_1(indi, indi1, best_indi, F, CR)
                        offspring.append(new_indi)
        arg = []
        for individual in offspring:
            arg.append((problem, individual))
        result = pool.starmap(cal_fitness, arg)
        for individual, fitness in zip(offspring, result):
            individual.objectives = fitness
        pop.indivs.extend(offspring)
        pop.natural_selection()
        history_hv.append(cal_hv_front(pop.ParetoFront[0], np.ones(len(pop.ParetoFront[0][0].objectives))))
        print("Generation {}: ".format(gen + 1), history_hv[-1])

        # history[gen + 1] = [calculate_fitness(problem, i) for i in pop.ParetoFront[0]]

    pool.close()

    # return pop.ParetoFront[0]

    # result = []
    return history_hv

if __name__ == "__main__":
    # Chạy trên TD-TOP: python pfg_moea_knee.py --subfolder S/N10 [--filename ...] [--max-gen ...] (xem moo/utils.py)
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from utils import main
    main(algo="pfgmoea_rand1")
