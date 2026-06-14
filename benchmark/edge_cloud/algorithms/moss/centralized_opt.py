import numpy as np
import random


class CentralizedOptimizer:
    """
    Genetic algorithm optimizer for approximating the minimum average completion time.

    Each individual represents a server assignment for all tasks. Tasks assigned
    to the same server are executed in descending order of CPU demand.
    """

    def __init__(self, n_servers, pop_size=100, generations=200, mutation_rate=0.1):
        self.n_servers = n_servers
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate

    def _compute_total_completion_time(self, assignment, tasks):
        """Compute the total completion time for a given task assignment."""
        n_servers = self.n_servers
        server_tasks = [[] for _ in range(n_servers)]
        for task, srv in zip(tasks, assignment):
            server_tasks[srv].append(task)
        
        total_time = 0.0
        for task_list in server_tasks:
            if not task_list:
                continue
            task_list.sort(key=lambda t: -t.cpu)
            current_time = 0.0
            for task in task_list:
                duration = task.cpu / 1.0
                current_time += duration
                total_time += current_time
        return total_time

    def _fitness(self, assignment, tasks):
        """Use the reciprocal of total completion time as the fitness value."""
        total = self._compute_total_completion_time(assignment, tasks)
        return 1.0 / total if total > 0 else 0

    def _mutate(self, ind):
        idx = random.randint(0, len(ind)-1)
        ind[idx] = random.randint(0, self.n_servers-1)
        return ind

    def _crossover(self, p1, p2):
        if len(p1) <= 2:
            c1, c2 = p1.copy(), p2.copy()
            if random.random() < 0.5:
                c1, c2 = c2, c1
            return c1, c2
        point = random.randint(1, len(p1)-2)
        c1 = np.concatenate([p1[:point], p2[point:]])
        c2 = np.concatenate([p2[:point], p1[point:]])
        return c1, c2

    def optimize(self, tasks):
        """Return an approximate minimum average completion time."""
        n_tasks = len(tasks)
        pop = [np.random.randint(0, self.n_servers, n_tasks) for _ in range(self.pop_size)]
        best_fitness = -1
        best_ind = None

        for gen in range(self.generations):
            fitness = [self._fitness(ind, tasks) for ind in pop]
            max_fit = max(fitness)
            if max_fit > best_fitness:
                best_fitness = max_fit
                best_ind = pop[fitness.index(max_fit)].copy()

            new_pop = []
            for _ in range(self.pop_size // 2):
                i1 = random.randint(0, self.pop_size-1)
                i2 = random.randint(0, self.pop_size-1)
                p1 = pop[i1] if fitness[i1] > fitness[i2] else pop[i2]
                i1 = random.randint(0, self.pop_size-1)
                i2 = random.randint(0, self.pop_size-1)
                p2 = pop[i1] if fitness[i1] > fitness[i2] else pop[i2]
                c1, c2 = self._crossover(p1, p2)
                if random.random() < self.mutation_rate:
                    c1 = self._mutate(c1)
                if random.random() < self.mutation_rate:
                    c2 = self._mutate(c2)
                new_pop.extend([c1, c2])
            pop = new_pop[:self.pop_size]

        if best_ind is None:
            best_ind = pop[0]
        total_time = self._compute_total_completion_time(best_ind, tasks)
        avg_time = total_time / n_tasks
        return avg_time
