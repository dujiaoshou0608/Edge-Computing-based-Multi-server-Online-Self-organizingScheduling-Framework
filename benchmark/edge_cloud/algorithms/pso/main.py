import numpy as np
from algorithms.objective import get_objective
from algorithms.objective import resource_n


class Task:
    """Task container used by the PSO scheduler."""

    def __init__(self, id, computation_cost, data_size, time_required):
        self.id = id
        self.computation_cost = computation_cost
        self.data_size = data_size
        self.time_required = time_required


class Server:
    """Server container for edge and cloud task assignment."""

    def __init__(self, id, capacity, is_edge):
        self.id = id
        self.capacity = capacity
        self.is_edge = is_edge
        self.tasks = []

    def add_task(self, task):
        self.tasks.append(task)
        self.capacity -= task[:resource_n]


class Particle:
    """Particle representation for task ordering search."""

    def __init__(self, position):
        self.position = position
        self.velocity = np.zeros_like(position)
        self.best_position = position
        self.best_reward = np.inf


class ParticleSwarmOptimization:
    """Particle swarm optimization baseline for edge-cloud task scheduling."""

    def __init__(self, task_list, edge_servers, cloud_server, transmission_delay):
        self.task_list = task_list
        self.edge_servers = edge_servers
        self.cloud_server = cloud_server
        self.transmission_delay = transmission_delay
        self.particle_n = 50
        self.iteration_n = 300
        self.inertia = 0.5
        self.cognitive_weight = 1.0
        self.social_weight = 1.0
        self.task_n = len(task_list)
        self.particles = []
        self.global_best_position = None
        self.global_best_reward = np.inf

    def run(self):
        self.initialize_particles()
        self.global_best_position = self.particles[0].position
        self.global_best_reward = self.calculate_path_reward(self.global_best_position)
        for _ in range(self.iteration_n):
            for particle in self.particles:
                particle.velocity = self.update_velocity(particle)
                particle.position = self.update_position(particle)
                particle_reward = self.calculate_path_reward(particle.position)
                if particle_reward < particle.best_reward:
                    particle.best_reward = particle_reward
                    particle.best_position = particle.position
                if particle_reward < self.global_best_reward:
                    self.global_best_reward = particle_reward
                    self.global_best_position = particle.position
        edge_task_list, cloud_task_list = self.get_task_lists(self.global_best_position)
        return edge_task_list, cloud_task_list

    def initialize_particles(self):
        for _ in range(self.particle_n):
            position = np.random.permutation(self.task_n)
            particle = Particle(position)
            self.particles.append(particle)

    def update_velocity(self, particle):
        cognitive_component = self.cognitive_weight * np.random.rand() * (particle.best_position - particle.position)
        social_component = self.social_weight * np.random.rand() * (self.global_best_position - particle.position)
        velocity = self.inertia * particle.velocity + cognitive_component + social_component
        return velocity

    def update_position(self, particle):
        position = np.argsort(np.argsort(particle.position + particle.velocity))
        return position

    def calculate_path_reward(self, path):
        edge_task_list, cloud_task_list = self.get_task_lists(path)
        objective = get_objective(edge_task_list, cloud_task_list, self.transmission_delay)
        return objective.reward

    def get_task_lists(self, best_position):
        edge_task_list = []
        cloud_task_list = []

        for server in self.edge_servers:
            server.capacity = np.array([1, 1, 1, 1], dtype=float)
            server.tasks = []
        self.cloud_server.tasks = []

        for task_id in best_position:
            task = self.task_list[task_id]
            assigned = False
            for server in self.edge_servers:
                if np.all(server.capacity >= task[:resource_n]):
                    server.add_task(task)
                    edge_task_list.append(task.tolist())
                    assigned = True
                    break
            if not assigned:
                self.cloud_server.add_task(task)
                cloud_task_list.append(task.tolist())

        edge_task_list = np.array(edge_task_list)
        cloud_task_list = np.array(cloud_task_list)
        if(cloud_task_list.shape[0] == 0):
            cloud_task_list = np.empty((0, 6))

        return edge_task_list, cloud_task_list


def get_idx_list(task_list, dataset, delay):
    """
    PSO scheduling baseline.

    The particle population size is 50 and the number of iterations is 300.
    """
    edge_servers = [Server(i, np.array([1, 1, 1, 1], dtype=float), is_edge=True) for i in range(5)]
    cloud_server = Server(0, np.inf, is_edge=False)
    pso = ParticleSwarmOptimization(task_list, edge_servers, cloud_server, delay)
    edge_task_list, cloud_task_list = pso.run()
    return edge_task_list, cloud_task_list
