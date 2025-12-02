# src/rl_hyperheuristic.py
"""
Esqueleto de agente RL que usa transfer learning desde el modelo AmazonMLP
para controlar la búsqueda (hiper-heurística) sobre el CVRPTW.

Pendiente/para desarrollar por etapas:
- Definir mejor el vector de estado.
- Ajustar hiperparámetros de RL.
- Generar instancias tipo Amazon (si quieres usar el modelo en VRPTW real de Amazon).
"""

from typing import List, Tuple
from copy import deepcopy
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from cvrptw_solomon import CVRPTWInstance, evaluate_solution
from alns_heuristic import (
    build_greedy_initial_solution,
    two_opt_solution,
    random_removal,
    shaw_removal,
    greedy_insert,
)
from ml_amazon_supervised import AmazonMLP


class HyperHeuristicQNet(nn.Module):
    """
    Red Q(s, a) que reutiliza la estructura de AmazonMLP como backbone
    (transfer learning).
    """

    def __init__(self, state_dim: int, n_actions: int):
        super().__init__()
        # backbone: capas internas (puedes copiar de AmazonMLP si quieres)
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.head = nn.Linear(64, n_actions)

    def forward(self, x):
        z = self.backbone(x)
        q = self.head(z)
        return q


class HeuristicSelectionEnv:
    """
    Entorno simplificado:
    - Estado: vector con información del mejor y actual valor del objetivo, violaciones, progreso, etc.
    - Acción: índice del operador de destrucción (0: random_removal, 1: shaw_removal, ...).
    """

    def __init__(self, instance: CVRPTWInstance, max_steps: int = 200):
        self.instance = instance
        self.max_steps = max_steps

        self.destroy_ops = [random_removal, shaw_removal]
        self.repair = greedy_insert

        self.reset()

    def _compute_state(self) -> np.ndarray:
        # ejemplo básico de features de estado
        total_dist, cap_viol, time_viol, obj = evaluate_solution(self.instance, self.current)
        best_dist, best_cap_viol, best_time_viol, best_obj = evaluate_solution(
            self.instance, self.best
        )
        step_ratio = self.step_count / max(1, self.max_steps)

        # normalizaciones muy simples
        n_customers = len(self.instance.customers) - 1
        dist_norm = total_dist / (n_customers * 100.0)
        best_dist_norm = best_dist / (n_customers * 100.0)

        state = np.array(
            [
                dist_norm,
                best_dist_norm,
                cap_viol,
                time_viol,
                best_cap_viol,
                best_time_viol,
                step_ratio,
            ],
            dtype=np.float32,
        )
        return state

    def reset(self):
        self.current = build_greedy_initial_solution(self.instance)
        self.current = two_opt_solution(self.instance, self.current)
        self.best = deepcopy(self.current)
        self.step_count = 0
        return self._compute_state()

    def step(self, action: int):
        """
        Aplica un operador de destrucción+reparación seleccionado por el agente.
        """
        self.step_count += 1

        destroy = self.destroy_ops[action % len(self.destroy_ops)]
        n_customers = len(self.instance.customers) - 1
        q = max(1, int(0.1 * n_customers))  # puedes tunear esto

        partial, removed = destroy(self.instance, self.current, q)
        candidate = self.repair(self.instance, partial, removed)
        candidate = two_opt_solution(self.instance, candidate)

        cur_dist, cur_cap_viol, cur_time_viol, cur_obj = evaluate_solution(
            self.instance, self.current
        )
        cand_dist, cand_cap_viol, cand_time_viol, cand_obj = evaluate_solution(
            self.instance, candidate
        )
        best_dist, best_cap_viol, best_time_viol, best_obj = evaluate_solution(
            self.instance, self.best
        )

        # reward = mejora en el objetivo (positivo si bajamos el obj)
        reward = float(cur_obj - cand_obj)

        # actualizamos current y best si corresponde
        self.current = candidate
        if cand_obj < best_obj:
            self.best = deepcopy(candidate)

        next_state = self._compute_state()
        done = self.step_count >= self.max_steps

        return next_state, reward, done


def train_dqn(
    instance: CVRPTWInstance,
    episodes: int = 50,
    max_steps: int = 200,
    gamma: float = 0.99,
    lr: float = 1e-3,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay: float = 0.995,
):
    """
    Entrenamiento DQN muy simplificado sobre el entorno HeuristicSelectionEnv.
    Este esqueleto usa la red HyperHeuristicQNet.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entrenando DQN en device: {device}")

    env = HeuristicSelectionEnv(instance, max_steps=max_steps)
    n_actions = len(env.destroy_ops)

    # dimensión del estado (según _compute_state)
    state_dim = env._compute_state().shape[0]

    q_net = HyperHeuristicQNet(state_dim=state_dim, n_actions=n_actions).to(device)
    target_net = HyperHeuristicQNet(state_dim=state_dim, n_actions=n_actions).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(q_net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    memory = []
    max_memory = 5000
    batch_size = 64

    epsilon = epsilon_start

    def select_action(state_vec: np.ndarray) -> int:
        if random.random() < epsilon:
            return random.randrange(n_actions)
        with torch.no_grad():
            s = torch.from_numpy(state_vec).unsqueeze(0).to(device)
            q_vals = q_net(s)
            return int(q_vals.argmax().item())

    for ep in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0.0

        for step in range(max_steps):
            action = select_action(state)
            next_state, reward, done = env.step(action)
            total_reward += reward

            # almacenamos en la memoria
            memory.append((state, action, reward, next_state, done))
            if len(memory) > max_memory:
                memory.pop(0)

            state = next_state

            # entrenamiento DQN
            if len(memory) >= batch_size:
                batch = random.sample(memory, batch_size)
                states_b, actions_b, rewards_b, next_states_b, dones_b = zip(*batch)

                states_t = torch.from_numpy(np.stack(states_b)).to(device)
                actions_t = torch.tensor(actions_b, dtype=torch.long).to(device)
                rewards_t = torch.tensor(rewards_b, dtype=torch.float32).to(device)
                next_states_t = torch.from_numpy(np.stack(next_states_b)).to(device)
                dones_t = torch.tensor(dones_b, dtype=torch.float32).to(device)

                q_values = q_net(states_t)
                q_values = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    next_q_values = target_net(next_states_t).max(1)[0]
                    target = rewards_t + gamma * (1.0 - dones_t) * next_q_values

                loss = loss_fn(q_values, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if done:
                break

        # actualizamos red objetivo y epsilon
        if ep % 5 == 0:
            target_net.load_state_dict(q_net.state_dict())
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

        print(f"[episodio {ep}/{episodes}] total_reward={total_reward:.2f}  epsilon={epsilon:.3f}")

    return q_net



