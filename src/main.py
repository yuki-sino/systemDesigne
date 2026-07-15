import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import Counter
from copy import deepcopy as cp

from OffAgent import OffPolicyAgent
from Sim import sim
import Policy as pol
import Policy_yuki_sino as yuki
import Policy_24rd172 as yasu
from Env3 import Env3

from mpl_toolkits.axes_grid1 import make_axes_locatable

from pathlib import Path


SAVE_DIR = Path("../ToMe/tmp")   # ここだけ変更すればOK
SAVE_DIR.mkdir(parents=True, exist_ok=True)
# main
episode = 1000
env = Env3()
agent = OffPolicyAgent(env, param=(0.1, 0.9, 0.1, 0.1), behavior_policies=[pol.e_greedy_distribution, yuki.mv, yasu.ucb], policy_rate=[1,0,0],  name='UCB')


steps_Q_e_greedy, countAll, last_path = sim(epi=episode, env=env, agent=agent)
map = np.zeros((env.width, env.height))
env.imaging(map)
env.draw_border(env._state, env._color_table)
env.draw_path(last_path)
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Map")
plt.savefig(SAVE_DIR / "path_map.png")
plt.show()
# # 結果
# plt.figure(figsize=(12.0, 6.0))
# plt.plot(np.arange(episode), steps_Q_e_greedy)
# plt.legend(
#     ['Q_e_greedy',
#      ],
#     loc='upper right'
# )
# plt.xlabel("Episode")
# plt.ylabel("Steps")
# plt.title("Learning Curve")
# plt.savefig(SAVE_DIR / "result.png")
# plt.show()

# visit_map = np.zeros((env.width, env.height))
# for (x, y), cnt in countAll.items():
#     visit_map[x][y] = cnt

# visit_map = np.log1p(visit_map)

# im = env.imaging(visit_map)
# env.draw_border(env._state, env._color_table)
# env.draw_path(last_path)
# plt.xlabel("X")
# plt.ylabel("Y")
# plt.title("Visit Count Map")
# ax = plt.gca()
# divider = make_axes_locatable(ax)
# cax = divider.append_axes("right", size="5%", pad=0.05)
# plt.colorbar(im, cax=cax, label="log(Visit Count + 1)")
# plt.savefig(SAVE_DIR / "visited_map.png")
# plt.show()

# q_map = np.zeros((env.width, env.height))

# for x in range(env.width):
#     for y in range(env.height):
#         q_map[x][y] = max(
#             agent._Q[((x, y), a)]
#             for a in agent._actions
#         )
# # q_map = np.log1p(q_map)
# im = env.imaging(q_map)
# env.draw_border(env._state, env._color_table)
# env.draw_path(last_path)
# plt.xlabel("X")
# plt.ylabel("Y")
# plt.title("Q-value Map")
# ax = plt.gca()
# divider = make_axes_locatable(ax)
# cax = divider.append_axes("right", size="5%", pad=0.05)

# plt.colorbar(im, cax=cax, label="Max Q-value")

# plt.savefig(SAVE_DIR / "q_map.png")
# plt.show()
# v_map = np.zeros((env.width, env.height))

# # for x in range(env.width):
# #     for y in range(env.height):
# #         v_map[x][y] = max(
# #             agent._V[((x, y), a)]
# #             for a in agent._actions
# #         )
# for x in range(env.width):
#     for y in range(env.height):
#         incoming_values = []
#         for a in agent._actions:
#             dx, dy = a
#             # このマス(x,y)に行動aで移動してくる元のマス(nx,ny)を逆算
#             nx, ny = x - dx, y - dy
#             if 0 <= nx < env.width and 0 <= ny < env.height:
#                 key = ((nx, ny), a)
#                 if key in agent._V:
#                     incoming_values.append(agent._V[key])

#         if incoming_values:
#             # 最大値にしたい場合
#             v_map[x][y] = max(incoming_values)
#             # 平均値にしたい場合はこちらに置き換え
#             # v_map[x][y] = sum(incoming_values) / len(incoming_values)
#         else:
#             v_map[x][y] = 0  # 流入するマスが無い場合のデフォルト値
# v_map = np.log1p(v_map)
# im = env.imaging(v_map)
# env.draw_border(env._state, env._color_table)
# env.draw_path(last_path)
# plt.xlabel("X")
# plt.ylabel("Y")
# plt.title("Variance Map")
# ax = plt.gca()
# divider = make_axes_locatable(ax)
# cax = divider.append_axes("right", size="5%", pad=0.05)
# plt.colorbar(im, cax=cax, label="log(Variance + 1)")
# plt.savefig(SAVE_DIR / "v_map.png")
# plt.show()
# print('last policy steps')
# print('  Q_e_greedy: \t{} steps'.format(steps_Q_e_greedy[-1]))
