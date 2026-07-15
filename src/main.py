import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import Counter
from copy import deepcopy as cp
import seaborn as sns

from OffAgent import OffPolicyAgent
from Sim import sim
import Policy as pol
import Policy_yuki_sino as yuki
import Policy_24rd172 as yasu
from Env3 import Env3

from mpl_toolkits.axes_grid1 import make_axes_locatable

# main
episode = 350
env = Env3()
agent = OffPolicyAgent(env, param=(0.1, 0.9, 0.1, 0.1), behavior_policies=[pol.e_greedy_distribution, yuki.mv, yasu.ucb], policy_rate=[1,0,0],  name='UCB')
agent2 = OffPolicyAgent(env, param=(0.1, 0.9, 1200, 0.1), behavior_policies=[pol.e_greedy_distribution, yuki.mv, yasu.ucb], policy_rate=[0,0,1],  name='e-greedy')

steps_Q_e_greedy2, countAll2, last_path2 = sim(epi=episode, env=env, agent=agent2)
steps_Q_e_greedy, countAll, last_path = sim(epi=episode, env=env, agent=agent)

# 結果
width, height = 14, 10
heatmap_data = np.zeros((height, width))
for (x, y), count in countAll.items():
    heatmap_data[y, x] = count 
plt.figure(figsize=(10, 6))
sns.heatmap(
    heatmap_data, 
    annot=True, 
    fmt=".0f", 
    cmap="Reds", 
    #linewidths=0.8,
    #linecolor="white",
    #annot_kws={"size": 10}
)
if last_path:
      x_coords = [p[0] + 0.5 for p in last_path]
      y_coords = [p[1] + 0.5 for p in last_path]
      plt.plot(x_coords, y_coords, color="blue", linewidth=3, label="Final Path", zorder=3)
      plt.scatter(x_coords[0], y_coords[0], color="green", s=150, edgecolors="black", label="Start", zorder=4)
      plt.scatter(x_coords[-1], y_coords[-1], color="yellow", s=150, edgecolors="black", label="Goal", zorder=4)
      plt.legend(loc="upper right")
plt.title("State Visitation Heatmap")
#plt.savefig("../ToMe/count.png")


plt.figure(figsize=(12.0, 6.0))
plt.plot(np.arange(episode), steps_Q_e_greedy,label='e-greedy')
plt.plot(np.arange(episode), steps_Q_e_greedy2,label='UCB')
plt.ylim(0, 4000)
plt.legend()
plt.xlabel("Episode")
plt.ylabel("Steps")
plt.title("Learning Curve")
plt.savefig("../ToMe/result.png")


plt.figure(figsize=(12.0, 6.0))
plt.plot(np.arange(episode), steps_Q_e_greedy,label='e-greedy')
plt.plot(np.arange(episode), steps_Q_e_greedy2,label='UCB')
plt.ylim(0, 1000)
plt.legend()
plt.xlabel("Episode")
plt.ylabel("Steps")
plt.title("Learning Curve")
plt.savefig("../ToMe/result2.png")


q_map = np.zeros((env.width, env.height))

for x in range(env.width):
    for y in range(env.height):
        q_map[x][y] = max(
            agent._Q[((x, y), a)]
            for a in agent._actions
        )
im = env.imaging(q_map)
env.draw_border(env._state, env._color_table)
env.draw_path(last_path)
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Q-value Map")
ax = plt.gca()
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.05)
plt.colorbar(im, cax=cax, label="Max Q-value")
#plt.savefig("../ToMe/q_map.png")


q_map = np.zeros((env.width, env.height))
for x in range(env.width):
    for y in range(env.height):
        q_map[x][y] = max(
            agent._Q[((x, y), a)]
            for a in agent._actions
        )
im = env.imaging(q_map)
env.draw_border(env._state, env._color_table)
env.draw_path(last_path2)
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Q-value Map")
ax = plt.gca()
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.05)
plt.colorbar(im, cax=cax, label="Max Q-value")
#plt.savefig("../ToMe/q_map2.png")

plt.show()