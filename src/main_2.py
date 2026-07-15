"""
Sim.py は一切変更せず、sim() が返す
  ・countAll  : 学習全体を通した各マスの延べ訪問回数
  ・last_path : 最終エピソード(sim内部でpure greedyに切替済み)の経路
の2つだけを使い、env._state の値が 5, 6, 7 (分散マス) のセルへの
訪問回数を「学習時」と「最適経路時」で比較する棒グラフを作る。

src/ に置いて実行してください。

    cd src
    python experiment_variance_visits.py
"""

import numpy as np
import matplotlib.pyplot as plt

from OffAgent import OffPolicyAgent
from Sim import sim
import Policy as pol
import Policy_yuki_sino as yuki
import Policy_24rd172 as yasu
from Env3 import Env3

from pathlib import Path

from matplotlib.ticker import PercentFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable

# ---------------------------------------------------------
# 分散マス(state値 5,6,7)の座標一覧を取得
# ---------------------------------------------------------
def get_variance_cells(env):
    cells = []
    for x in range(env.width):
        for y in range(env.height):
            if env._state[x][y] in (5, 6, 7):
                cells.append((x, y))
    return set(cells)


# ---------------------------------------------------------
# countAll (学習時の延べ訪問回数) から、分散マスへの訪問回数だけ合算
# ---------------------------------------------------------
def count_variance_visits_learning(countAll, variance_cells):
    # return sum(cnt for (x, y), cnt in countAll.items() if (x, y) in variance_cells)
    return sum(cnt for (x, y), cnt in countAll.items() if (x, y) in variance_cells)


# ---------------------------------------------------------
# last_path (最適経路) 上で、分散マスに何回いたかをカウント
# ---------------------------------------------------------
def count_variance_visits_optimal(last_path, variance_cells):
    return sum(1 for s in last_path if s in variance_cells)


# ---------------------------------------------------------
# 1条件(policy_rate)につき Sim.sim() を1回実行し、
# 分散マスの「学習時訪問回数」「最適経路訪問回数」を返す
# ---------------------------------------------------------
def run_one(episode, label, env_, agent_):
    env = env_
    variance_cells = get_variance_cells(env)

    # agent = OffPolicyAgent(
    #     env,
    #     param=(0.1, 0.9, 0.1, 0.1),
    #     behavior_policies=[pol.e_greedy_distribution, yuki.mv, yasu.ucb],
    #     policy_rate=policy_rate,
    #     name=label
    # )
    agent = agent_

    steps, countAll, last_path = sim(epi=episode, env=env, agent=agent)

    learn_visits = count_variance_visits_learning(countAll, variance_cells)
    optimal_visits = count_variance_visits_optimal(last_path, variance_cells)

    learn_ratio = learn_visits / sum(countAll.values())
    optimal_ratio = optimal_visits / len(last_path)

    print(f"[{label}] Learn V visited ratio = {learn_ratio}")
    print(f"[{label}] Optim V visited ratio     = {optimal_ratio}")

    return steps, learn_ratio, optimal_ratio, countAll, last_path


if __name__ == '__main__':
    EPISODE = 1000  # main.py と同じ設定
    N_RUNS = 10

    mv_learn_list, mv_optimal_list = [], []
    ucb_learn_list, ucb_optimal_list = [], []
    SAVE_DIR = Path("../ToMe")   # ここだけ変更すればOK
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    for i in range(N_RUNS):
        RUN_DIR = SAVE_DIR  / "mv" / f"run{i+1}"
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        env = Env3()
        agent = OffPolicyAgent(
            env,
            param=(0.1, 0.9, 0.1, 0.1),
            behavior_policies=[pol.greedy_distribution, yuki.mv, yasu.ucb],
            policy_rate=[1, 2, 0.2],
            name=f'MV high run{i}'
        )
        # MV高比重 (greedy:mv:ucb = 1:2:0.2)
        steps_Q_e_greedy, mv_learn, mv_optimal, countAll, last_path = run_one(
            episode=EPISODE, label=f'MV high run{i}', env_ = env, agent_= agent
        )

        # 結果
        plt.figure(figsize=(12.0, 6.0))
        plt.plot(np.arange(EPISODE), steps_Q_e_greedy)
        plt.legend(
            ['Q_e_greedy',
            ],
            loc='upper right'
        )
        plt.xlabel("Episode")
        plt.ylabel("Steps")
        plt.title("Learning Curve")
        plt.savefig(RUN_DIR / "result.png")
        # #plt.show()

        env.imaging()
        env.draw_border(env._state, env._color_table)
        env.draw_path(last_path)
        plt.savefig(RUN_DIR / "path_map.png")

        visit_map = np.zeros((env.width, env.height))
        for (x, y), cnt in countAll.items():
            visit_map[x][y] = cnt

        visit_map = np.log1p(visit_map)

        im = env.imaging(visit_map)
        env.draw_border(env._state, env._color_table)
        env.draw_path(last_path)
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.title("Visit Count Map")
        ax = plt.gca()
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax, label="log(Visit Count + 1)")
        plt.savefig(RUN_DIR / "visited_map.png")
        # #plt.show()

        q_map = np.zeros((env.width, env.height))

        for x in range(env.width):
            for y in range(env.height):
                q_map[x][y] = max(
                    agent._Q[((x, y), a)]
                    for a in agent._actions
                )
        # q_map = np.log1p(q_map)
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

        plt.savefig(RUN_DIR / "q_map.png")
        #plt.show()
        v_map = np.zeros((env.width, env.height))

        # for x in range(env.width):
        #     for y in range(env.height):
        #         v_map[x][y] = max(
        #             agent._V[((x, y), a)]
        #             for a in agent._actions
        #         )
        for x in range(env.width):
            for y in range(env.height):
                incoming_values = []
                for a in agent._actions:
                    dx, dy = a
                    # このマス(x,y)に行動aで移動してくる元のマス(nx,ny)を逆算
                    nx, ny = x - dx, y - dy
                    if 0 <= nx < env.width and 0 <= ny < env.height:
                        key = ((nx, ny), a)
                        if key in agent._V:
                            incoming_values.append(agent._V[key])

                if incoming_values:
                    # 最大値にしたい場合
                    v_map[x][y] = max(incoming_values)
                    # 平均値にしたい場合はこちらに置き換え
                    # v_map[x][y] = sum(incoming_values) / len(incoming_values)
                else:
                    v_map[x][y] = 0  # 流入するマスが無い場合のデフォルト値
        v_map = np.log1p(v_map)
        im = env.imaging(v_map)
        env.draw_border(env._state, env._color_table)
        env.draw_path(last_path)
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.title("Variance Map")
        ax = plt.gca()
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax, label="log(Variance + 1)")
        plt.savefig(RUN_DIR / "v_map.png")
        #plt.show()
        mv_learn_list.append(mv_learn)
        mv_optimal_list.append(mv_optimal)

        RUN_DIR = SAVE_DIR  / "greedy" / f"run{i+1}"
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        env = Env3()
        agent = OffPolicyAgent(
            env,
            param=(0.1, 0.9, 0.1, 0.1),
            behavior_policies=[pol.greedy_distribution, yuki.mv, yasu.ucb],
            policy_rate=[2, 1, 0.2],
            name=f'greedy high run{i}'
        )

        # greedy高比重 (greedy:mv:ucb = 2:1:0.2)
        steps_Q_e_greedy, ucb_learn, ucb_optimal, countAll, last_path = run_one(
            episode=EPISODE, label=f'greedy high run{i}', env_ = env, agent_= agent
        )

        # 結果
        plt.figure(figsize=(12.0, 6.0))
        plt.plot(np.arange(EPISODE), steps_Q_e_greedy)
        plt.legend(
            ['Q_e_greedy',
            ],
            loc='upper right'
        )
        plt.xlabel("Episode")
        plt.ylabel("Steps")
        plt.title("Learning Curve")
        plt.savefig(RUN_DIR / "result.png")
        #plt.show()

        visit_map = np.zeros((env.width, env.height))
        for (x, y), cnt in countAll.items():
            visit_map[x][y] = cnt

        visit_map = np.log1p(visit_map)

        im = env.imaging(visit_map)
        env.draw_border(env._state, env._color_table)
        env.draw_path(last_path)
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.title("Visit Count Map")
        ax = plt.gca()
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax, label="log(Visit Count + 1)")
        plt.savefig(RUN_DIR / "visited_map.png")
        #plt.show()

        q_map = np.zeros((env.width, env.height))

        for x in range(env.width):
            for y in range(env.height):
                q_map[x][y] = max(
                    agent._Q[((x, y), a)]
                    for a in agent._actions
                )
        # q_map = np.log1p(q_map)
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

        plt.savefig(RUN_DIR / "q_map.png")
        #plt.show()
        v_map = np.zeros((env.width, env.height))

        # for x in range(env.width):
        #     for y in range(env.height):
        #         v_map[x][y] = max(
        #             agent._V[((x, y), a)]
        #             for a in agent._actions
        #         )
        for x in range(env.width):
            for y in range(env.height):
                incoming_values = []
                for a in agent._actions:
                    dx, dy = a
                    # このマス(x,y)に行動aで移動してくる元のマス(nx,ny)を逆算
                    nx, ny = x - dx, y - dy
                    if 0 <= nx < env.width and 0 <= ny < env.height:
                        key = ((nx, ny), a)
                        if key in agent._V:
                            incoming_values.append(agent._V[key])

                if incoming_values:
                    # 最大値にしたい場合
                    v_map[x][y] = max(incoming_values)
                    # 平均値にしたい場合はこちらに置き換え
                    # v_map[x][y] = sum(incoming_values) / len(incoming_values)
                else:
                    v_map[x][y] = 0  # 流入するマスが無い場合のデフォルト値
        v_map = np.log1p(v_map)
        im = env.imaging(v_map)
        env.draw_border(env._state, env._color_table)
        env.draw_path(last_path)
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.title("Variance Map")
        ax = plt.gca()
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(im, cax=cax, label="log(Variance + 1)")
        plt.savefig(RUN_DIR / "v_map.png")
        #plt.show()
        ucb_learn_list.append(ucb_learn)
        ucb_optimal_list.append(ucb_optimal)

   # ---- 平均・標準偏差 ----
    mv_learn_mean, mv_learn_std = np.mean(mv_learn_list), np.std(mv_learn_list, ddof=1)
    mv_optimal_mean, mv_optimal_std = np.mean(mv_optimal_list), np.std(mv_optimal_list, ddof=1)
    ucb_learn_mean, ucb_learn_std = np.mean(ucb_learn_list), np.std(ucb_learn_list, ddof=1)
    ucb_optimal_mean, ucb_optimal_std = np.mean(ucb_optimal_list), np.std(ucb_optimal_list, ddof=1)
 
    # ---------------- 棒グラフ描画 ----------------
    labels = ['greedy:mv:ucb\n(1:2:0.2)', 'greedy:mv:ucb\n(2:1:0.2)']
    learn_values = [mv_learn_mean, ucb_learn_mean]
    learn_errs = [mv_learn_std, ucb_learn_std]
    optimal_values = [mv_optimal_mean, ucb_optimal_mean]
    optimal_errs = [mv_optimal_std, ucb_optimal_std]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 6))
    bars1 = ax.bar(x - width/2, learn_values, width, yerr=learn_errs, capsize=5,
                    label=f'Learning', color='#8800ff')
    bars2 = ax.bar(x + width/2, optimal_values, width, yerr=optimal_errs, capsize=5,
                    label=f'Optimal path', color='#ff5500')

    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel('Visited ratio')
    ax.set_title('Variance-cell visit ratio')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    # for bars, values in ((bars1, learn_values), (bars2, optimal_values)):
    #     for bar, val in zip(bars, values):
    #         height = bar.get_height()
    #         ax.annotate(f'{val*100:.2f}%',
    #                     xy=(bar.get_x() + bar.get_width() / 2, height),
    #                     xytext=(0, 3), textcoords="offset points",
    #                     ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig("../ToMe/variance_visit_comparison.png")
    #plt.show()
    # ---------------- 箱ひげ図(run毎のばらつきをそのまま見せる) ----------------
    # fig2, (ax_learn, ax_optimal) = plt.subplots(1, 2, figsize=(10, 6))
 
    # ax_learn.boxplot([mv_learn_list, ucb_learn_list], labels=labels)
    # ax_learn.set_ylabel('Visited ratio')
    # ax_learn.set_title('Learn: V visited ratio (per run)')
 
    # ax_optimal.boxplot([mv_optimal_list, ucb_optimal_list], labels=labels)
    # ax_optimal.set_ylabel('Visited ratio')
    # ax_optimal.set_title('Optim: V visited ratio (per run)')
 
    # plt.tight_layout()
    # plt.savefig("../ToMe/variance_visit_boxplot.png")
    # #plt.show()
 
    print()
    print(f"MV高比重 : 学習時 mean={mv_learn_mean:.4f}(±{mv_learn_std:.4f}), "
          f"最適経路 mean={mv_optimal_mean:.4f}(±{mv_optimal_std:.4f})")
    print(f"greedy高比重: 学習時 mean={ucb_learn_mean:.4f}(±{ucb_learn_std:.4f}), "
          f"最適経路 mean={ucb_optimal_mean:.4f}(±{ucb_optimal_std:.4f})")