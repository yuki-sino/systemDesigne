import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib import colormaps  # cm.get_cmap の代わり
from matplotlib.patches import Rectangle
from collections import Counter
from copy import deepcopy as cp

from Env2 import Env2

class Env3(Env2):

    def __init__(self, post_coordinates=(0, 0), pos_goal=(13, 9)):
        super().__init__()
        self._size = {'width': 14, 'height': 10}
        
        self._coordinates = post_coordinates
        self._s = post_coordinates
        self._goal = pos_goal

        self.R_GOAL = 1.0
        self.R_CLIFF = -100.0
        self.R_WALL = -1.0
        self.R_STEP = -1.0
        self.R_GAUSS_MU = -1.0
        self.R_GAUSS_SIGMA_1 = 3.0
        self.R_GAUSS_SIGMA_2 = 2.0
        self.R_GAUSS_SIGMA_3 = 1.5

        self._state = [
            [1,0,0,0,0,0,0,0,0,0],
            [0,0,5,5,3,3,0,0,0,0],
            [3,3,0,0,0,0,0,0,0,0],
            [3,3,3,3,0,0,0,0,4,4],
            [0,0,0,0,0,0,4,4,0,0],
            [0,0,0,0,0,4,0,0,0,0],
            [0,0,0,5,4,0,0,0,0,0],
            [0,0,0,0,0,0,0,4,4,0],
            [0,7,6,5,4,4,4,0,0,0],
            [0,7,6,5,4,0,0,0,0,0],
            [0,0,0,5,4,0,0,4,4,4],
            [0,0,6,0,0,0,0,0,0,0],
            [0,0,0,0,0,0,4,0,0,0],
            [0,0,0,0,0,4,0,0,0,2],
        ]
        self._color_table = {
            0: None,        # 通常マス
            1: "limegreen", # スタート
            2: "#ffae00", # ゴール
            3: "red",       # 崖
            4: "black",     # 壁
            5: "#8400ff", # 分散
            6: "#ad58ff",
            7: "#d1a2ff",
        }

        self._stateBackUp = cp(self._state)

    def init_episode(self):
        self._coordinates = self._s
        self._state = cp(self._stateBackUp)

    def update(self, action):
        dif_x, dif_y = action
        coordinate_x, coordinate_y = self._coordinates

        # 次の座標を計算
        next_x = self._limit_pos(coordinate_x + dif_x, 'width')
        next_y = self._limit_pos(coordinate_y + dif_y, 'height')

        r = 0
        term = False

        # 移動先の状態に応じた判定
        state_val = self._state[next_x][next_y]

        if state_val == 2:  # ゴール判定
            r = self.R_GOAL
            term = True
        elif state_val == 3:  # 崖判定
            r = self.R_CLIFF
            next_x, next_y = self._s
        elif state_val == 4:  # 壁にぶつかった際の判定
            next_x, next_y = coordinate_x, coordinate_y
            r = self.R_WALL
        elif state_val == 5:
            r = random.gauss(self.R_GAUSS_MU, self.R_GAUSS_SIGMA_1)
            # r = max(-5.0, min(3.0, raw_r))
        elif state_val == 6:
            r = random.gauss(self.R_GAUSS_MU, self.R_GAUSS_SIGMA_2)
            # r = max(-5.0, min(3.0, raw_r))
        elif state_val == 7:
            r = random.gauss(self.R_GAUSS_MU, self.R_GAUSS_SIGMA_3)
            # r = max(-5.0, min(3.0, raw_r))
        else:  # 通常の道
            r = self.R_STEP

        self._state[coordinate_x][coordinate_y] = cp(self._stateBackUp[coordinate_x][coordinate_y])
        self._coordinates = (next_x, next_y)
        self._state[next_x][next_y] = 1

        return r, (next_x, next_y), term

    def draw_border(self, border_map, color_table):
        ax = plt.gca()
        goal_x, goal_y = self._goal
        border_map[goal_x][goal_y] = 2

        for x in range(self.width):
            for y in range(self.height):
                value = border_map[x][y]
                color = color_table.get(value)
                if color is None:
                    continue

                rect = Rectangle(
                    (x, y),
                    1, 1,
                    fill = False,
                    # fill=True,
                    # facecolor=color,
                    edgecolor=color,
                    linewidth=3
                )
                ax.add_patch(rect)
                
    def imaging(self, list2d = None):


        plt.figure(figsize=(6, 6))
        ax = plt.gca()
        ax.set_xlim(0, self.width)
        ax.set_ylim(self.height, 0)
        ax.set_aspect('equal')  # ← これを追加：1データ単位あたりの縦横ピクセル比を揃える

        rows = np.arange(self.width + 1)
        cols = np.arange(self.height + 1)
        X, Y = np.meshgrid(rows, cols)
        im = None
        if list2d is not None:
            C = list(map(list, zip(*list2d)))

            im = plt.pcolor(X, Y, C, cmap="Blues")

        plt.grid(True, which='both', axis='both', linestyle='-', color='k')
        return im

    def draw_path(self, path, linewidth=3, from_col = 'green', to_col = 'purple'):
        if len(path) < 2:
            return

        # 非推奨の cm.get_cmap から colormaps へ変更
        cmap = colormaps["summer"]

        xs = [x + 0.5 for x, y in path]
        ys = [y + 0.5 for x, y in path]

        n = len(path)
        for i in range(n - 1):
            t = i / (n - 2) if n > 2 else 0

            plt.plot(
                [xs[i], xs[i + 1]],
                [ys[i], ys[i + 1]],
                color=cmap(t),
                linewidth=linewidth,
                zorder=10
            )

        plt.scatter(xs[0], ys[0], color="green", s=40, zorder=11)
        plt.scatter(xs[-1], ys[-1], color="yellow", s=40, zorder=11)