import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pygame


class SimpleJumpEnv(gym.Env):
    """
    固定ステージで、プレイヤーが上に登るだけのミニ環境
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self):
        super().__init__()

        # アクション空間: 0=何もしない, 1=左, 2=右, 3=ジャンプ
        self.action_space = spaces.Discrete(4)

        # 観測空間: [px, py, vx, vy, dx_next, dy_next, dist_left, dist_right]
        # そこまで厳密じゃなくていいので「十分大きい範囲」を取る
        high = np.array(
            [20.0,  20.0,  20.0,  50.0,  20.0,  20.0,  20.0,  20.0],  # vy だけ少し大きめ
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        # マルチステージ定義
        # 各ステージは {"platforms": [...], "goal_y": float} という形
        self.stages = [
            {
                # もともとの斜めステージ
                "platforms": [
                    {"x": 0.0,  "y": 0.0,  "w": 4.0},
                    {"x": 4.0,  "y": 2.5,  "w": 4.0},
                    {"x": 8.0,  "y": 5.0,  "w": 4.0},
                    {"x": 12.0, "y": 7.5,  "w": 4.0},
                    {"x": 16.0, "y": 10.0, "w": 4.0},
                ],
                "goal_y": 11.0,
            },
            {
                # 縦一直線で少し簡単なステージ
                "platforms": [
                    {"x": 0.0, "y": 0.0,  "w": 6.0},
                    {"x": -5.0, "y": 2.5,  "w": 6.0},
                    {"x": -7.0, "y": 5.0,  "w": 6.0},
                    {"x": -5.0, "y": 7.5,  "w": 6.0},
                    {"x": -2.0, "y": 10.0, "w": 6.0},
                ],
                "goal_y": 10.1,  # 最上段に乗ればクリア扱い
            },
            {
                # 横方向のギャップが少し広いステージ（難しめ）
                "platforms": [
                    {"x": -2.0, "y": 0.0,  "w": 4.0},
                    {"x": 3.0,  "y": 2.5,  "w": 3.0},
                    {"x": 1.0,  "y": 5.0,  "w": 3.0},
                    {"x": 5.0, "y": 7.5,  "w": 3.0},
                    {"x": 8.0, "y": 10.0, "w": 3.0},
                ],
                "goal_y": 11.0,
            },
        ]
        self.current_stage_id = 0
        self.death_y = -5.0

        # 物理パラメータ
        self.dt = 1.0 / 60.0
        self.gravity = -20.0
        self.move_speed = 8.0
        self.jump_speed = 13.0

        # 描画関連（pygame）
        self.screen = None
        self.clock = None
        self.window_width = 600
        self.window_height = 800
        self.scale = 40.0  # ワールド座標→画面座標のスケール

        self.reset()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        # ステージ選択
        # options に "stage_id" があればそれを使う（評価用）
        if options is not None and "stage_id" in options:
            self.current_stage_id = int(options["stage_id"]) % len(self.stages)
        else:
            # なければランダムにステージを選択（学習用）
            self.current_stage_id = int(self.np_random.integers(0, len(self.stages)))

        stage = self.stages[self.current_stage_id]
        self.platforms = stage["platforms"]
        self.goal_y = stage["goal_y"]
        self.death_y = -5.0

        # プレイヤー初期状態
        self.px = 0.0
        self.py = 1.0
        self.vx = 0.0
        self.vy = 0.0
        self.on_ground = True
        self.steps = 0

        obs = self._get_obs()
        return obs, {"stage_id": self.current_stage_id}

    def _get_next_platform(self):
        # 現在高さより上にある足場の中で、一番近いもの
        above = [p for p in self.platforms if p["y"] > self.py]
        if not above:
            return None
        return min(above, key=lambda p: p["y"])

    def _get_obs(self):
        # 次の足場（現在の高さより上で最も近いもの）
        p_next = self._get_next_platform()
        if p_next is None:
            dx_next = 0.0
            dy_next = 0.0
        else:
            dx_next = p_next["x"] - self.px
            dy_next = p_next["y"] - self.py

        # 現在乗っている足場の左右端までの距離
        dist_left = 0.0
        dist_right = 0.0
        # 「足場の上に立っている」とみなせるものを探す
        for p in self.platforms:
            half_w = p["w"] / 2.0
            left = p["x"] - half_w
            right = p["x"] + half_w
            top = p["y"]
            # y が足場高さとほぼ一致していて、x が範囲内ならその足場の上にいるとみなす
            if abs(self.py - top) < 1e-3 and left <= self.px <= right:
                dist_left = self.px - left
                dist_right = right - self.px
                break

        obs = np.array(
            [self.px, self.py, self.vx, self.vy, dx_next, dy_next, dist_left, dist_right],
            dtype=np.float32,
        )

        # 観測空間の範囲にクリップしておくと安心
        obs = np.clip(obs, self.observation_space.low, self.observation_space.high)
        return obs

    def render(self):
        """
        pygame を使って簡易描画する。
        ppo.py のテスト時にだけ呼ばれる想定。
        """
        # 初回呼び出し時に pygame の初期化とウィンドウ作成
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.window_width, self.window_height))
            pygame.display.set_caption("SimpleJumpEnv")
            self.clock = pygame.time.Clock()

        # イベント処理（閉じるボタンなど）
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        # 背景を塗りつぶし
        self.screen.fill((30, 30, 30))

        # y 軸が上向きになるように変換し、カメラがプレイヤーを追従する
        def world_to_screen(x, y):
            # カメラの中心をプレイヤー位置に合わせる
            cam_x = self.px
            cam_y = self.py
            sx = int(self.window_width / 2 + (x - cam_x) * self.scale)
            sy = int(self.window_height / 2 - (y - cam_y) * self.scale)
            return sx, sy

        # 足場を描画
        for p in self.platforms:
            half_w = p["w"] / 2.0
            left = p["x"] - half_w
            right = p["x"] + half_w
            top = p["y"]

            sx_left, sy_top = world_to_screen(left, top)
            sx_right, _ = world_to_screen(right, top)
            plat_width = sx_right - sx_left
            plat_height = 10  # ピクセル高さ
            rect = pygame.Rect(sx_left, sy_top, plat_width, plat_height)
            pygame.draw.rect(self.screen, (80, 120, 200), rect)

        # プレイヤーを描画（小さな四角）
        px, py = self.px, self.py
        sx, sy = world_to_screen(px, py)
        player_size = 12
        player_rect = pygame.Rect(
            sx - player_size // 2,
            sy - player_size,
            player_size,
            player_size,
        )
        pygame.draw.rect(self.screen, (220, 220, 50), player_rect)

        # 画面更新
        pygame.display.flip()
        if self.clock is not None:
            self.clock.tick(60)

    def close(self):
        if self.screen is not None:
            pygame.display.quit()
            pygame.quit()
            self.screen = None
            self.clock = None

    def step(self, action):
        self.steps += 1
        reward = 0.0
        terminated = False
        truncated = False

        # --- 入力処理 ---
        if action == 1:   # 左
            self.vx = -self.move_speed
        elif action == 2: # 右
            self.vx = self.move_speed
        else:
            self.vx *= 0.9

        if action == 3 and self.on_ground:
            self.vy = self.jump_speed
            self.on_ground = False

        # --- 物理更新 ---
        old_py = self.py
        self.vy += self.gravity * self.dt
        self.px += self.vx * self.dt
        self.py += self.vy * self.dt

        landed_on_platform = False
        self.on_ground = False
        for p in self.platforms:
            half_w = p["w"] / 2.0
            left = p["x"] - half_w
            right = p["x"] + half_w
            top = p["y"]

            if old_py >= top and self.py <= top:
                if left <= self.px <= right and self.vy <= 0.0:
                    self.py = top
                    self.vy = 0.0
                    self.on_ground = True
                    landed_on_platform = True
                    break

        dy = self.py - old_py
        reward += 0.01 * dy
        
        if landed_on_platform and dy > 0:
            reward += 0.2

        if self.py >= self.goal_y:
            reward += 2.0
            terminated = True

        if self.py < self.death_y:
            reward -= 1.0
            terminated = True

        if self.steps > 500:
            truncated = True

        reward -= 0.0001

        obs = self._get_obs()
        info = {}
        return obs, reward, terminated, truncated, info