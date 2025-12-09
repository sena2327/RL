from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from solver import SimpleJumpEnv

env = SimpleJumpEnv()
check_env(env)  # Gymの仕様チェック

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    learning_rate=3e-4,
)

model.learn(total_timesteps=300000)

# 学習後に、各ステージごとにテストする
for stage_id in range(3):
    print(f"=== Test stage_id = {stage_id} ===")
    for episode in range(3):  # 各ステージで3エピソード見る
        obs, info = env.reset(options={"stage_id": stage_id})
        total_reward = 0.0
        for t in range(600):
            env.render()
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            print(f"stage={stage_id} ep={episode} t={t:3d}, "
                  f"x={env.px:6.2f}, y={env.py:6.2f}, a={action}, r={reward: .3f}")

            if terminated or truncated:
                print("done:", "terminated" if terminated else "truncated",
                      " total_reward=", total_reward,
                      " stage_id=", stage_id)
                break