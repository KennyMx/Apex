import torch, argparse, json
from stable_baselines3 import PPO
from race import Race, root, SESSIONS

torch.set_num_threads(1)


class Actor(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.body = p.mlp_extractor.policy_net
        self.head = p.action_net

    def forward(self, x):
        return self.head(self.body(x)).clamp(-1.0, 1.0)


def train(rounds):
    env = Race(list(SESSIONS))
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=1024,
        n_epochs=5,
        batch_size=128,
        learning_rate=0.00045,
        policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.35),
        seed=42,
        device="cpu",
    )
    actor = Actor(model.policy)
    history = []
    best = 9999
    for r in range(rounds):
        model.learn(8192, reset_num_timesteps=False)
        laps = {}
        with torch.no_grad():
            for name in SESSIONS:
                test = Race(name)
                obs, _ = test.reset(options={"start": 0})
                while True:
                    action = actor(torch.from_numpy(obs)).numpy()
                    obs, _, done, tr, info = test.step(action)
                    if done or tr:
                        break
                laps[name] = round(test.steps * 0.05, 2) if info["finish"] else None
        lap = sum(laps.values()) if all(laps.values()) else None
        history.append(dict(steps=model.num_timesteps, laps=laps))
        print(history[-1], flush=True)
        if r in (0, 7):
            torch.onnx.export(
                actor,
                torch.zeros(1, 30),
                str(root / f"models/step{r+1}.onnx"),
                input_names=["sensors"],
                output_names=["action"],
                opset_version=17,
            )
        if lap and lap < best:
            best = lap
            model.save(root / "models/ppo")
            torch.onnx.export(
                actor,
                torch.zeros(1, 30),
                str(root / "models/apex.onnx"),
                input_names=["sensors"],
                output_names=["action"],
                opset_version=17,
            )
        (root / "results/training.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=16)
    train(parser.parse_args().rounds)
