"""Train the player network by self-play: the same network plays both players of a jogo (jogo_env.py), each from
what it senses of the other, and learns from both sides with PPO.

    uv run python train_player.py --out runs/player1 --minutes 15 [--init runs/player0/last.pt]
    uv run python train_player.py --eval runs/player1/last.pt --minutes 6      # how its jogos go

The network gives a choice (go on in the ginga, duck, an esquiva to a side, or a kick: a categorical) and where the
ginga walks (a Gaussian). It runs on the CPU and costs nothing: the bodies are played from their clips. log.jsonl
gets a line per iteration: the mean reward per decision, and how the jogos went (jogo_env.summary).
"""

import argparse
from collections import deque
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from jogo_env import CHOICES, DECIDE, EARN, KEEP, NAV, OBS, JogoEnv, summary
from roda import STEP
from train import RunningNorm, mlp

GAMMA, LAMBDA, CLIP, ENTROPY = 0.99, 0.95, 0.2, 0.03
EPOCHS, MINIBATCH = 4, 1024


class Player(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = mlp(OBS, len(CHOICES) + NAV, hidden=(128, 128))
        self.critic = mlp(OBS, 1, hidden=(128, 128))
        self.log_std = nn.Parameter(torch.full((NAV,), -0.5))
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()

    def distributions(self, obs: torch.Tensor):
        out = self.actor(obs)
        return torch.distributions.Categorical(logits=out[:, : len(CHOICES)]), torch.distributions.Normal(out[:, len(CHOICES) :], self.log_std.exp())

    def log_prob(self, obs: torch.Tensor, act: torch.Tensor):
        """Of an action (the choice, then the walk) under the policy, and the choice's entropy."""
        choice, walk = self.distributions(obs)
        return choice.log_prob(act[:, 0].long()) + walk.log_prob(act[:, 1:]).sum(-1), choice.entropy()

    def act(self, obs: torch.Tensor, explore: bool = True):
        choice, walk = self.distributions(obs)
        act = torch.cat([choice.sample()[:, None].float(), walk.sample() if explore else walk.mean], dim=1)
        return act, self.log_prob(obs, act)[0], self.critic(obs).squeeze(-1)


def jogos(conn, seeds: list[int], choices: str, tell: str | None, touch_penalty: float, keep: tuple[float, float]) -> None:
    """A process playing several jogos: it takes both players' actions for each and answers with their inputs,
    rewards, whether the jogo ended (a new one has started) and the inputs it ended on; "tally" asks for the counts."""
    envs = [JogoEnv(seed, choices=choices, tell=tell, touch_penalty=touch_penalty, keep=keep) for seed in seeds]
    conn.send(np.stack([env.observe() for env in envs]))
    while (message := conn.recv()) is not None:
        if isinstance(message, str):
            conn.send([env.tally() for env in envs])
            continue
        obs, rewards, over, last = [], [], [], []
        for env, actions in zip(envs, message):
            seen, reward, done = env.step(actions)
            last.append(seen)
            obs.append(env.reset() if done else seen)
            rewards.append(reward)
            over.append(done)
        conn.send((np.stack(obs), np.stack(rewards), np.array(over), np.stack(last)))


class Jogos:
    """Jogos played side by side in `workers` processes, their players flattened: 2 × envs rows."""

    def __init__(
        self,
        envs: int,
        workers: int,
        choices: str = "data/choices.json",
        tell: str | None = None,
        touch_penalty: float = EARN["touch"],
        keep: tuple[float, float] = KEEP,
    ):
        self.pipes, self.sizes = [], [len(part) for part in np.array_split(np.arange(envs), workers)]
        seed = 0
        for size in self.sizes:
            here, there = mp.Pipe()
            mp.Process(target=jogos, args=(there, list(range(seed, seed + size)), choices, tell, touch_penalty, keep), daemon=True).start()
            self.pipes.append(here)
            seed += size
        self.obs = np.concatenate([pipe.recv() for pipe in self.pipes]).reshape(-1, OBS)

    def step(self, actions: np.ndarray):
        parts = np.split(actions.reshape(-1, 2, 1 + NAV), np.cumsum(self.sizes)[:-1])
        for pipe, part in zip(self.pipes, parts):
            pipe.send(part)
        obs, rewards, over, last = (np.concatenate(x) for x in zip(*[pipe.recv() for pipe in self.pipes]))
        self.obs = obs.reshape(-1, OBS)
        return rewards.reshape(-1), np.repeat(over, 2), last.reshape(-1, OBS)

    def tally(self) -> dict:
        for pipe in self.pipes:
            pipe.send("tally")
        counts = [count for pipe in self.pipes for count in pipe.recv()]
        return {key: sum(count[key] for count in counts) for key in counts[0]}

    def close(self) -> None:
        for pipe in self.pipes:
            pipe.send(None)


def load(path: str) -> tuple[Player, RunningNorm]:
    data = torch.load(path, weights_only=False)
    player, norm = Player(), RunningNorm(OBS)
    player.load_state_dict(data["player"])
    norm.mean, norm.var, norm.count = data["mean"], data["var"], data["count"]
    return player, norm


def save(path: Path, player: Player, norm: RunningNorm) -> None:
    torch.save({"player": player.state_dict(), "mean": norm.mean, "var": norm.var, "count": norm.count, "obs": OBS, "choices": CHOICES}, path)


def evaluate(path: str, minutes: float, choices: str = "data/choices.json", tell: str | None = None, keep: tuple[float, float] = KEEP) -> None:
    player, norm = load(path)
    env = JogoEnv(seed=1000, choices=choices, tell=tell, keep=keep)
    obs = env.observe()
    for _ in range(round(minutes * 60 / (DECIDE * STEP))):
        with torch.no_grad():
            act = player.act(torch.from_numpy(norm(obs).astype(np.float32)), explore=False)[0].numpy()
        obs, _, over = env.step(act)
        if over:
            obs = env.reset()
    print(json.dumps(summary(env.tally())))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/player")
    parser.add_argument("--init", help="checkpoint to start from")
    parser.add_argument("--eval", help="a checkpoint to play --minutes of jogos with, instead of training")
    parser.add_argument("--minutes", type=float, default=15)
    parser.add_argument("--envs", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--entropy", type=float, default=ENTROPY)
    parser.add_argument("--choices", default="data/choices.json")
    parser.add_argument("--tell", help="frozen tell.pt wind-up detector to feed during self-play (Early AI)")
    parser.add_argument("--touch-penalty", type=float, default=EARN["touch"], help="reward penalty when bodies touch")
    parser.add_argument("--keep-min", type=float, default=KEEP[0], help="minimum preferred distance between hips (m)")
    parser.add_argument("--keep-max", type=float, default=KEEP[1], help="maximum preferred distance between hips (m)")
    parser.add_argument("--warm", type=int, default=0, help="iterations at the start that train only the critic: for an --init that was taught (teach_player.py) and has none")
    args = parser.parse_args()
    keep = (args.keep_min, args.keep_max)
    if args.eval:
        return evaluate(args.eval, args.minutes, args.choices, args.tell, keep)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    player, norm = load(args.init) if args.init else (Player(), RunningNorm(OBS))
    optimizer = torch.optim.Adam(player.parameters(), lr=args.lr)
    envs = Jogos(args.envs, args.workers, args.choices, args.tell, args.touch_penalty, keep)
    T, N = args.horizon, 2 * args.envs
    obs_buf, act_buf = np.zeros((T, N, OBS), np.float32), np.zeros((T, N, 1 + NAV), np.float32)
    logp_buf, rew_buf, done_buf, val_buf = (np.zeros((T, N), np.float32) for _ in range(4))
    value = lambda x: player.critic(torch.from_numpy(norm(x).astype(np.float32))).squeeze(-1).numpy()

    start, iteration = time.time(), 0
    recent: deque[float] = deque(maxlen=10)
    best_reward = -float("inf")
    with open(out / "log.jsonl", "a") as log:
        while time.time() - start < args.minutes * 60:
            earned = 0.0
            for t in range(T):
                norm.update(envs.obs)
                obs_buf[t] = norm(envs.obs)
                with torch.no_grad():
                    act, logp, val = player.act(torch.from_numpy(obs_buf[t]))
                act_buf[t], logp_buf[t], val_buf[t] = act.numpy(), logp.numpy(), val.numpy()
                reward, over, last = envs.step(act_buf[t])
                earned += float(reward.mean()) / T
                with torch.no_grad():
                    # A jogo cut off by the clock is worth what its last moment promised.
                    rew_buf[t] = reward + GAMMA * over * value(last)
                done_buf[t] = over
            with torch.no_grad():
                following = value(envs.obs)
            adv, gae = np.zeros((T, N), np.float32), 0.0
            for t in reversed(range(T)):
                alive = 1.0 - done_buf[t]
                gae = rew_buf[t] + GAMMA * following * alive - val_buf[t] + GAMMA * LAMBDA * alive * gae
                adv[t], following = gae, val_buf[t]
            data = [torch.from_numpy(x.reshape(T * N, *x.shape[2:])) for x in (obs_buf, act_buf, logp_buf, adv, adv + val_buf)]
            for _ in range(EPOCHS):
                for idx in torch.randperm(T * N).split(MINIBATCH):
                    obs, act, old, advantage, ret = (x[idx] for x in data)
                    logp, entropy = player.log_prob(obs, act)
                    ratio = (logp - old).exp()
                    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
                    policy = -torch.min(ratio * advantage, ratio.clamp(1 - CLIP, 1 + CLIP) * advantage).mean()
                    learns = float(iteration >= args.warm)
                    loss = learns * policy + 0.5 * (player.critic(obs).squeeze(-1) - ret).pow(2).mean() - learns * args.entropy * entropy.mean()
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(player.parameters(), 0.5)
                    optimizer.step()
            iteration += 1
            line = {"iteration": iteration, "minutes": round((time.time() - start) / 60, 1), "reward": round(earned, 4), "std": round(float(player.log_std.detach().exp().mean()), 3), **summary(envs.tally())}
            log.write(json.dumps(line) + "\n")
            log.flush()
            recent.append(earned)
            if len(recent) >= 10:
                avg = sum(recent) / len(recent)
                if avg > best_reward:
                    best_reward = avg
                    save(out / "best.pt", player, norm)
            if iteration % 10 == 0:
                save(out / "last.pt", player, norm)
    save(out / "last.pt", player, norm)
    envs.close()


if __name__ == "__main__":
    main()
