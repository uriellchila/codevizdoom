# dqn_health.py
import os, argparse, random, time
from collections import deque, namedtuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from vizdoom import DoomGame, ScreenResolution, Mode

import cv2

# ------------------------------------------------------------
# Preprocesado
# ------------------------------------------------------------
def preprocess_rgb_to_84x84_gray(screen_buffer, out_size=(84, 84)):
    """
    Convierte frame RGB de ViZDoom a gris, reescala a 84x84 y normaliza a [0,1].
    Acepta (H,W,C) o (C,H,W). Devuelve (1,84,84) float32.
    """
    if screen_buffer is None:
        return None

    arr = np.asarray(screen_buffer)
    # Si viene como (C,H,W) -> (H,W,C)
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))

    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Esperaba imagen RGB con 3 canales, obtuve shape {arr.shape}")

    r = arr[:, :, 0].astype(np.float32)
    g = arr[:, :, 1].astype(np.float32)
    b = arr[:, :, 2].astype(np.float32)

    # Luma BT.601
    y = 0.299 * r + 0.587 * g + 0.114 * b

    # Redimensionar (cv2 recibe (W,H))
    y_resized = cv2.resize(y, out_size, interpolation=cv2.INTER_AREA)

    # Normalizar [0,1] y añadir canal
    y_norm = (y_resized / 255.0).astype(np.float32)
    return y_norm[None, :, :]  # (1,84,84)


# ------------------------------------------------------------
# Entorno con frame stacking
# ------------------------------------------------------------
class HealthGatheringEnv:
    def __init__(self, cfg_path, wad_path, visible=True, seed=0, stack=4):
        self.g = DoomGame()
        self.g.load_config(cfg_path)
        self.g.set_doom_scenario_path(wad_path)
        self.g.set_window_visible(bool(visible))
        self.g.set_screen_resolution(ScreenResolution.RES_640X480)
        self.g.set_mode(Mode.PLAYER)  # entrenar actuando
        self.g.init()

        # Acciones: [MOVE_LEFT, MOVE_RIGHT, MOVE_FORWARD]
        self.actions = [
            [True, False, False],   # LEFT
            [False, True, False],   # RIGHT
            [False, False, True],   # FORWARD
        ]
        self.n_actions = len(self.actions)

        self.stack = stack
        self.buf = deque(maxlen=stack)

        random.seed(seed)
        np.random.seed(seed)

    def _safe_frame(self):
        s = self.g.get_state()
        if s is None:
            # Avanza un tic sin acción intentando obtener frame
            self.g.advance_action(1, False)
            s = self.g.get_state()
            if s is None:
                return np.zeros((84, 84), dtype=np.float32)
        img = s.screen_buffer
        f = preprocess_rgb_to_84x84_gray(img)
        if f is None:
            return np.zeros((84, 84), dtype=np.float32)
        return f[0]  # (84,84)

    def reset(self):
        self.g.new_episode()
        self.buf.clear()
        f = self._safe_frame()
        for _ in range(self.stack):
            self.buf.append(f)
        return np.stack(self.buf, 0)  # (stack,84,84)

    def step(self, a_idx: int):
        action = self.actions[a_idx]
        reward = self.g.make_action(action)
        done = self.g.is_episode_finished()
        if not done:
            f = self._safe_frame()
            self.buf.append(f)
            obs = np.stack(self.buf, 0)
        else:
            # estado terminal: devuelve último stack
            obs = np.stack(self.buf, 0)
        return obs, float(reward), done

    def close(self):
        self.g.close()


# ------------------------------------------------------------
# Replay buffers
# ------------------------------------------------------------
Transition = namedtuple("Transition", ("s", "a", "r", "ns", "d"))

class ReplayBuffer:
    def __init__(self, cap=100_000):
        self.cap = cap
        self.buf = []
        self.pos = 0

    def __len__(self):
        return len(self.buf)

    def push(self, s, a, r, ns, d):
        t = Transition(s, a, r, ns, d)
        if len(self.buf) < self.cap:
            self.buf.append(t)
        else:
            self.buf[self.pos] = t
        self.pos = (self.pos + 1) % self.cap

    def sample(self, batch):
        idxs = np.random.randint(0, len(self.buf), size=batch)
        batch = [self.buf[i] for i in idxs]
        # pesos uniformes = 1
        w = np.ones(len(batch), dtype=np.float32)
        return idxs, batch, w

    def update_priorities(self, idxs, prios):
        # no-op en uniforme
        pass


class PrioritizedReplay:
    def __init__(self, cap=100_000, alpha=0.6, eps=1e-6):
        self.cap = cap
        self.alpha = alpha
        self.eps = eps
        self.buf = []
        self.pr = np.zeros(cap, dtype=np.float32)  # prioridades
        self.pos = 0
        self.max_p = 1.0

    def __len__(self):
        return len(self.buf)

    def push(self, s, a, r, ns, d):
        t = Transition(s, a, r, ns, d)
        if len(self.buf) < self.cap:
            self.buf.append(t)
        else:
            self.buf[self.pos] = t
        # nueva transición con prioridad máxima para exploración
        self.pr[self.pos] = self.max_p
        self.pos = (self.pos + 1) % self.cap

    def sample(self, batch, beta=0.4):
        n = len(self.buf)
        pr_valid = self.pr[:n]
        # p_i = (priority_i + eps)^alpha / sum
        p = np.power(pr_valid + self.eps, self.alpha)
        p = p / p.sum()
        idxs = np.random.choice(n, size=batch, p=p)
        batch_trans = [self.buf[i] for i in idxs]
        # IS weights: w_i = (N * p_i)^(-beta) / max_w
        w = np.power(n * p[idxs], -beta)
        w = w / (w.max() + 1e-8)
        return idxs, batch_trans, w.astype(np.float32)

    def update_priorities(self, idxs, td_abs):
        td_abs = np.asarray(td_abs, dtype=np.float32)
        for i, v in zip(idxs, td_abs):
            self.pr[i] = float(v)
            self.max_p = max(self.max_p, float(v))


# ------------------------------------------------------------
# Red Q (CNN)
# ------------------------------------------------------------
class QNet(nn.Module):
    def __init__(self, n_actions, in_c=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_c, 32, 8, stride=4), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2),   nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=1),   nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_c, 84, 84)
            flat = self.features(dummy).shape[1]
        self.head = nn.Sequential(
            nn.Linear(flat, 512), nn.ReLU(inplace=True),
            nn.Linear(512, n_actions)
        )

    def forward(self, x):
        x = self.features(x)
        return self.head(x)


# ------------------------------------------------------------
# Utils DQN
# ------------------------------------------------------------
def select_action(net, s_np, eps, device):
    if random.random() < eps:
        return random.randrange(net.head[-1].out_features)
    with torch.no_grad():
        t = torch.from_numpy(s_np).unsqueeze(0).to(device)  # (1,4,84,84)
        q = net(t.float())
        return int(q.argmax(dim=1).item())


def dqn_update(policy, target, optim_, batch, device, gamma=0.99,
               per=False, w_is=None):
    # Desempacar batch
    s = torch.from_numpy(np.stack([t.s for t in batch])).float().to(device)      # (B,4,84,84)
    a = torch.tensor([t.a for t in batch], dtype=torch.int64, device=device)     # (B,)
    r = torch.tensor([t.r for t in batch], dtype=torch.float32, device=device)   # (B,)
    ns = torch.from_numpy(np.stack([t.ns for t in batch])).float().to(device)    # (B,4,84,84)
    d = torch.tensor([t.d for t in batch], dtype=torch.float32, device=device)   # (B,)

    q = policy(s).gather(1, a.view(-1, 1)).squeeze(1)                            # (B,)
    with torch.no_grad():
        q_next = target(ns).max(1)[0]
        q_tgt = r + gamma * (1.0 - d) * q_next

    td = q - q_tgt
    loss = td.pow(2)
    if per and w_is is not None:
        w = torch.tensor(w_is, dtype=torch.float32, device=device)
        loss = loss * w
    loss = loss.mean()

    optim_.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
    optim_.step()

    return td.detach().abs().cpu().numpy(), float(loss.item())


# ------------------------------------------------------------
# Evaluación
# ------------------------------------------------------------
def evaluate(env, policy, device, episodes=5, eps=0.0):
    ret_sum = 0.0
    for _ in range(episodes):
        s = env.reset()
        done = False
        ep_ret = 0.0
        while not done:
            a = select_action(policy, s, eps, device)
            s, r, done = env.step(a)
            ep_ret += r
        ret_sum += ep_ret
    return ret_sum / episodes


# ------------------------------------------------------------
# Entrenamiento principal
# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="config/health_gathering.cfg")
    ap.add_argument("--wad", default="config/health_gathering.wad")
    ap.add_argument("--visible", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=120000)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--buf", type=int, default=100000)
    ap.add_argument("--warmup", type=int, default=10000)
    ap.add_argument("--target_sync", type=int, default=1000)
    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--eps_decay_steps", type=int, default=80000)
    ap.add_argument("--eval_every", type=int, default=20000)
    ap.add_argument("--eval_eps", type=float, default=0.0)
    ap.add_argument("--use_per", type=int, default=0)
    ap.add_argument("--per_alpha", type=float, default=0.6)
    ap.add_argument("--per_beta0", type=float, default=0.4)
    ap.add_argument("--per_beta1", type=float, default=1.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = HealthGatheringEnv(args.cfg, args.wad, visible=args.visible, seed=args.seed, stack=4)

    # Redes
    policy = QNet(env.n_actions).to(device)
    target = QNet(env.n_actions).to(device)
    target.load_state_dict(policy.state_dict())
    target.eval()

    optim_ = optim.Adam(policy.parameters(), lr=args.lr)

    # Buffer
    if args.use_per:
        rb = PrioritizedReplay(cap=args.buf, alpha=args.per_alpha)
    else:
        rb = ReplayBuffer(cap=args.buf)

    # Schedules
    def eps_at(step):
        frac = min(1.0, step / max(1, args.eps_decay_steps))
        return args.eps_start + (args.eps_end - args.eps_start) * frac

    def beta_at(step):
        if not args.use_per:
            return None
        T = max(1, args.steps - args.warmup)
        prog = np.clip((step - args.warmup) / T, 0.0, 1.0)
        return args.per_beta0 + (args.per_beta1 - args.per_beta0) * prog

    # Loop
    s = env.reset()
    episode_ret = 0.0
    start_time = time.time()

    for step in range(1, args.steps + 1):
        eps = eps_at(step)
        a = select_action(policy, s, eps, device)
        ns, r, d = env.step(a)
        rb.push(s, a, r, ns, float(d))
        s = ns
        episode_ret += r

        # Entrenamiento
        if len(rb) >= args.warmup:
            if args.use_per:
                beta = beta_at(step)
                idxs, batch, w = rb.sample(args.batch, beta=beta)
                td_abs, loss = dqn_update(policy, target, optim_, batch, device,
                                          gamma=args.gamma, per=True, w_is=w)
                rb.update_priorities(idxs, td_abs)
            else:
                _, batch, _ = rb.sample(args.batch)
                td_abs, loss = dqn_update(policy, target, optim_, batch, device,
                                          gamma=args.gamma, per=False, w_is=None)

        # Sync target
        if step % args.target_sync == 0:
            target.load_state_dict(policy.state_dict())

        # Fin de episodio
        if d:
            print(f"[Train] step={step} ret={episode_ret:.1f} eps={eps:.3f}", flush=True)
            s = env.reset()
            episode_ret = 0.0

        # Eval periódica
        if step % args.eval_every == 0:
            eval_ret = evaluate(env, policy, device, episodes=5, eps=args.eval_eps)
            elapsed_min = (time.time() - start_time) / 60.0
            print(f"[Eval] step={step} mean_ret={eval_ret:.1f} time={elapsed_min:.1f}min  PER={args.use_per}")
            

    env.close()


if __name__ == "__main__":
    main()
