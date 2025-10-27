# dqn_per.py
import os, argparse, random, math, time
from collections import deque, namedtuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from vizdoom import DoomGame, Mode, ScreenFormat, ScreenResolution

# === .env opcional ===
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# ----------------------------
# Utils / Preprocesamiento
# ----------------------------
def preprocess(frame, use_gray=True):
    """
    Convierte el frame de ViZDoom en tensores normalizados [0,1].
    Si use_gray=True, esperamos GRAY8 (H, W). Si no, RGB24 (C, H, W).
    Salida: np.float32 con shape (1,H,W) o (3,H,W).
    """
    if frame is None:
        return None
    if use_gray:
        if frame.ndim == 3:
            # si viene (C,H,W)
            if frame.shape[0] == 1:
                x = frame.astype(np.float32) / 255.0
                return x
            if frame.shape[0] == 3:
                x = 0.299*frame[0] + 0.587*frame[1] + 0.114*frame[2]
                x = x.astype(np.float32) / 255.0
                return x[None, ...]
        # (H, W)
        x = frame.astype(np.float32) / 255.0
        return x[None, ...]
    else:
        if frame.ndim == 2:
            x = frame.astype(np.float32)/255.0
            return np.repeat(x[None,...], 3, axis=0)
        if frame.ndim == 3:
            x = frame.astype(np.float32)/255.0
            return x
    return None

# ----------------------------
# Replay Buffer (PER opcional)
# ----------------------------
Transition = namedtuple('Transition', 's a r ns d w idx')

class SumTree:
    def __init__(self, capacity:int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float32)
        self.data = [None] * capacity
        self.write = 0
        self.n_entries = 0
        self.eps = 1e-6

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left = 2*idx + 1
        right = left + 1
        if left >= len(self.tree):
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self):
        return self.tree[0]

    def add(self, p, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, p)
        self.write = (self.write + 1) % self.capacity
        self.n_entries = min(self.n_entries+1, self.capacity)

    def update(self, idx, p):
        p = float(max(p, self.eps))
        change = p - self.tree[idx]
        self.tree[idx] = p
        self._propagate(idx, change)

    def get(self, s):
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]

class PERBuffer:
    def __init__(self, capacity=100000, alpha=0.6, beta0=0.4):
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.beta0 = beta0
        self.beta = beta0
        self.max_p = 1.0

    def __len__(self):
        return self.tree.n_entries

    def push(self, *args):
        self.tree.add(self.max_p, args)

    def sample(self, batch_size):
        batch, idxs, priorities = [], [], []
        segment = max(self.tree.total(), 1e-8) / batch_size
        for i in range(batch_size):
            s = random.uniform(segment*i, segment*(i+1))
            idx, p, data = self.tree.get(s)
            batch.append(data); idxs.append(idx); priorities.append(p)
        probs = np.array(priorities) / (self.tree.total() + 1e-8)
        weights = (len(self)/ (len(probs) * probs + 1e-8)) ** self.beta
        weights /= weights.max() + 1e-8
        T = []
        for (s,a,r,ns,d), w, idx in zip(batch, weights, idxs):
            T.append(Transition(s,a,r,ns,d,w,idx))
        return T

    def update_priorities(self, idxs, td_errors):
        for idx, td in zip(idxs, td_errors):
            p = (abs(float(td)) + 1e-6) ** self.alpha
            self.tree.update(idx, p)
            self.max_p = max(self.max_p, p)

    def anneal_beta(self, step, total_steps, beta_final=1.0):
        frac = min(1.0, step / max(1, total_steps))
        self.beta = self.beta0 + (beta_final - self.beta0) * frac

class UniformBuffer:
    def __init__(self, capacity=100000):
        self.capacity = capacity
        self.data = deque(maxlen=capacity)
    def __len__(self): return len(self.data)
    def push(self, *args):
        self.data.append(args)
    def sample(self, batch):
        batch_items = random.sample(self.data, batch)
        T = []
        for (s,a,r,ns,d) in batch_items:
            T.append(Transition(s,a,r,ns,d,1.0,-1))
        return T
    def update_priorities(self, *args, **kwargs): pass
    def anneal_beta(self, *args, **kwargs): pass

# ----------------------------
# Red Q
# ----------------------------
class QNet(nn.Module):
    def __init__(self, in_channels, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten(),
        )
        self.head = None
        self.n_actions = n_actions

    def forward(self, x):
        if self.head is None:
            with torch.no_grad():
                f = self.net(x)
            self.head = nn.Sequential(
                nn.Linear(f.shape[1], 512), nn.ReLU(),
                nn.Linear(512, self.n_actions)
            ).to(x.device)
        z = self.net(x)
        return self.head(z)

# ----------------------------
# Entorno ViZDoom (Health Gathering) con robustez y visualización
# ----------------------------
class DoomHG:
    def __init__(self, cfg, visible=False, stack=4, debug=False, use_gray=True, render_sleep=1/35):
        self.debug = bool(debug)
        self.use_gray = bool(use_gray)
        self.render_sleep = float(render_sleep)
        self.visible = bool(visible)  # flag local

        g = DoomGame()
        g.load_config(cfg)
        if self.use_gray:
            g.set_screen_format(ScreenFormat.GRAY8)
        else:
            g.set_screen_format(ScreenFormat.RGB24)
        g.set_screen_resolution(ScreenResolution.RES_320X240)
        g.set_window_visible(self.visible)
        g.set_mode(Mode.PLAYER)
        g.set_episode_timeout(2100)
        g.init()
        self.g = g

        # Acciones: MOVE_LEFT, MOVE_RIGHT, MOVE_FORWARD
        self.ACTIONS = [
            [True, False, False],   # LEFT
            [False, True, False],   # RIGHT
            [False, False, True],   # FORWARD
        ]
        self.n_actions = len(self.ACTIONS)

        self.stack = int(stack)
        self.buf = deque(maxlen=self.stack)

    def _safe_frame(self):
        try:
            s = self.g.get_state()
        except (ValueError, RuntimeError):
            if self.debug: print("[DBG] get_state() lanzó excepción -> None")
            return None
        if s is None or s.screen_buffer is None:
            if self.debug: print("[DBG] state o screen_buffer None")
            return None
        return preprocess(s.screen_buffer, self.use_gray)

    def reset(self):
        self.g.new_episode()
        self.buf.clear()
        while len(self.buf) < self.stack and not self.g.is_episode_finished():
            f = self._safe_frame()
            if f is not None:
                self.buf.append(f)
            else:
                try: self.g.advance_action(1)
                except Exception: pass
        # Dummy: garantizar stack completo
        if len(self.buf) == 0:
            H = 240; W = 320; C = 1 if self.use_gray else 3
            dummy = np.zeros((C, H, W), dtype=np.float32)
            for _ in range(self.stack):
                self.buf.append(dummy.copy())
        elif len(self.buf) < self.stack:
            # Rellenar repitiendo el último frame
            last = self.buf[-1]
            for _ in range(self.stack - len(self.buf)):
                self.buf.append(last.copy())
        # CONCAT canales -> (stack*C, H, W)
        return np.concatenate(list(self.buf), axis=0)

    def step(self, a):
        r = self.g.make_action(self.ACTIONS[a], 1)
        d = self.g.is_episode_finished()
        if d:
            if self.debug: print(f"[DBG] done tras acción {a}, reward {r}")
            if self.visible:
                time.sleep(1.0)
            return None, r, True

        f = self._safe_frame()
        if f is None:
            if self.debug: print("[DBG] frame None tras make_action; advance 1 tic y reintentar")
            try: self.g.advance_action(1)
            except Exception: pass
            f = self._safe_frame()

        if f is None:
            if self.debug: print("[DBG] sigue sin frame; marcando done para evitar crash")
            if self.visible:
                time.sleep(0.5)
            return None, r, True

        if self.visible:
            time.sleep(self.render_sleep)

        self.buf.append(f)
        # CONCAT canales -> (stack*C, H, W)
        return np.concatenate(list(self.buf), axis=0), r, False

    def close(self):
        try: self.g.close()
        except Exception: pass

# ----------------------------
# Política epsilon-greedy
# ----------------------------
def select_action(net, s, eps, device):
    if random.random() < eps:
        return random.randrange(net.module.n_actions if isinstance(net, nn.DataParallel) else net.n_actions)
    with torch.no_grad():
        t = torch.from_numpy(s).unsqueeze(0).to(device)  # [1, in_channels, H, W]
        q = net(t)
        return int(q.argmax(1).item())

# ----------------------------
# Evaluación greedy
# ----------------------------
def evaluate(env, net, device, episodes=3):
    ret = 0.0
    for _ in range(episodes):
        s = env.reset()
        d = False
        while not d:
            with torch.no_grad():
                a = select_action(net, s, 0.0, device)
            ns, r, d = env.step(a)
            if ns is not None:
                s = ns
            ret += r
    return ret / max(1, episodes)

# ----------------------------
# Demo visual (ventana visible + FPS humano)
# ----------------------------
def visual_demo(env, net, device="cpu", seconds=20):
    try:
        env.g.set_window_visible(True)
        env.visible = True
    except Exception:
        pass
    s = env.reset()
    t_end = time.time() + seconds
    R = 0.0
    d = False
    while not d and time.time() < t_end:
        with torch.no_grad():
            a = select_action(net, s, 0.0, device)
        ns, r, d = env.step(a)
        if ns is not None:
            s = ns
        R += r
    print(f"[Demo] retorno={R:.1f}")
    if env.visible:
        time.sleep(2.0)

# ----------------------------
# Entrenamiento
# ----------------------------
def main():
    # Defaults desde .env si existen
    ENV_CFG = os.getenv("VIZDOOM_CFG", r".\config\health_gathering.cfg")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", type=str, default=ENV_CFG)
    ap.add_argument("--visible", type=int, default=int(os.getenv("VIZDOOM_VISIBLE", "0")))
    ap.add_argument("--gray", type=int, default=int(os.getenv("VIZDOOM_GRAY", "1")))
    ap.add_argument("--stack", type=int, default=4)
    ap.add_argument("--debug", type=int, default=int(os.getenv("DEBUG", "0")))
    ap.add_argument("--fps", type=int, default=35, help="FPS visual (cuando visible=1)")
    # DQN
    ap.add_argument("--steps", type=int, default=int(os.getenv("STEPS", "150000")))
    ap.add_argument("--warmup", type=int, default=int(os.getenv("WARMUP", "10000")))
    ap.add_argument("--batch", type=int, default=int(os.getenv("BATCH", "32")))
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--target_sync", type=int, default=int(os.getenv("TARGET_SYNC", "1000")))
    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_final", type=float, default=0.05)
    ap.add_argument("--eps_decay_steps", type=int, default=100000)
    # PER
    ap.add_argument("--use_per", type=int, default=int(os.getenv("USE_PER", "1")))
    ap.add_argument("--per_alpha", type=float, default=0.6)
    ap.add_argument("--per_beta0", type=float, default=0.4)
    # Eval
    ap.add_argument("--eval_every", type=int, default=int(os.getenv("EVAL_EVERY", "20000")))
    ap.add_argument("--viz_demo", type=int, default=int(os.getenv("VIZ_DEMO", "0")))
    ap.add_argument("--viz_seconds", type=int, default=int(os.getenv("VIZ_SECONDS", "20")))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    render_sleep = 1.0 / max(1, args.fps)

    env = DoomHG(
        cfg=args.cfg,
        visible=bool(args.visible),
        stack=args.stack,
        debug=bool(args.debug),
        use_gray=bool(args.gray),
        render_sleep=render_sleep
    )

    in_channels = args.stack * (1 if args.gray else 3)
    n_actions = env.n_actions

    policy = QNet(in_channels, n_actions).to(device)
    target = QNet(in_channels, n_actions).to(device)
    target.load_state_dict(policy.state_dict())
    target.eval()

    optimiz = optim.Adam(policy.parameters(), lr=args.lr)
    hfun = nn.SmoothL1Loss(reduction='none')

    # Replay
    if args.use_per:
        buffer = PERBuffer(capacity=100000, alpha=args.per_alpha, beta0=args.per_beta0)
    else:
        buffer = UniformBuffer(capacity=100000)

    # Epsilon scheduler
    def epsilon(step):
        frac = min(1.0, step / max(1, args.eps_decay_steps))
        return args.eps_start + (args.eps_final - args.eps_start) * frac

    s = env.reset()
    global_step = 0
    best_eval = -1e9

    while global_step < args.steps:
        eps = epsilon(global_step)
        a = select_action(policy, s, eps, device)
        ns, r, d = env.step(a)

        buffer.push(s, a, r, ns if ns is not None else s, d)
        s = ns if (ns is not None and not d) else env.reset()

        # Entrenar
        if len(buffer) >= args.warmup:
            if args.use_per and isinstance(buffer, PERBuffer):
                buffer.anneal_beta(global_step - args.warmup, args.steps - args.warmup, beta_final=1.0)

            batch = buffer.sample(args.batch)

            bs = torch.from_numpy(np.stack([t.s for t in batch])).to(device)   # [B, C, H, W]
            ba = torch.tensor([t.a for t in batch], dtype=torch.long, device=device)
            br = torch.tensor([t.r for t in batch], dtype=torch.float32, device=device)
            bns = torch.from_numpy(np.stack([t.ns for t in batch])).to(device) # [B, C, H, W]
            bd = torch.tensor([t.d for t in batch], dtype=torch.float32, device=device)
            bw = torch.tensor([t.w for t in batch], dtype=torch.float32, device=device)

            q = policy(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                nq = target(bns).max(1)[0]
                y = br + (1.0 - bd) * args.gamma * nq

            loss_elem = hfun(q, y)
            loss = (loss_elem * bw).mean()

            optimiz.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            optimiz.step()

            if args.use_per and isinstance(buffer, PERBuffer):
                td = (y - q).detach().cpu().numpy()
                idxs = [t.idx for t in batch]
                buffer.update_priorities(idxs, td)

            if global_step % args.target_sync == 0:
                target.load_state_dict(policy.state_dict())

        if (global_step % max(1, args.eval_every) == 0) and global_step > 0:
            ret = evaluate(env, policy, device, episodes=3)
            if args.debug:
                print(f"[Eval] step={global_step} eps={eps:.3f} ret={ret:.1f}")
            best_eval = max(best_eval, ret)

        global_step += 1

    if args.viz_demo:
        visual_demo(env, policy, device=device, seconds=args.viz_seconds)

    env.close()
    print(f"Entrenamiento terminado. Mejor retorno eval: {best_eval:.1f}")

if __name__ == "__main__":
    main()
