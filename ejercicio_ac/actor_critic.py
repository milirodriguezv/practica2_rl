import numpy as np
import torch
import gymnasium as gym
import os
import sys
from torch.distributions import Categorical, Normal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  
sys.path.insert(0, os.path.join(ROOT, "ejercicio_pg"))
from reinforce import PolicyNetwork, ValueNetwork, GaussianPolicy

RESULTS_DIR = os.path.join(ROOT, "results")
CHECKPOINT_DIR = os.path.join(HERE, "checkpoints")

device = torch.device("cpu")

MAX_STEPS = {"lunarlander": 500_000, "lunarlander_cont": 500_000, "pendulum": 200_000}


class BoundedGaussianPolicy(GaussianPolicy):
    """GaussianPolicy con mu = limite * tanh(salida): el centro de la campana nunca sale de los límites del entorno."""
    def __init__(self, obs_dim, act_dim, action_high, hidden=128):
        super().__init__(obs_dim, act_dim, hidden)
        self.register_buffer("action_high", torch.as_tensor(action_high, dtype=torch.float32))

    def forward(self, x):
        mu_raw, sigma = super().forward(x)
        return self.action_high * torch.tanh(mu_raw), sigma

def make_env(env_name):
    """Crea el entorno. Lunar Lander continuo necesita continuous=True; Pendulum con parámetros por defecto."""
    if env_name == "lunarlander":
        return gym.make("LunarLander-v3")
    if env_name == "lunarlander_cont":
        return gym.make("LunarLander-v3", continuous=True)
    if env_name == "pendulum":
        return gym.make("Pendulum-v1")
    raise ValueError(f"Entorno desconocido: {env_name}")


def select_action(policy, state, action_space):#action space es el espacio de acciones del entorno
    """Sortea A ~ pi(·|S, theta) (caja S&B p. 332). Devuelve (acción para el entorno, log pi(A|S))."""
    state_t = torch.as_tensor(state, dtype=torch.float32, device=device)
    if isinstance(policy, GaussianPolicy):
        mu, sigma = policy(state_t)#a la red de politica entra un estado y devuelve la media y la desviación estándar de la distribución normal que define la política
        dist = Normal(mu, sigma)#se dibuja ña campana de Gauss con la media y desviación estándar obtenidas de la red de política
        action = dist.sample()#se sortea con azar una accion dentro de la campana. de aqui sale la altura de la campana
        log_prob = dist.log_prob(action).sum()#de aqui sale la probabilidad de la accion dentro de la politica que corresponde con la altura. Se necesita para que el actor sepa hacia donde mover la campana para que A quede o mas alta o mas baja
        action_env = np.clip(action.cpu().numpy(), action_space.low, action_space.high)#recorta la acción a los límites del espacio de acciones del entorno en el caso del pendulum[-2,2], que es continuo. En el caso de lunarlander_cont, también es continuo, pero en lunarlander es discreto, por lo que no se recorta.
        return action_env, log_prob#devuleve la acción en un numero entre el -2 y 2, y la log probabilidad de esa acción dentro de la política con la memoria
    logits = policy(state_t)
    dist = Categorical(logits=logits)
    action = dist.sample()
    return action.item(), dist.log_prob(action)#devulve la acción como un entero 


def train_actor_critic(env, policy, value_net, max_steps=500_000, gamma=0.99,lr_policy=1e-3, lr_value=1e-3, seed=0, log_every=50, use_gamma_t=True):
    """One-step Actor-Critic. Devuelve el historial de retornos por episodio."""
    opt_policy = torch.optim.Adam(policy.parameters(), lr=lr_policy) #optimizador para la red neuronal de la política (el actor) cambia los peses de la red al hacer .step
    opt_value = torch.optim.Adam(value_net.parameters(), lr=lr_value)#optimizador para la red neuronal de la función de valor (el crítico)
    history = {"returns": [], "steps": []}
    total_steps = 0
    episode = 0

    while total_steps < max_steps: #uno por episodio, hasta que se cumpla el máximo de pasos                          
        state, _ = env.reset(seed=seed if episode == 0 else None) 
        I = 1.0 #para el descuento se usa gamma^t, donde t es el paso del episodio. I = gamma^t, y se actualiza en cada paso multiplicando por gamma                             
        ep_return = 0.0#para las graficas
        done = False
        while not done:#loop while S is not terminal se juega y de aprende en cada paso del episodio
            action, log_prob = select_action(policy, state, env.action_space)#A ~ pi(.|S, theta)
            next_state, reward, terminated, truncated, _ = env.step(action)     # Take A, observe S', R
            done = terminated or truncated
            total_steps += 1
            ep_return += reward

            # delta <- R + gamma * v(S', w) - v(S, w)     (si S' es terminal, v(S', w) = 0)
            state_t = torch.as_tensor(state, dtype=torch.float32, device=device)
            next_state_t = torch.as_tensor(next_state, dtype=torch.float32, device=device)
            value = value_net(state_t)
            with torch.no_grad():
                target = reward + gamma * value_net(next_state_t) * (1.0 - float(terminated))
            delta = target - value
            # Crítico: w <- w + alpha^w * delta * grad v(S, w)
            value_loss = 0.5 * delta ** 2
            opt_value.zero_grad()
            value_loss.backward()
            opt_value.step()

            # Actor: theta <- theta + alpha^theta * I * delta * grad ln pi(A|S, theta)
            policy_loss = -I * delta.detach() * log_prob
            opt_policy.zero_grad()
            policy_loss.backward()
            opt_policy.step()

            if use_gamma_t:
                I *= gamma          # I <- gamma * I
            state = next_state      # S <- S'

        # Fin del episodio: apuntar y mostrar cómo va
        episode += 1
        history["returns"].append(ep_return)
        history["steps"].append(total_steps)
        if episode % log_every == 0:
            mean_last = np.mean(history["returns"][-log_every:])
            print(f"Episodio {episode:5d} | pasos {total_steps:7d} | retorno medio (últimos {log_every}) {mean_last:6.1f}")

    return history

def evaluate(env, policy, n_episodes=20, seed=10_000, greedy=True):
    """Juega n_episodes sin azar (acción favorita o centro de la campana) o con azar. Devuelve los retornos."""
    returns = []
    for i in range(n_episodes):
        state, _ = env.reset(seed=seed + i)
        done, total = False, 0.0
        while not done:
            with torch.no_grad():
                if not greedy:
                    action, _ = select_action(policy, state, env.action_space)
                else:
                    state_t = torch.as_tensor(state, dtype=torch.float32, device=device)
                    if isinstance(policy, GaussianPolicy):
                        mu, _ = policy(state_t)
                        action = np.clip(mu.cpu().numpy(), env.action_space.low, env.action_space.high)
                    else:
                        action = policy(state_t).argmax().item()
            state, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        returns.append(total)
    return np.array(returns, dtype=np.float32)


def save_results(history, eval_returns, eval_returns_sample, algo, env_name, seed, results_dir=RESULTS_DIR):
    """Guarda results/{algo}_{env}_{seed}.npz con el mismo formato que DQN y REINFORCE."""
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"{algo}_{env_name}_{seed}.npz")
    np.savez(path,
             returns=np.array(history["returns"], dtype=np.float32),
             steps=np.array(history["steps"], dtype=np.int64),
             eval_returns=eval_returns,
             eval_returns_sample=eval_returns_sample)
    return path


if __name__ == "__main__":
    ALGO = sys.argv[1]   # actor_critic (con I = gamma^t, como el libro) o actor_critic_nogt (I = 1 siempre)
    ENV = sys.argv[2]    # lunarlander, lunarlander_cont o pendulum
    SEEDS = [int(s) for s in sys.argv[3:]] or [0, 1, 2]
    use_gamma_t = not ALGO.endswith("_nogt")
    use_tanh = "_tanh" in ALGO
    lr_policy = 1e-4 if "_lr4" in ALGO else 1e-3   # actor 10 veces más lento que el crítico (1e-3)
    torch.set_num_threads(1)
    for seed in SEEDS:
        torch.manual_seed(seed)
        env = make_env(ENV)
        obs_dim = env.observation_space.shape[0]
        if isinstance(env.action_space, gym.spaces.Discrete):
            policy = PolicyNetwork(obs_dim, env.action_space.n).to(device)
        else:
            if use_tanh:
                policy = BoundedGaussianPolicy(obs_dim, env.action_space.shape[0], env.action_space.high).to(device)
            else:
                policy = GaussianPolicy(obs_dim, env.action_space.shape[0]).to(device)
        value_net = ValueNetwork(obs_dim).to(device)
        history = train_actor_critic(env, policy, value_net, max_steps=MAX_STEPS[ENV], seed=seed,
                                     use_gamma_t=use_gamma_t, lr_policy=lr_policy, lr_value=1e-3)
        if isinstance(policy, GaussianPolicy):
            print(f"sigma final: {policy.log_std.exp().detach().cpu().numpy()}")
        eval_returns = evaluate(make_env(ENV), policy, seed=10_000 + seed)
        eval_returns_sample = evaluate(make_env(ENV), policy, seed=10_000 + seed, greedy=False)
        path = save_results(history, eval_returns, eval_returns_sample, ALGO, ENV, seed)
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        torch.save(policy.state_dict(), os.path.join(CHECKPOINT_DIR, f"{ALGO}_{ENV}_{seed}.pt"))
        print(f"[{ALGO} {ENV} semilla {seed}] evaluación sin azar: {eval_returns.mean():.1f} ± {eval_returns.std():.1f}"
              f" | con azar: {eval_returns_sample.mean():.1f} ± {eval_returns_sample.std():.1f} | guardado en {path}")