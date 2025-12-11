import torch
import torch.optim as optim
from torch.distributions import Normal
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from gym.wrappers.monitoring.video_recorder import VideoRecorder
import warnings
from typing import Union
from utils import ReplayBuffer, get_env, run_episode

# HPs
GLOBAL_LR = 5e-4
GAMMA = 0.99
TAU = 0.005
SOFT_UPDATE = True
HIDDEN_SIZE = 128*2
HIDDEN_LAYERS = 2

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
# TODO perso globale: Initialize layers differently (arXiv:2006.05990), learn temperature parameter, same LR for all

class NeuralNetwork(nn.Module):
    """
    This class implements a neural network with a variable number of hidden layers and hidden units.
    You may use this function to parametrize your policy and critic networks.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_size: int,
        hidden_layers: int,
        activation: str,
    ):
        super(NeuralNetwork, self).__init__()

        assert isinstance(activation, str), "activation must be a string"
        try:
            activation_fn = getattr(nn, activation)
        except:
            AttributeError("Activation function not found in nn module.")

        self.layers = nn.Sequential()
        self.layers.add_module("input", nn.Linear(input_dim, hidden_size))
        self.layers.add_module("input_activation", activation_fn())

        for i in range(hidden_layers): # FIXME: hidden_layers - 1?
            self.layers.add_module(
                "hidden_layer_{}".format(i), nn.Linear(hidden_size, hidden_size)
            )
            self.layers.add_module("activation_{}".format(i), activation_fn())

        self.layers.add_module("output", nn.Linear(hidden_size, output_dim))

    def forward(self, s: torch.Tensor, a: torch.Tensor=None) -> torch.Tensor:
        x = s if a is None else torch.cat([s, a], dim=1)
        x = self.layers(x)
        return x


class Actor:
    def __init__(
        self,
        hidden_size: int,
        hidden_layers: int,
        actor_lr: float,
        state_dim: int = 3,
        action_dim: int = 1,
        device: torch.device = torch.device("mps"),
    ):
        super(Actor, self).__init__()

        self.hidden_size = hidden_size
        self.hidden_layers = hidden_layers
        self.actor_lr = actor_lr
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self.LOG_STD_MIN = -20
        self.LOG_STD_MAX = 2
        self.setup_actor()

    def setup_actor(self):
        """
        This function sets up the actor network in the Actor class.
        """
        # TODO: Implement this function which sets up the actor. Take a look at the NeuralNetwork
        # class in utils.py. Note that you can have MULTIPLE critic networks in this class.
        self.actor = NeuralNetwork(
            input_dim=self.state_dim,
            output_dim=self.action_dim*2, # need to output both mean and log_std
            hidden_size=self.hidden_size,
            hidden_layers=self.hidden_layers,
            activation="Tanh"
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.actor.parameters(), lr=self.actor_lr)

    def clamp_log_std(self, log_std: torch.Tensor) -> torch.Tensor:
        """
        :param log_std: torch.Tensor, log_std of the policy.
        Returns:
        :param log_std: torch.Tensor, log_std of the policy clamped between LOG_STD_MIN and LOG_STD_MAX.
        """
        return torch.clamp(log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)

    def get_action_and_log_prob(
        self, state: torch.Tensor, deterministic: bool
    ) -> (torch.Tensor, torch.Tensor):
        """
        :param state: torch.Tensor, state of the agent
        :param deterministic: boolean, if true return a deterministic action
                                otherwise sample from the policy distribution.
        Returns:
        :param action: torch.Tensor, action the policy returns for the state.
        :param log_prob: log_probability of the the action.
        """
        assert (
            state.shape == (3,) or state.shape[1] == self.state_dim
        ), "State passed to this method has a wrong shape"
        # TODO: Implement this function which returns an action and its log probability.
        # If working with stochastic policies, make sure that its log_std are clamped 
        # using the clamp_log_std function.

        action = self.actor(state)
        mean_layer, log_std_layer = torch.chunk(action, 2, dim=-1) # dim=1 to check but bc dim=0 is batch size
        mean = mean_layer.tanh()
        log_std = log_std_layer.tanh()
        std = self.clamp_log_std(log_std).exp()
        
        dist = Normal(mean, std)
        if deterministic:
            return mean, None
        
        z = dist.rsample()
        action = torch.tanh(z)
        log_prob = dist.log_prob(z) - torch.log(1 - action.pow(2) + 1e-6) # 1e-6 to avoid nans, cf. appendix C of arXiv:1812.05905
        log_prob = torch.sum(log_prob, dim=1, keepdim=True)
        
        assert action.shape == (state.shape[0], self.action_dim) and log_prob.shape == (
            state.shape[0],
            self.action_dim,
        ), "Incorrect shape for action or log_prob."
        return action, log_prob


class Critic:
    def __init__(
        self,
        hidden_size: int,
        hidden_layers: int,
        critic_lr: int,
        state_dim: int = 3,
        action_dim: int = 1,
        device: torch.device = torch.device("mps"),
    ):
        super(Critic, self).__init__()
        self.hidden_size = hidden_size
        self.hidden_layers = hidden_layers
        self.critic_lr = critic_lr
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self.setup_critic()

    def setup_critic(self):
        # TODO: Implement this function which sets up the critic(s). Take a look at the NeuralNetwork
        # class in utils.py. Note that you can have MULTIPLE critic networks in this class.
        if self.action_dim is None:
            input_dim = self.state_dim
        else:
            input_dim = self.state_dim + self.action_dim
        
        self.critic = NeuralNetwork(
            input_dim=input_dim,
            output_dim=1,
            hidden_size=self.hidden_size,
            hidden_layers=self.hidden_layers,
            activation="ReLU"
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.critic.parameters(), lr=self.critic_lr)

class TrainableParameter:
    """
    This class could be used to define a trainable parameter in your method. You could find it
    useful if you try to implement the entropy temerature parameter for SAC algorithm.
    """

    def __init__(
        self,
        init_param: float,
        lr_param: float,
        train_param: bool,
        device: torch.device = torch.device("mps"),
    ):
        self.log_param = torch.tensor(
            np.log(init_param), requires_grad=train_param, device=device, dtype=torch.float32
        )
        self.optimizer = optim.Adam([self.log_param], lr=lr_param)

    def get_param(self) -> torch.Tensor:
        return torch.exp(self.log_param)

    def get_log_param(self) -> torch.Tensor:
        return self.log_param


class Agent:
    def __init__(self):
        # Environment variables. You don't need to change this.
        self.state_dim = 3  # [cos(theta), sin(theta), theta_dot]
        self.action_dim = 1  # [torque] in[-1,1]
        self.batch_size = 200
        self.min_buffer_size = 1000
        self.max_buffer_size = 100000
        # If your PC possesses a GPU, you should be able to use it for training,
        # as self.device should be 'mps' in that case.
        self.device = torch.device(
            "mps" if torch.backends.mps.is_available() else "mps"
        )
        print("Using device: {}".format(self.device))
        self.memory = ReplayBuffer(
            self.min_buffer_size, self.max_buffer_size, self.device
        )

        self.setup_agent()

    def setup_agent(self):
        # TODO: Setup off-policy agent with policy and critic classes.
        # Feel free to instantiate any other parameters you feel you might need.
    
        # policy network
        self.actor = Actor(
            hidden_size=HIDDEN_SIZE,
            hidden_layers=HIDDEN_LAYERS,
            actor_lr=GLOBAL_LR,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            device=self.device,            
        )
        
        # estimate of the value function
        self.criticV = Critic(
            hidden_size=HIDDEN_SIZE,
            hidden_layers=HIDDEN_LAYERS,
            action_dim=None,
            state_dim=self.state_dim,
            critic_lr=GLOBAL_LR,
            device=self.device,
        )
        self.criticV_target = Critic(
            hidden_size=HIDDEN_SIZE,
            hidden_layers=HIDDEN_LAYERS,
            action_dim=None,
            state_dim=self.state_dim,
            critic_lr=GLOBAL_LR,
            device=self.device,
        )
        self.criticV_target.critic.load_state_dict(self.criticV.critic.state_dict())
        
        # two  Q-functions 
        self.gamma = 0.99 # appendix D toujouuurrrsss
        self.criticQ1 = Critic(
            hidden_size=HIDDEN_SIZE,
            hidden_layers=HIDDEN_LAYERS,
            action_dim=self.action_dim,
            state_dim=self.state_dim,
            critic_lr=GLOBAL_LR,
            device=self.device,
        )
        self.criticQ2 = Critic(
            hidden_size=HIDDEN_SIZE,
            hidden_layers=HIDDEN_LAYERS,
            action_dim=self.action_dim,
            state_dim=self.state_dim,
            critic_lr=GLOBAL_LR,
            device=self.device,
        )
        
        # temperature parameter
        self.entropy_target = -self.action_dim # according to appendix D of arXiv:1812.05905
        self.alpha = TrainableParameter(
            init_param=1.0,
            lr_param=GLOBAL_LR,
            train_param=True,
            device=self.device,
        )
        

    def get_action(self, s: np.ndarray, train: bool) -> np.ndarray:
        """
        :param s: np.ndarray, state of the pendulum. shape (3, )
        :param train: boolean to indicate if you are in eval or train mode.
                    You can find it useful if you want to sample from deterministic policy.
        :return: np.ndarray,, action to apply on the environment, shape (1,)
        """
        # TODO: Implement a function that returns an action from the policy for the state s.
        action, _ = self.actor.get_action_and_log_prob(
            state=torch.tensor(s, dtype=torch.float, device=self.device).unsqueeze(0),
            deterministic=not train
        )
        action = action.squeeze(0).cpu().detach().numpy()
        assert action.shape == (1,), "Incorrect action shape."
        assert isinstance(action, np.ndarray), "Action dtype must be np.ndarray"
        return action

    @staticmethod
    def run_gradient_update_step(object: Union[Actor, Critic], loss: torch.Tensor):
        """
        This function takes in a object containing trainable parameters and an optimizer,
        and using a given loss, runs one step of gradient update. If you set up trainable parameters
        and optimizer inside the object, you could find this function useful while training.
        :param object: object containing trainable parameters and an optimizer
        """
        object.optimizer.zero_grad()
        loss.mean().backward()
        object.optimizer.step()

    def critic_target_update(
        self,
        base_net: NeuralNetwork,
        target_net: NeuralNetwork,
        tau: float,
        soft_update: bool,
    ):
        """
        This method updates the target network parameters using the source network parameters.
        If soft_update is True, then perform a soft update, otherwise a hard update (copy).
        :param base_net: source network
        :param target_net: target network
        :param tau: soft update parameter
        :param soft_update: boolean to indicate whether to perform a soft update or not
        """
        for param_target, param in zip(target_net.parameters(), base_net.parameters()):
            if soft_update:
                param_target.data.copy_(
                    param_target.data * (1.0 - tau) + param.data * tau
                )
            else:
                param_target.data.copy_(param.data)

    def train_agent(self):
        """
        This function represents one training iteration for the agent. It samples a batch
        from the replay buffer,and then updates the policy and critic networks
        using the sampled batch.
        """
        # TODO: Implement one step of training for the agent.
        # Hint: You can use the run_gradient_update_step for each policy and critic.
        # Example: self.run_gradient_update_step(self.policy, policy_loss)

        # Batch sampling
        batch = self.memory.sample(self.batch_size)
        s_batch, a_batch, r_batch, s_prime_batch = batch

        # alpha loss and update
        new_a_batch, log_prob_batch = self.actor.get_action_and_log_prob(s_batch, deterministic=False)
        alpha_loss = (-self.alpha.get_param() * (self.entropy_target + log_prob_batch).detach()).mean()
        self.run_gradient_update_step(self.alpha, alpha_loss)
        alpha = self.alpha.get_param()

        # TODO: Implement Critic(s) update here.
        # q losses
        q1_pred = self.criticQ1.critic(s_batch, a_batch)
        q2_pred = self.criticQ2.critic(s_batch, a_batch)
        v_target = self.criticV_target.critic(s_prime_batch)
        q_target = r_batch + self.gamma * v_target

        q1_loss = F.mse_loss(q1_pred, q_target.detach())
        q2_loss = F.mse_loss(q2_pred, q_target.detach())

        # v loss
        q_pred = torch.min(
            self.criticQ2.critic(s_batch, new_a_batch), self.criticQ2.critic(s_batch, new_a_batch)
        )
        v_pred = self.criticV.critic(s_batch)
        v_target = q_pred - alpha * log_prob_batch
        v_loss = F.mse_loss(v_pred, v_target.detach())
        

        # TODO: Implement Policy update here
        adv = q_pred - v_pred.detach()
        actor_loss = (
            alpha * log_prob_batch - adv
        ).mean()
        
        self.run_gradient_update_step(self.actor, actor_loss)
        self.run_gradient_update_step(self.criticQ1, q1_loss)
        self.run_gradient_update_step(self.criticQ2, q2_loss)
        self.run_gradient_update_step(self.criticV, v_loss)
        self.critic_target_update(self.criticV.critic, self.criticV_target.critic, TAU, SOFT_UPDATE)


# This main function is provided here to enable some basic testing.
# ANY changes here WON'T take any effect while grading.
if __name__ == "__main__":
    TRAIN_EPISODES = 50
    TEST_EPISODES = 300

    # You may set the save_video param to output the video of one of the evalution episodes, or
    # you can disable console printing during training and testing by setting verbose to False.
    save_video = True
    verbose = True

    agent = Agent()
    env = get_env(g=10.0, train=True)

    for EP in range(TRAIN_EPISODES):
        run_episode(env, agent, None, verbose, train=True)

    if verbose:
        print("\n")

    test_returns = []
    env = get_env(g=10.0, train=False)

    if save_video:
        video_rec = VideoRecorder(env, "pendulum_episode.mp4")

    for EP in range(TEST_EPISODES):
        rec = video_rec if (save_video and EP == TEST_EPISODES - 1) else None
        with torch.no_grad():
            episode_return = run_episode(env, agent, rec, verbose, train=False)
        test_returns.append(episode_return)

    avg_test_return = np.mean(np.array(test_returns))

    print("\n AVG_TEST_RETURN:{:.1f} \n".format(avg_test_return))

    if save_video:
        video_rec.close()
