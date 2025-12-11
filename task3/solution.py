"""Solution."""
import numpy as np
from scipy.optimize import fmin_l_bfgs_b
# import additional ...
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, RBF, ConstantKernel, DotProduct
from scipy.stats import norm



# global variables
DOMAIN = np.array([[0, 10]])  # restrict \theta in [0, 10]
SAFETY_THRESHOLD = 4  # threshold, upper bound of SA


# TODO: implement a self-contained solution in the BO_algo class.
# NOTE: main() is not called by the checker.
class BO_algo():
    def __init__(self):
        """Initializes the algorithm with a parameter configuration."""
        # TODO: Define all relevant class members for your BO algorithm here.
        #self.map_f = GaussianProcessRegressor(kernel=0.5*RBF(length_scale=0.5),alpha=0.15**2)
        self.map_f = GaussianProcessRegressor(kernel=Matern(nu=2.5), alpha=0.15**2)
        self.map_v = GaussianProcessRegressor(kernel=ConstantKernel(constant_value=4)*(DotProduct() +Matern(nu=2.5)), alpha=0.0001**2) # constant kernel c est parce que la prior mean = 4
        #self.map_v = GaussianProcessRegressor(kernel=ConstantKernel(constant_value=4) + DotProduct() +np.sqrt(2)*RBF(length_scale=0.5), alpha=0.0001**2)
        self.X_sampled = np.zeros((0, 1))
        self.f_sampled = np.array([])
        self.v_sampled = np.array([])


    def next_recommendation(self):
        """
        Recommend the next input to sample.

        Returns
        -------
        recommendation: float
            the next point to evaluate
        """
        # TODO: Implement the function which recommends the next point to query
        # using functions f and v.
        # In implementing this function, you may use
        # optimize_acquisition_function() defined below.
        return self.optimize_acquisition_function()
        #raise NotImplementedError


    def optimize_acquisition_function(self):
        """Optimizes the acquisition function defined below (DO NOT MODIFY).

        Returns
        -------
        x_opt: float
            the point that maximizes the acquisition function, where
            x_opt in range of DOMAIN
        """

        def objective(x):
            return -self.acquisition_function(x)

        f_values = []
        x_values = []

        # Restarts the optimization 20 times and pick best solution
        for _ in range(20):
            x0 = DOMAIN[:, 0] + (DOMAIN[:, 1] - DOMAIN[:, 0]) * \
                 np.random.rand(DOMAIN.shape[0])
            result = fmin_l_bfgs_b(objective, x0=x0, bounds=DOMAIN,
                                   approx_grad=True)
            x_values.append(np.clip(result[0], *DOMAIN[0]))
            f_values.append(-result[1])

        ind = np.argmax(f_values)
        x_opt = x_values[ind].item()

        return x_opt

    def acquisition_function(self, x: np.ndarray):
        """Compute the acquisition function for x.

        Parameters
        ----------
        x: np.ndarray
            x in domain of f, has shape (N, 1)

        Returns
        ------
        af_value: np.ndarray
            shape (N, 1)
            Value of the acquisition function at x
        """
        x = np.atleast_2d(x)
        # TODO: Implement the acquisition function you want to optimize.
        mu_f, sigma_f = self.map_f.predict(x, return_std=True)
        mu_v, sigma_v = self.map_v.predict(x, return_std=True)

        # https://krasserm.github.io/2018/03/21/bayesian-optimization/
        best_f = np.max(self.f_sampled) if self.f_sampled.size > 0 else 0
        improvement = mu_f - best_f
        Z_f = improvement / sigma_f if sigma_f > 0 else 0
        EI = improvement * norm.cdf(Z_f) + sigma_f * norm.pdf(Z_f)

        exploration_weight = 0.15 * np.sqrt(np.log(len(self.f_sampled) + 1) / (len(self.f_sampled) + 1))
        EI = EI * (1 + exploration_weight)

        num_unsafe_evals = np.sum(self.v_sampled >= SAFETY_THRESHOLD)
        lambd = np.clip(5000 + 1000 * num_unsafe_evals, 5000, 6000)
        Z_v = (SAFETY_THRESHOLD - mu_v) / sigma_v
        prob_safe = norm.cdf(Z_v)
        penalty = np.maximum(0, (1 - prob_safe)) * lambd

        return EI - penalty

        #raise NotImplementedError

    def add_data_point(self, x: float, f: float, v: float):
        """
        Add data points to the model.

        Parameters
        ----------
        x: float
            structural features
        f: float
            logP obj func
        v: float
            SA constraint func
        """
        # TODO: Add the observed data {x, f, v} to your model.
        x = np.atleast_2d(x).reshape(1, 1)
        self.X_sampled = np.append(self.X_sampled, x, axis=0)
        self.f_sampled = np.append(self.f_sampled, f)
        self.v_sampled = np.append(self.v_sampled, v)

        # Update the GP models with the latest data
        self.map_f.fit(self.X_sampled, self.f_sampled)
        self.map_v.fit(self.X_sampled, self.v_sampled)
        #raise NotImplementedError

    def get_solution(self):
        """
        Return x_opt that is believed to be the maximizer of f.

        Returns
        -------
        solution: float
            the optimal solution of the problem
        """
        # TODO: Return your predicted safe optimum of f.
        check_v_threshold = self.v_sampled < SAFETY_THRESHOLD
        checked_samples = self.f_sampled[check_v_threshold]
        if len(checked_samples) == 0:
            return None
        return self.X_sampled[check_v_threshold][checked_samples.argmax()]
        #raise NotImplementedError

    def plot(self, plot_recommendation: bool = True):
        """Plot objective and constraint posterior for debugging (OPTIONAL).

        Parameters
        ----------
        plot_recommendation: bool
            Plots the recommended point if True.
        """
        pass


# ---
# TOY PROBLEM. To check your code works as expected (ignored by checker).
# ---

def check_in_domain(x: float):
    """Validate input"""
    x = np.atleast_2d(x)
    return np.all(x >= DOMAIN[None, :, 0]) and np.all(x <= DOMAIN[None, :, 1])


def f(x: float):
    """Dummy logP objective"""
    mid_point = DOMAIN[:, 0] + 0.5 * (DOMAIN[:, 1] - DOMAIN[:, 0])
    return - np.linalg.norm(x - mid_point, 2)


def v(x: float):
    """Dummy SA"""
    return 2.0


def get_initial_safe_point():
    """Return initial safe point"""
    x_domain = np.linspace(*DOMAIN[0], 4000)[:, None]
    c_val = np.vectorize(v)(x_domain)
    x_valid = x_domain[c_val < SAFETY_THRESHOLD]
    np.random.seed(0)
    np.random.shuffle(x_valid)
    x_init = x_valid[0]

    return x_init


def main():
    """FOR ILLUSTRATION / TESTING ONLY (NOT CALLED BY CHECKER)."""
    # Init problem
    agent = BO_algo()

    # Add initial safe point
    x_init = get_initial_safe_point()
    obj_val = f(x_init)
    cost_val = v(x_init)
    agent.add_data_point(x_init, obj_val, cost_val)

    # Loop until budget is exhausted
    for j in range(20):
        # Get next recommendation
        x = agent.next_recommendation()

        # Check for valid shape
        assert x.shape == (1, DOMAIN.shape[0]), \
            f"The function next recommendation must return a numpy array of " \
            f"shape (1, {DOMAIN.shape[0]})"

        # Obtain objective and constraint observation
        obj_val = f(x) + np.randn()
        cost_val = v(x) + np.randn()
        agent.add_data_point(x, obj_val, cost_val)

    # Validate solution
    solution = agent.get_solution()
    assert check_in_domain(solution), \
        f'The function get solution must return a point within the' \
        f'DOMAIN, {solution} returned instead'

    # Compute regret
    regret = (0 - f(solution))

    print(f'Optimal value: 0\nProposed solution {solution}\nSolution value '
          f'{f(solution)}\nRegret {regret}\nUnsafe-evals TODO\n')


if __name__ == "__main__":
    main()
