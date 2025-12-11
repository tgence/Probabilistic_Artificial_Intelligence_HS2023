import os
import typing
from typing import overload, Union, List
import time
from copy import deepcopy
import math 

from sklearn.gaussian_process.kernels import *
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm


# Set `EXTENDED_EVALUATION` to `True` in order to visualize your predictions.
EXTENDED_EVALUATION = False
EVALUATION_GRID_POINTS = 300  # Number of grid points used in extended evaluation

# Cost function constants
COST_W_UNDERPREDICT = 50.0
COST_W_NORMAL = 1.0

# strategies constants and methods
BEST_KERNEL = 0
LOAD_THETA = False
LOAD_THETA_FILENAME = "kernel.npy"
STRAT_N_GRIDS_PREDICTIONS = True
STRAT_NB_IN_GRIDS = 3
def grid_partition(coordinates: np.ndarray) -> int:
    assert coordinates.shape == (2,)
    x, y = coordinates
    row = int(x * STRAT_NB_IN_GRIDS)
    col = int(y * STRAT_NB_IN_GRIDS)
    return 1 + row + STRAT_NB_IN_GRIDS * col


# misc. param constants
OPTIMAL_N_COMPONENTS = 16
STD_SCALE_FACTOR = 1

# wrapper function to log time of exectution
def execution_time(main_function):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        print(f"Start Time of {main_function.__name__}: {time.strftime('%H:%M', time.localtime(start_time))}")
        result = main_function(*args, **kwargs)
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"End Time of {main_function.__name__}: {time.strftime('%H:%M', time.localtime(end_time))}")
        print("Elapsed Time: ", "{:.2f} seconds".format(elapsed_time))
        return result
    return wrapper

class Model(object):
    """
    Model for this task.
    You need to implement the fit_model and predict methods
    without changing their signatures, but are allowed to create additional methods.
    """

    def __init__(self):
        """
        Initialize your model here.
        We already provide a random number generator for reproducibility.
        """
        self.rng = np.random.default_rng(seed=0)

        # TODO: Add custom initialization for your model here if necessary
        self.kernels_to_try = [
            0.5 * RationalQuadratic(alpha=0.1)                      + RBF(length_scale=10.0) + WhiteKernel(noise_level=0.01) + Matern(),
            0.5 * RationalQuadratic(alpha=0.1)                      + RBF(length_scale=10.0) + WhiteKernel(noise_level=0.01),
            0.5 * RationalQuadratic(length_scale=0.5, alpha=0.1)    + RBF(length_scale=10.0) + WhiteKernel(noise_level=0.01) + Matern(),
            0.5 * RationalQuadratic(length_scale=1, alpha=0.5)      + RBF(length_scale=10.0) + WhiteKernel(noise_level=0.01) + Matern(),
            0.5 * RationalQuadratic(alpha=0.1)                      + RBF(length_scale=10.0) + WhiteKernel(noise_level=0.01) + Matern(nu=0.5),
            0.5 * RationalQuadratic(alpha=0.1)                      + RBF(length_scale=10.0) + WhiteKernel(noise_level=0.01) + Matern(length_scale=0.5),
            0.5 * RationalQuadratic(alpha=0.1)                      + RBF(length_scale=10.0) + WhiteKernel(noise_level=0.01) + Matern(length_scale=0.5, nu=5),
            0.5 * RationalQuadratic(alpha=0.1)                      + RBF(length_scale=10.0) + WhiteKernel(noise_level=0.01) + Matern(length_scale=5, nu=5),
        ]

    @property
    def gp(self) -> Union[GaussianProcessRegressor, List[GaussianProcessRegressor]]:
        if not hasattr(self, "_gp"):
            if not STRAT_N_GRIDS_PREDICTIONS:
                self.gp = GaussianProcessRegressor(kernel=self.kernel, n_restarts_optimizer=3)
            elif BEST_KERNEL is not None:
                self.gp = [
                    GaussianProcessRegressor(kernel=self.kernel, n_restarts_optimizer=3)
                    for _ in range(STRAT_NB_IN_GRIDS**2)
                ]
            else:
                raise ValueError("If STRAT_N_GRIDS_PREDICTIONS is enabled, there must be a BEST_KERNEL selected, but BEST_KERNEL is None.")

        return getattr(self, "_gp", None)

    @property
    def kernel(self) -> Kernel:
        if not hasattr(self, "_kernel"):
            if BEST_KERNEL is not None:
                setattr(self, "_kernel", deepcopy(self.kernels_to_try[BEST_KERNEL]))
        return getattr(self, "_kernel", None)

    @gp.setter
    def gp(self, new_gp: GaussianProcessRegressor) -> None:
        if hasattr(self, "_gp") and isinstance(self.gp, list):
            raise RuntimeError("Attempt to change the GP though it is a list of GP, which is prohibited.")
        self._gp = deepcopy(new_gp)

    @kernel.setter
    def kernel(self, new_kernel: Kernel) -> None:
        self._kernel = deepcopy(new_kernel)
        if isinstance(self.gp, list):
            raise RuntimeError("Attempt to change the kernel, but it would have aletered a list of GP, which is prohibited.")
        self.gp = GaussianProcessRegressor(kernel=self.kernel, n_restarts_optimizer=3)

    def save_kernel(self, name="kernel.npy"):
        np.save(name, self.kernel.theta)

    def load_kernel(self, name):
        theta = np.load(name)
        self.kernel = deepcopy(self.kernels_to_try[BEST_KERNEL])
        self.kernel.theta = theta

    @overload
    def get_grid_partition(
        self, x_2D: np.ndarray
    ) -> np.ndarray: ...

    @overload
    def get_grid_partition(
        self, 
        x_2D: np.ndarray, 
        grid_aera_i: int
    ) -> np.ndarray: ...

    def get_grid_partition(self, x_2D: np.ndarray) -> np.ndarray:
        """
        Partition function that takes a 2d NumPy float array and returns a mask of indice.
        :param x_2D: City_areas as a 2d NumPy float array of shape (NUM_SAMPLES, 2)
        :return: A 2d NumPy integer array of shape (NUM_SAMPLES,) which value are the corresponding cluster id
        """
        return list(map(
            grid_partition,
            x_2D
        ))

    def get_grid_partition(self, x_2D: np.ndarray, grid_aera_i: int) -> np.ndarray:
        """
        Partition function that takes a 2d NumPy float array and returns a mask of indice.
        :param x_2D: City_areas as a 2d NumPy float array of shape (NUM_SAMPLES, 2)
        :param grid_i: The grid aera to return the mask on
        :return: A 2d NumPy mask of shape (NUM_SAMPLES,) filtering on the grid_aera
        """
        return list(map(
            lambda i: grid_partition(x_2D[i]) == grid_aera_i,
            range(x_2D.shape[0])
        ))

    def create_udersampling_from_cluster(self, ground_truth: np.ndarray, train_x_2D: np.ndarray, num_samples_per_cluster: int=250) -> np.ndarray:
        """
        Create undersampling of the training data thanks to the kernel of a Gaussian Mixture Model
        :param ground_truth: Ground truth pollution levels as a 1d NumPy float array
        :param test_x_2D: city_areas as a 2d NumPy float array of shape (NUM_SAMPLES, 2)
        :num_samples_per_cluster: how many sample should we keep per cluster
        :return: A list of shape (NUM_UNDERSAMPLES,) of indices to take from the original sample
        """

        #@tom commente et explique ce que ça fait
        gmm = GaussianMixture(n_components=OPTIMAL_N_COMPONENTS, random_state=self.rng.integers(4294967295)) # The 'random_state' parameter of GaussianMixture must be an int in the range [0, 4294967295]
        cluster_assignments = gmm.fit_predict(train_x_2D, ground_truth)

        sampled_indices = []

        # ranges among the clusters, select the points corresponding and append them to sample_indices list
        # or a random selection of length num_samples_per_cluster
        for cluster_i in range(OPTIMAL_N_COMPONENTS):
            cluster_indices = np.where(cluster_assignments == cluster_i)[0]
            sampled_indices.extend(
                self.rng.choice(cluster_indices, num_samples_per_cluster, replace=False) # random selection of points
                if len(cluster_indices) > num_samples_per_cluster # constrains the length
                else cluster_indices # if the cluster length is less than num_samples_per_cluster
            )
        
        return sampled_indices

    def make_predictions(self, test_x_2D: np.ndarray, test_x_AREA: np.ndarray) -> typing.Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict the pollution concentration for a given set of city_areas.
        :param test_x_2D: city_areas as a 2d NumPy float array of shape (NUM_SAMPLES, 2)
        :param test_x_AREA: city_area info for every sample in a form of a bool array (NUM_SAMPLES,)
        :return:
            Tuple of three 1d NumPy float arrays, each of shape (NUM_SAMPLES,),
            containing your predictions, the GP posterior mean, and the GP posterior stddev (in that order)
        """

        # TODO: Use your GP to estimate the posterior mean and stddev for each city_area here
        gp_mean = np.zeros(test_x_2D.shape[0], dtype=float)
        gp_std = np.zeros(test_x_2D.shape[0], dtype=float)

        print("starting prediction")
        if STRAT_N_GRIDS_PREDICTIONS:
            # creates a mask to update the values of gp_mean and gp_std accordingly to the gp corresponding in the grid
            for i in range(1, STRAT_NB_IN_GRIDS**2+1):
                mask = self.get_grid_partition(test_x_2D, i)
                gp_mean[mask], gp_std[mask] = self.gp[i-1].predict(test_x_2D[mask], return_std=True)
        else:
            # if no grid partition then we have a global gp and predict on the whole grid
            gp_mean, gp_std = self.gp.predict(test_x_2D, return_std=True)

        # TODO: Use the GP posterior to form your predictions here
        predictions = gp_mean

        test_x_AREA = test_x_AREA.astype(bool)
        predictions[test_x_AREA] += STD_SCALE_FACTOR * gp_std[test_x_AREA]

        print("prediction done")
        return predictions, gp_mean, gp_std

    @execution_time
    def fitting_model(self, train_y: np.ndarray, train_x_2D: np.ndarray):
        """
        Fit your model on the given training data.
        :param train_x_2D: Training features as a 2d NumPy float array of shape (NUM_SAMPLES, 2)
        :param train_y: Training pollution concentrations as a 1d NumPy float array of shape (NUM_SAMPLES,)
        """

        # TODO: Fit your model here
        if LOAD_THETA:
            self.load_kernel(LOAD_THETA_FILENAME)
            return
        
        if STRAT_N_GRIDS_PREDICTIONS:
            print("Strategy grid enabled")
            # for each part of the grid fit the corresponding gp
            for i in range(1, STRAT_NB_IN_GRIDS**2+1):
                print(f"Fitting grid {i}")
                mask = self.get_grid_partition(train_x_2D, i)
                self.gp[i-1].fit(train_x_2D[mask], train_y[mask])
        else:
            sampled_indices = self.create_udersampling_from_cluster(train_y, train_x_2D, num_samples_per_cluster=250)
            print(f"Dataset of length: {len(sampled_indices)}")

            sampled_train_x_2D = train_x_2D[sampled_indices]
            sampled_train_y = train_y[sampled_indices]

            if BEST_KERNEL is None:
                print("Fitting kernels")
                best_kernel = None
                best_score = -float('inf')

                for kernel in self.kernels_to_try:

                    self._kernel = kernel
                    log_marginal_likelihood = self.gp.fit(sampled_train_x_2D, sampled_train_y).log_marginal_likelihood()

                    if log_marginal_likelihood > best_score:
                        best_score = log_marginal_likelihood
                        best_kernel = kernel

                    print(f'Score :{log_marginal_likelihood} for kernel : {kernel}')
                    print(f'Best Score: {best_score} for best kernel: {best_kernel}')

                print(f'Best kernel: {best_kernel}')
                self._kernel= best_kernel

            else:
                print("Fitting best model")
                self.gp.fit(sampled_train_x_2D, sampled_train_y)
        self.save_kernel(LOAD_THETA_FILENAME)
        print("fitting done")

# You don't have to change this function
def cost_function(ground_truth: np.ndarray, predictions: np.ndarray, AREA_idxs: np.ndarray) -> float:
    """
    Calculates the cost of a set of predictions.

    :param ground_truth: Ground truth pollution levels as a 1d NumPy float array
    :param predictions: Predicted pollution levels as a 1d NumPy float array
    :param AREA_idxs: city_area info for every sample in a form of a bool array (NUM_SAMPLES,)
    :return: Total cost of all predictions as a single float
    """
    assert ground_truth.ndim == 1 and predictions.ndim == 1 and ground_truth.shape == predictions.shape

    # Unweighted cost
    cost = (ground_truth - predictions) ** 2
    weights = np.ones_like(cost) * COST_W_NORMAL

    # Case i): underprediction
    mask = (predictions < ground_truth) & [bool(AREA_idx) for AREA_idx in AREA_idxs]
    weights[mask] = COST_W_UNDERPREDICT

    # Weigh the cost and return the average
    return np.mean(cost * weights)


# You don't have to change this function
def is_in_circle(coor, circle_coor):
    """
    Checks if a coordinate is inside a circle.
    :param coor: 2D coordinate
    :param circle_coor: 3D coordinate of the circle center and its radius
    :return: True if the coordinate is inside the circle, False otherwise
    """
    return (coor[0] - circle_coor[0])**2 + (coor[1] - circle_coor[1])**2 < circle_coor[2]**2

# You don't have to change this function 
def determine_city_area_idx(visualization_xs_2D):
    """
    Determines the city_area index for each coordinate in the visualization grid.
    :param visualization_xs_2D: 2D coordinates of the visualization grid
    :return: 1D array of city_area indexes
    """
    # Circles coordinates
    circles = np.array([[0.5488135, 0.71518937, 0.17167342],
                    [0.79915856, 0.46147936, 0.1567626 ],
                    [0.26455561, 0.77423369, 0.10298338],
                    [0.6976312,  0.06022547, 0.04015634],
                    [0.31542835, 0.36371077, 0.17985623],
                    [0.15896958, 0.11037514, 0.07244247],
                    [0.82099323, 0.09710128, 0.08136552],
                    [0.41426299, 0.0641475,  0.04442035],
                    [0.09394051, 0.5759465,  0.08729856],
                    [0.84640867, 0.69947928, 0.04568374],
                    [0.23789282, 0.934214,   0.04039037],
                    [0.82076712, 0.90884372, 0.07434012],
                    [0.09961493, 0.94530153, 0.04755969],
                    [0.88172021, 0.2724369,  0.04483477],
                    [0.9425836,  0.6339977,  0.04979664]])
    
    visualization_xs_AREA = np.zeros((visualization_xs_2D.shape[0],))

    for i,coor in enumerate(visualization_xs_2D):
        visualization_xs_AREA[i] = any([is_in_circle(coor, circ) for circ in circles])

    return visualization_xs_AREA

# You don't have to change this function
def perform_extended_evaluation(model: Model, output_dir: str = '/results'):
    """
    Visualizes the predictions of a fitted model.
    :param model: Fitted model to be visualized
    :param output_dir: Directory in which the visualizations will be stored
    """
    print('Performing extended evaluation')

    # Visualize on a uniform grid over the entire coordinate system
    grid_lat, grid_lon = np.meshgrid(
        np.linspace(0, EVALUATION_GRID_POINTS - 1, num=EVALUATION_GRID_POINTS) / EVALUATION_GRID_POINTS,
        np.linspace(0, EVALUATION_GRID_POINTS - 1, num=EVALUATION_GRID_POINTS) / EVALUATION_GRID_POINTS,
    )
    visualization_xs_2D = np.stack((grid_lon.flatten(), grid_lat.flatten()), axis=1)
    visualization_xs_AREA = determine_city_area_idx(visualization_xs_2D)
    
    # Obtain predictions, means, and stddevs over the entire map
    predictions, gp_mean, gp_stddev = model.make_predictions(visualization_xs_2D, visualization_xs_AREA)
    predictions = np.reshape(predictions, (EVALUATION_GRID_POINTS, EVALUATION_GRID_POINTS))
    gp_mean = np.reshape(gp_mean, (EVALUATION_GRID_POINTS, EVALUATION_GRID_POINTS))

    vmin, vmax = 0.0, 65.0

    # Plot the actual predictions
    fig, ax = plt.subplots()
    ax.set_title('Extended visualization of task 1')
    im = ax.imshow(predictions, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax = ax)

    # Save figure to pdf
    figure_path = os.path.join(output_dir, 'extended_evaluation.pdf')
    fig.savefig(figure_path)
    print(f'Saved extended evaluation to {figure_path}')

    plt.show()


def extract_city_area_information(train_x: np.ndarray, test_x: np.ndarray) -> typing.Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts the city_area information from the training and test features.
    :param train_x: Training features
    :param test_x: Test features
    :return: Tuple of (training features' 2D coordinates, training features' city_area information,
        test features' 2D coordinates, test features' city_area information)
    """
    train_x_2D = np.zeros((train_x.shape[0], 2), dtype=float)
    train_x_AREA = np.zeros((train_x.shape[0],), dtype=bool)
    test_x_2D = np.zeros((test_x.shape[0], 2), dtype=float)
    test_x_AREA = np.zeros((test_x.shape[0],), dtype=bool)

    #TODO: Extract the city_area information from the training and test features

    train_x_2D = train_x[:,0:2]
    train_x_AREA = train_x[:,2] == 1

    test_x_2D = test_x[:,0:2]
    test_x_AREA = test_x[:,2] == 1

    assert train_x_2D.shape[0] == train_x_AREA.shape[0] and test_x_2D.shape[0] == test_x_AREA.shape[0]
    assert train_x_2D.shape[1] == 2 and test_x_2D.shape[1] == 2
    assert train_x_AREA.ndim == 1 and test_x_AREA.ndim == 1

    return train_x_2D, train_x_AREA, test_x_2D, test_x_AREA

@execution_time
def main():
    # Load the training dateset and test features
    train_x = np.loadtxt('train_x.csv', delimiter=',', skiprows=1)
    train_y = np.loadtxt('train_y.csv', delimiter=',', skiprows=1)
    test_x = np.loadtxt('test_x.csv', delimiter=',', skiprows=1)

    # Extract the city_area information
    train_x_2D, train_x_AREA, test_x_2D, test_x_AREA = extract_city_area_information(train_x, test_x)
    # Fit the model
    print('Fitting model')
    model = Model()
    model.fitting_model(train_y,train_x_2D)

    # Predict on the test features
    print('Predicting on test features')
    predictions = model.make_predictions(test_x_2D, test_x_AREA)
    print(predictions)

    if EXTENDED_EVALUATION:
        perform_extended_evaluation(model, output_dir='.')


if __name__ == "__main__":
    main()
