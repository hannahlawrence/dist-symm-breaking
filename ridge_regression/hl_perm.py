import numpy as np
import scipy.linalg
import math
import seaborn as sns, matplotlib.pyplot as plt
from tqdm import trange, tqdm
from itertools import permutations
import os
import pickle

from multi_perm import SubPermProj

# Projector object for permutation group
class PermProj:
    def __init__(self, d, d_0):
        self.d = d
        self.P = 1/d * np.ones((d,d))

    def vec(self, x):
        return self.P @ x

    def mat(self, M):
        d = self.d
        t = np.trace(M)
        s = M.sum() - t
        return t/d*np.eye(d) + s/(d*(d-1))*(np.ones((d,d)) - np.eye(d))

    def inv_non_inv_bases(self):
        d = self.d
        V_inv = np.ones((d,1)) / np.sqrt(d)

        # Start with n-1 vectors of the form e_i - e_{i+1}
        basis_candidates = np.zeros((d, d - 1))
        for i in range(d - 1):
            basis_candidates[i, i] = 1
            basis_candidates[i + 1, i] = -1
        # Orthonormalize the basis
        V_non = scipy.linalg.orth(basis_candidates)

        return V_inv, V_non

    def two_d_element(self):
        return np.array([[0,1],[1,0]])

# Projector for reflections across the first axis
class FlipProj:
    def __init__(self, d, d_0):
        self.d = d
        self.P = np.zeros((d,d)); self.P[0,0] = 1

    def vec(self, x):
        return self.P @ x

    def mat(self, M):
        M_new = np.copy(M)
        M_new[0, 1:] = 0
        M_new[1:, 0] = 0
        return M_new

    def inv_non_inv_bases(self):
        d = self.d
        V = np.eye(d)
        return V[:,[0]], V[:,1:]

    def two_d_element(self):
        return np.array([[1,0],[0,-1]])

# Constructs the parameters for a single experiment
class Params:

    def __init__(self, Proj, n, d, d_0, covar, sigma, lamb):
        self.Proj = Proj(d, d_0)    # invariance/equivariance projector
        self.n = n                  # number of samples
        self.d = d                  # dimension
        self.Sigma = None           # covariance
        self.sigma = sigma          # noise variance
        self.lamb = lamb            # ridge parameter

        V_inv, V_non = self.Proj.inv_non_inv_bases() 
        V = np.hstack((V_inv, V_non))
        d_inv = V_inv.shape[1]
        d_non = V_non.shape[1]
        assert(d_non == d - d_inv)

        self.theta = V_inv.mean(axis=-1)
        self.theta = self.theta / np.sqrt(self.theta @ self.theta)

        if covar['type'] == "identity":
            self.Sigma = np.eye(d)
        elif covar['type'] == "simple_coupling":
            d_c = covar['d_c']
            assert(d_c <= min(d_inv, d_non))
            U_coupling = (V_inv[:,:d_c] + V_non[:,:d_c]) / np.sqrt(2)
            U_white = np.linalg.svd(U_coupling)[0][:, d_c:]
            self.Sigma = covar['s_coupling'] * U_coupling @ U_coupling.T + \
                         covar['s_white'] * U_white @ U_white.T
        elif covar['type'] == "coupling":
            d_c = covar['d_c']
            assert(d_c <= min(d_inv, d_non))
            s_inv, s_non, s_c = covar['s_inv'], covar['s_non'], covar['s_c']
            self.Sigma = s_inv * V_inv @ V_inv.T + s_non * V_non @ V_non.T + \
                    s_c * (V_inv[:,:d_c] @ V_non[:,:d_c].T + V_non[:,:d_c] @ V_inv[:,:d_c].T)

def plot_vector(v, label, color):
    scale=1
    plt.quiver(*np.zeros(2), *v, angles='xy', scale_units='xy', scale=1/scale, width=0.005, headwidth=3, headlength=3, headaxislength=3, color=color)
    plt.plot([], [], color=color, label=label)

# Return the X-conditional bias and variance terms in the decomposition of
# excess risk, for a single random sample of data X and noise epsilon.
def single_trial(params, project=False, augment=False, verbose=False):
    n = params.n
    d = params.d
    theta = params.theta
    Sigma = params.Sigma
    sigma = params.sigma
    lamb = params.lamb
    P = params.Proj

    if lamb==0 and d>n:
        inv_func = np.linalg.pinv
    else:
        inv_func = np.linalg.inv

    # Simulate data
    X = np.random.multivariate_normal(np.zeros(d), Sigma, size=n)
    eps = np.random.normal(0, sigma, size=n)
    Y = X @ theta + eps

    # Estimated correlations and theta, with or without augmentations
    Sigma_x_hat = X.T @ X / n
    Sigma_yx_hat = X.T @ Y / n
    if augment:
        Sigma_x_hat = P.mat(Sigma_x_hat)
        Sigma_yx_hat = P.vec(Sigma_yx_hat)
    A = inv_func(Sigma_x_hat + lamb*np.eye(d))
    theta_hat = A @ Sigma_yx_hat

    # Invariant projection
    if project:
        theta_hat = P.vec(theta_hat)
        Sigma = P.P @ Sigma @ P.P

    bias = lamb**2 * theta.T @ A @ Sigma @ A @ theta
    if augment:
        var = sigma**2 / n * np.trace(P.P @ Sigma_x_hat @ P.P @ A @ A @ Sigma)
    else:
        var = sigma**2 / n * np.trace(Sigma_x_hat @ A @ A @ Sigma)

    if verbose:
        if d==2:
            Sigma_x_hat_aug = P.mat(Sigma_x_hat)
            Sigma_yx_hat_aug = P.vec(Sigma_yx_hat)
            A_aug = inv_func(Sigma_x_hat_aug + lamb*np.eye(d))
            theta_hat_aug = A_aug @ Sigma_yx_hat_aug

            print(f"theta = {theta}")
            print(f"theta_hat = {theta_hat}")
            print(f"theta_hat_aug = {theta_hat_aug}")
            print(f"E[theta_hat | X] = {A @ Sigma_x_hat @ theta}")
            print(f"E[theta_hat_aug | X] = {A_aug @ Sigma_x_hat_aug @ theta}")
        print(f"Var(theta_hat | X) = {sigma**2 / n * np.trace(Sigma_x_hat @ A @ A)}")
        print(f"Var(theta_hat_aug | X) = {sigma**2 / n * np.trace(Sigma_x_hat_aug @ A_aug @ A_aug)}")
        print(f"Train risk = {np.mean((X @ theta - X @ theta_hat)**2)}")
        X_new = np.random.multivariate_normal(np.zeros(d), Sigma, size=10000)
        print(f"MC test risk | X = {np.mean((X_new @ theta - X_new @ theta_hat)**2)}")
        print(f"bias | X = {bias}")
        print(f"var | X = {var}")
        if d==2:
            scatter = plt.scatter(X[:,0], X[:,1], c=Y)
            g = P.two_d_element()
            plt.scatter((X@g)[:,0], (X@g)[:,1], c=Y, alpha=0.2, label='aug data')
            plot_vector(theta, r"$\theta$", "black")
            plot_vector(theta_hat, r"$\hat{\theta}$", "blue")
            plot_vector(theta_hat_aug, r"$\hat{\theta}_{aug}$", "orange")
            plt.xlim(-1.1*np.abs(X).max(), 1.1*np.abs(X).max())
            plt.ylim(-1.1*np.abs(X).max(), 1.1*np.abs(X).max())
            cbar = plt.colorbar(scatter)
            cbar.set_label(r"$y$")
            plt.legend()
            plt.show()

    return bias, var

# Run num_trials trials for the same setting, and return the mean and std
# of excess risk, the bias term, and the variance term. (The latter two are
# correlated for finite n, which is why we also report the stats for the sum.)
def experiment(num_trials, params, project=False, augment=False, verbose=False):
    if verbose:
        single_trial(params, project=project, augment=augment, verbose=True)
    biases = np.zeros(num_trials)
    variances = np.zeros(num_trials)
    for t in trange(num_trials, leave=False):
        biases[t], variances[t] = \
            single_trial(params, project=project, augment=augment)
    risks = biases + variances
    if verbose:
        print(f"risk = {np.mean(risks)}\t± {np.std(risks)}")
        print(f"bias = {np.mean(biases)}\t± {np.std(biases)}")
        print(f"var = {np.mean(variances)}\t± {np.std(variances)}")
    return np.mean(risks), np.std(risks), np.mean(biases), np.std(biases), np.mean(variances), np.std(variances)

# Perform experiments (see above) for each value of n from n_min to n_max,
# and plot the results in 3 subplots (in the first axis of pyplot's subplots).
# The dimension of the inputs/covariates is set as a function (d_func) of n.
def sweep(Proj, num_trials, T, n_func, d_func, d_0_func, axis_func,
        covar_func, sigma, lamb, project=False, augment=False, save_dir=None, do_regression=True):
    results = {
        'risk': {'mean': np.zeros(T), 'std': np.zeros(T)},
        'bias': {'mean': np.zeros(T), 'std': np.zeros(T)},
        'var':  {'mean': np.zeros(T), 'std': np.zeros(T)}
    }
    axis_values = np.zeros(T)
    
    # Create save directory if provided
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
    
    for t in trange(T, leave=True):
        n = n_func(t)
        d = d_func(t)
        d_0 = d_0_func(t)
        covar = covar_func(t)
        axis_values[t] = axis_func(t)
        params = Params(Proj, n, d, d_0, covar, sigma, lamb)
        
        # Save covariance matrix and parameters if save_dir is provided
        if save_dir is not None:
            save_data = {
                'Sigma': params.Sigma,
                'theta': params.theta,
                'n': n,
                'd': d,
                'd_0': d_0,
                'covar': covar,
                'sigma': sigma,
                'lamb': lamb,
                'axis_value': axis_values[t],
                't': t
            }
            save_path = os.path.join(save_dir, f'params_t_{t:04d}.pkl')
            print(f'Saving to {save_path}')
            with open(save_path, 'wb') as f:
                pickle.dump(save_data, f)
        
        if do_regression:
            r, r_std, b, b_std, v, v_std = experiment(num_trials, params,
                                                    project=project, augment=augment)
            results['risk']['mean'][t] = r
            results['risk']['std'][t] = r_std
            results['bias']['mean'][t] = b
            results['bias']['std'][t] = b_std
            results['var']['mean'][t] = v
            results['var']['std'][t] = v_std
    return results, axis_values

def plot_results(results, axis_values, label):

    plt.subplot(131)
    risks, risk_stds = results['risk']['mean'], results['risk']['std']
    plt.plot(axis_values, risks, label=label)
    plt.fill_between(axis_values, risks-risk_stds, risks+risk_stds, alpha=0.2)

    plt.subplot(132)
    biases, bias_stds = results['bias']['mean'], results['bias']['std']
    plt.plot(axis_values, biases, label=label)
    plt.fill_between(axis_values, biases-bias_stds, biases+bias_stds, alpha=0.2)

    plt.subplot(133)
    variances, var_stds = results['var']['mean'], results['var']['std']
    plt.plot(axis_values, variances, label=label)
    plt.fill_between(axis_values, variances-var_stds, variances+var_stds, alpha=0.2)

def main():
    test_run = False
    Proj = SubPermProj  # choice of invariance
    num_trials = 100    # number of random X, epsilon trials per experiment
    T = 100             # number of parameter settings to sweep
    # number of samples, dimension, and dimension of invariant subspace
    N = 100 #200
    n_func = lambda t: N
    d_func = lambda t: 5*N
    d_0_func = lambda t: 2*N
    # covariance: 'coupling' or 'identity', see Params for more.
    covar_func = lambda t: (
        {
            'type': 'simple_coupling',
            'd_c': int(N/2),
            #'d_c': N,
            #'s_inv': 1,
            #'s_non': 10,
            #'s_c': ((t+1)/100) * np.sqrt(10)
            's_coupling': 1,
            's_white': (t+1)/100
        }
    )
    sigma = 0.5         # noise scale
    lamb = 0.00000001   # ridge/regularization parameter
    # variable on the x axis NOTE: make sure you check this is what you want to plot
    axis_func = lambda t: (t+1)/100
    axis_label = "$\sigma_w$"

    # Set up save directories
    data_dir = os.environ.get('DATA_DIR', '.')
    base_save_dir = os.path.join(data_dir, f'ridge_regression_params_N_{N}')
    # vanilla_save_dir = os.path.join(base_save_dir, 'vanilla')
    # augmented_save_dir = os.path.join(base_save_dir, 'augmented')
    
    # Create directories
    # os.makedirs(vanilla_save_dir, exist_ok=True)
    # os.makedirs(augmented_save_dir, exist_ok=True)

    if test_run:
        n = 1000
        d = 2
        d_0 = 1
        covar = covar_func(0)
        params = Params(Proj, n, d, d_0, covar, sigma, lamb)
        print(params.Sigma)
        single_trial(params, augment=False, verbose=True)
        return

    plt.figure()
    print("Vanilla")
    vanilla_results, axis_values = sweep(Proj, num_trials, T, n_func, d_func, d_0_func, axis_func,
            covar_func, sigma, lamb, augment=False, save_dir=base_save_dir, do_regression=False)

    #print("Projected")
    #proj_results, _ = sweep(Proj, num_trials, T, n_func, d_func, d_0_func, axis_func,
    #        covar_func, sigma, lamb, project=True, augment=False, save_dir=None)

    # print("Augmented")
    # aug_results, _ = sweep(Proj, num_trials, T, n_func, d_func, d_0_func, axis_func,
    #         covar_func, sigma, lamb, augment=True, save_dir=augmented_save_dir)

    # plot_results(vanilla_results, axis_values, label="vanilla")
    # #plot_results(proj_results, axis_values, label="projected")
    # plot_results(aug_results, axis_values, label="augmented")

    # plt.subplot(131)
    # plt.title("(Excess) risk")
    # plt.xlabel(axis_label)
    # plt.subplot(132)
    # plt.title("Risk bias")
    # plt.xlabel(axis_label)
    # plt.subplot(133)
    # plt.title("Risk variance")
    # plt.xlabel(axis_label)

    # plt.legend()
    # plt.show()

if __name__ == "__main__":
    main()
