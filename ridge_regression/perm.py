import numpy as np
import math
import seaborn as sns, matplotlib.pyplot as plt
from tqdm import trange, tqdm
from itertools import permutations

# Projector object for permutation group. The vec(x) method projects vectos,
# and the mat(M) method projects matrices as linear maps (to be equivariant).
class PermProj:
    def __init__(self, d):
        self.d = d
        self.P = 1/d * np.ones((d,d))

    def vec(self, x):
        return self.P @ x

    def mat(self, M):
        d = self.d
        t = np.trace(M)
        s = M.sum() - t
        return t/d*np.eye(d) + s/(d*(d-1))*(np.ones((d,d)) - np.eye(d))

# Return the X-conditional bias and variance terms in the decomposition of
# excess risk, for a single random sample of data X and noise epsilon.
def single_trial(n, d, a, b, sigma, lamb, augment=False, P=None, verbose=False):
    theta = np.ones(d)
    v_inv = np.ones(d)
    v_non = np.zeros(d); v_non[0] = 1; #v_non[1] = -1
    Sigma = a * np.outer(v_inv, v_inv) + b * np.outer(v_non, v_non)
    X = np.random.multivariate_normal(np.zeros(d), Sigma, size=n)
    eps = np.random.normal(0, sigma, size=n)
    Y = X @ theta + eps

    Sigma_x_hat = X.T @ X / n
    Sigma_yx_hat = X.T @ Y / n
    if augment:
        Sigma_x_hat = P.mat(Sigma_x_hat)
        Sigma_yx_hat = P.vec(Sigma_yx_hat)
    A = np.linalg.inv(Sigma_x_hat + lamb*np.eye(d))
    theta_hat = A @ Sigma_yx_hat
   
    bias = lamb**2 * theta.T @ A @ Sigma @ A @ theta
    var = sigma**2 / n * np.trace(Sigma_x_hat @ A @ A @ Sigma)

    if verbose:
        #print(f"theta_hat = {theta_hat}")
        #print(f"E[theta_hat | X] = {A @ Sigma_x_hat @ theta}")
        print(f"Var(theta_hat | X) = {sigma**2 / n * np.trace(Sigma_x_hat @ A @ A)}")
        print(f"Train risk = {np.mean((X @ theta - X @ theta_hat)**2)}")
        X_new = np.random.multivariate_normal(np.zeros(d), Sigma, size=10000)
        print(f"MC test risk | X = {np.mean((X_new @ theta - X_new @ theta_hat)**2)}")
        print(f"bias | X = {bias}")
        print(f"var | X = {var}")
        sns.scatterplot(x=X[:,0], y=X[:,1], c=Y)
        plt.show()

    return bias, var

# Run num_trials experiments for the same setting, and return the mean and std
# of excess risk, the bias term, and the variance term. (The latter two are
# correlated for finite n, which is why we also report the stats for the sum.)
def experiment(num_trials, n, d, a, b, sigma, lamb,
        augment=False, P=None, verbose=False):
    biases = np.zeros(num_trials)
    variances = np.zeros(num_trials)
    if P is None:
        P = PermProj(d)
    if verbose:
        single_trial(n, d, a, b, sigma, lamb, augment=augment, P=P, verbose=True)
    for t in trange(num_trials, leave=False):
        b,v = single_trial(n, d, a, b, sigma, lamb, P=P, augment=augment)
        biases[t] = b
        variances[t] = v
    risks = biases + variances
    if verbose:
        print(f"risk = {np.mean(risks)}\t± {np.std(risks)}")
        print(f"bias = {np.mean(biases)}\t± {np.std(biases)}")
        print(f"var = {np.mean(variances)}\t± {np.std(variances)}")
    return np.mean(risks), np.std(risks), np.mean(biases), np.std(biases), np.mean(variances), np.std(variances)

# Perform experiments (see above) for each value of n from n_min to n_max,
# and plot the results in 3 subplots (in the first axis of pyplot's subplots).
# The dimension of the inputs/covariates is set as a function (d_func) of n.
def sweep_n(num_trials, n_min, n_max, d_func, a, b, sigma, lamb,
        augment=False, P=None, label=None):
    risks = np.zeros(n_max - n_min + 1)
    risk_stds = np.zeros(n_max - n_min + 1)
    biases = np.zeros(n_max - n_min + 1)
    bias_stds = np.zeros(n_max - n_min + 1)
    variances = np.zeros(n_max - n_min + 1)
    var_stds = np.zeros(n_max - n_min + 1)
    for delta_n in trange(n_max - n_min + 1, leave=True):
        n = n_min + delta_n
        d = d_func(n)
        r, r_std, b, b_std, v, v_std = experiment(num_trials, n, d, a, b,
                sigma, lamb, augment, P)
        risks[delta_n] = r
        risk_stds[delta_n] = r_std
        biases[delta_n] = b
        bias_stds[delta_n] = b_std
        variances[delta_n] = v
        var_stds[delta_n] = v_std
    plt.subplot(131)
    plt.errorbar(np.arange(n_min, n_max+1), risks, yerr=risk_stds,
            alpha=0.9, label=label)
    plt.subplot(132)
    plt.errorbar(np.arange(n_min, n_max+1), biases, yerr=bias_stds,
            alpha=0.9, label=label)
    plt.subplot(133)
    plt.errorbar(np.arange(n_min, n_max+1), variances, yerr=var_stds,
            alpha=0.9, label=label)

if __name__ == '__main__':
    num_trials = 1000   # number of random X, epsilon trials per experiment
    n_min = 4           # minimum number of samples in experiments
    n_max = 100         # maximum ...
    d_func = \
        lambda n: 2*n   # dimension of inputs/covariates as a function of n
    a = 0.001           # scaling of invariant component of covariance (all ones) 
    b = 10              # scaling of non-invariant component (1, 0, ... 0)
    sigma = 1           # noise scale
    lamb = 0.01         # ridge/regularization parameter

    plt.figure()
    print("Vanilla Ridge")
    #experiment(num_trials, n, d, a, b, sigma, lamb, augment=False, P=P)
    sweep_n(num_trials, n_min, n_max, d_func, a, b, sigma, lamb,
            augment=False, label="vanilla")
    print()

    print("Augmented Ridge")
    sweep_n(num_trials, n_min, n_max, d_func, a, b, sigma, lamb,
            augment=True, label="augmented")
    #experiment(num_trials, n, d, a, b, sigma, lamb, augment=True, P=P)

    plt.subplot(131)
    plt.title("(Excess) risk")
    plt.xlabel("n (samples)")
    plt.subplot(132)
    plt.title("Risk bias")
    plt.xlabel("n (samples)")
    plt.subplot(133)
    plt.title("Risk variance")
    plt.xlabel("n (samples)")
    plt.legend()
    plt.show()
