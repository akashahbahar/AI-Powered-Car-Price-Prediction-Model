import numpy as np;
import tensorflow as tf;
import matplotlib.pyplot as plt;
from function import gradientDescent, computeCost;

def learningCurve(X, y, Xval, yval, theta, num_iters, alpha):
    m = X.shape[0];
    error_train = np.zeros([m,1]);
    error_val = np.zeros([m,1]);

    for i in range(0, m):
        Xtrain = X[0:i+1,:];
        ytrain = y[0:i+1,:];
        theta = gradientDescent(Xtrain, ytrain, theta, alpha, num_iters);
        err_train = computeCost(Xtrain, ytrain, theta);
        error_train[i,:] = err_train;
        err_val = computeCost(Xval, yval, theta);
        error_val[i,:] = err_val;

    return error_train, error_val;

def plotLearningCurve(error_train, error_val, X):
    m = X.shape[0];
    plt.plot(range(0,m), error_train, color='r');
    plt.plot(range(0, m), error_val, color='b');
    plt.xlabel("No of training examples");
    plt.ylabel("Error (J)");
    plt.title("Learning curve");
    plt.show();