from turtle import color
import matplotlib.pyplot as plt;
import numpy as np;
import tensorflow as tf;

def pause(arg='Press enter to continue\n'):
    input(arg);

def plotData(X,y):
    plt.scatter(X,y);
    plt.xlabel("X");
    plt.ylabel("Car price")
    plt.show();

def plotLinearFit(X,y, ori_y):
    #print(X);
    #print("\n");
    #print(y);
    plt.scatter(X, ori_y);
    plt.plot(X,y,'r');
    plt.xlabel("Years of experience");
    plt.ylabel("Salary (10,000$)")
    plt.show();

def normalize(y):
    y = np.divide(y, 10000);
    return y;

def computeCost(X, y, theta):
    m = y.size;
    #y = tf.reshape(y, [m,1]);
    #y = y.numpy();
    predictions = X@theta;
    squared_error = np.square(predictions - y);
    J = (1/(2*m)) * np.sum(squared_error);
    return J;

def gradientDescent(X, y, theta, alpha, num_iters):
    print("X shape = ", X.shape);
    print("y shape = ", y.shape);
    m = y.size;
    y = tf.reshape(y, [m,1]);
    y = y.numpy();
    J_history = np.zeros([num_iters, 1]);
    #print("Predictions shape = ", str(predictions.shape));
    #error = predictions-y;
    #print("Error shape", str(error.shape));
    for iter in range(0, num_iters):
        J_history[iter] = computeCost(X, y, theta);
        #print("\nCost = ", str(J_history[iter]));
        predictions = X@theta;
        error = predictions-y;
        theta = theta - alpha*(1/m)*(error.T@X).T;

    print("J = ", str(J_history[num_iters-1]));
    x = np.linspace(0, num_iters, J_history.size);
    plt.plot(x, J_history);
    plt.xlabel("Number of iterations");
    plt.ylabel("Cost function");
    plt.show();

    return theta;

def featureNormalize(X):
    #[m, n] = X.shape;
    #print("m = ", str(m));
    #print("n = ", str(n));
    print("X shape = ", str(X.shape));
    mX = np.mean(X, axis=0);
    mX[0] = 0;
    sX = np.std(X, axis=0);
    sX[0] = 1;
    print("mX shape = ", str(mX.shape));
    print("sX shape = ", str(sX.shape));

    newX = (X-mX)/sX;
    return newX, sX, mX;