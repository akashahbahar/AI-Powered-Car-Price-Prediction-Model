import numpy as np;
import pandas as pd;
#import tensorflow as tf;
from function import featureNormalize, plotData, pause, computeCost, gradientDescent, normalize, plotLinearFit;
#from learningCurve import learningCurve, plotLearningCurve;
#from preprocessData import preprocessData, saveTo

#PART 1 (LOAD DATA)
print("Load data ...\n");

data = pd.read_csv('car_dummies.csv');
'''newData = pd.read_csv('car_dummies.csv');

symboling_dummies = preprocessData(data['symboling'], column=1); pause(); 
saveTo(symboling_dummies);

carname_dummies = preprocessData(data['CarName'], column="audi fox"); pause();
saveTo(carname_dummies, "temp2.csv");

fueltype_dummies = preprocessData(data['fueltype'], column="diesel"); pause();
saveTo(fueltype_dummies, "temp3.csv");

aspiration_dummies = preprocessData(data['aspiration'], column="std"); pause();
saveTo(aspiration_dummies, "temp4.csv");

doornumber_dummies = preprocessData(data['doornumber'], column="two"); pause();
saveTo(doornumber_dummies, "temp5.csv");

carbody_dummies = preprocessData(data['carbody'], column="wagon"); pause();
saveTo(carbody_dummies, "temp6.csv");

drivewheel_dummies = preprocessData(data['drivewheel'], column="4wd"); pause();
saveTo(drivewheel_dummies, "temp7.csv");

engineloc_dummies = preprocessData(data['enginelocation'], column="front"); pause();
saveTo(engineloc_dummies, "temp8.csv");

enginetype_dummies = preprocessData(data['enginetype'], column="dohc"); pause();
saveTo(enginetype_dummies, "temp9.csv");

cylindernum_dummies = preprocessData(data['cylindernumber'], column="twelve"); pause();
saveTo(cylindernum_dummies, "temp10.csv");

fuelsystem_dummies = preprocessData(data['fuelsystem'], column="mpfi"); pause();
saveTo(fuelsystem_dummies, "temp11.csv");'''

#pause("Data loaded. Press enter to continue\n");


# PART 2 (SET X AND Y and PLOT DATA)
print("Set X and y ...\n");
X = data.iloc[0:205,0:188].to_numpy();
y = data.iloc[0:205,188].to_numpy();
m = X.shape[0]; n= X.shape[1];
ones = np.ones([m,1]);
#pause();

# PART 3 (ADD 1 TO DATA X);
X = np.hstack((ones, X));
print("Normalizing features...");
X = featureNormalize(X)[0]; pause("Features normalized. Press enter to continue\n");
initial_theta = np.zeros([n+1,1]);

iterations = 400;
alpha = 0.03;

# PART 4 (COMPUTE COST AND RUN GRADIENT DESCENT)
print("Compute cost with theta [0,0] ...\n");
J = computeCost(X,y,initial_theta);
print("Cost (J) = ", J);
#pause();

initial_theta = np.ones([n+1,1]);
print("Compute cost with theta [3,1] ...\n");
J = computeCost(X,y,initial_theta);
print("Cost (J) = ", J);
input("\nPress Any Key To Continue\n");

print("Run gradient descent ...\n");
theta = gradientDescent(X,y,initial_theta,alpha, iterations);
print("Theta shape = ", theta.shape);
#pause("Gradient descent done. Press enter to continue\n");

print("Cost function with theta found: ");
J = computeCost(X,y,theta);
print("Cost = ", str(J)); pause();

print("Running learning curve...");
#[error_train, error_val] = learningCurve(X, y, Xval, yval, initial_theta, iterations, alpha);
#plotLearningCurve(error_train, error_val, X);
# PART 6 (PREDICT NEW DATA)
print("Predicting...\n");
predict1 = np.array(X[102,:])@theta;
print(f"Predictions of car at row 104 is {str(predict1[0])}$."); 

predict2 = np.array(X[103,:])@theta;
print(f"Predictions of car at row 105 is {str(predict2[0])}$.");  

predict3 = np.array(X[104,:])@theta;
print(f"Predictions of car at row 106 is {str(predict3[0])}$.");  

np.savetxt('theta.csv', theta, delimiter=',')