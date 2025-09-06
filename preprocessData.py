import pandas as pd;
import numpy as np;
import tensorflow as tf;
import csv;

newFile = pd.read_csv("CarPrice_Assignment.csv");

def preprocessData(data, column):
    data_dummies = pd.get_dummies(data);
    print(data_dummies.shape);
    data_dummies = data_dummies.drop(columns=[column]);
    print(data_dummies.shape);

    return data_dummies;

def saveTo(data, fileName="temp.csv"):
   data.to_csv(fileName);