## Nakarit Devahastin Suthapreda
# Introduction
The main goal of this project is to predict house prices. This project was part of a datathon hosted by Brown University’s Data Science Initiative. The dataset that was used was one that was provided by Citizens Bank. The dataset contained over 70 variables that were collected in regards to each house. Some interesting variables included state, zip code, the value of land, number of bedrooms and bathrooms, year built, condition, number of stories, and whether the house had a sale flag in front. The information dates back 13 years and includes information for properties in the states of MA, PA, and RI. The link to the original dataset is attached here: 
https://drive.google.com/drive/u/0/folders/13JyzKDcTnEEyo2IJ6gXmPvTEVVCGS5zE
And the cleaned dataset can be accessed here:
https://drive.google.com/drive/folders/14VW2-a3BWSb_LJa1VsnMAsRkHZgPbDis?usp=sharing

This artificial neural network that was used in this project was inspired by content that was mentioned in the textbook Deep Learning with Python by François Chollet, specifically topics that were covered in Chapter 3: Getting Started with Neural Networks and Chapter 4: Fundamentals of Machine Learning. And jupyter notebooks from homework 01 from the Brown University DATA 2040 course.

# Neural Network Basics
Before I get into the details of explaining the design, processing, and results of my neural network, I wanted to go over some basics of neural networks. The different components to create a neural network include layers, input data, loss function, and the optimizer. The interactions between these different components could be seen in the diagram below.

![](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/NN_Mini_Project/Screen%20Shot%202019-05-15%20at%2015.28.40.png)

This figure illustrates that the input data X, in our case it is a data frame containing the different variables that help determine the house price, is the beginning of running the neural network. These inputs are fed into the layers and in turn, these layers assign weights the different variables. Basically, these weights determine which combination of variables are best at predicting house prices. Then based on these weights, our neural network gives out predictions house price predictions Y’ that are compared to the actual true house prices Y through a loss function. The loss function or also known as the objective function is the quantity that will be minimized during training. This loss function will depend on what Y is being predicted. If the Y being predicted is a regression problem, the loss function used would be mean squared error (MSE). If the problem was a binary classification problem or a multi-class classification problem, the loss function used would be the cross-entropy or also known as logarithmic loss. This would then produce a loss score which would be given to the optimizer where it will determine how the network will be updated. The optimizer implements a specific variant of stochastic gradient descent (SGD). 

Our neural network uses a mean squared error loss function because we predicting houses prices, which is a regression problem. And the neural network uses Adam as it optimizer because it combines the best properties from AdaGrad and RMSProp optimizers allowing for it to handle sparse gradients on noisy problems. The details of the exact architecture of our neural network will be discussed in detail in the neural network architecture section below. 

# Neural Network Architecture
Apple

# Neural Network Processing and Results
Apple

# Bibliography
Apple