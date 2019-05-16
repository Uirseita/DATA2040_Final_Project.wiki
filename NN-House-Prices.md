## Nakarit Devahastin Suthapreda
# Introduction
The main goal of this project is to predict house prices. This project was part of a datathon hosted by Brown University’s Data Science Initiative. The dataset that was used was one that was provided by Citizens Bank. The dataset contained over 70 variables that were collected in regards to each house. Some interesting variables included state, zip code, the value of land, number of bedrooms and bathrooms, year built, condition, number of stories, and whether the house had a sale flag in front. The information dates back 13 years and includes information for properties in the states of MA, PA, and RI. The link to the original dataset is attached here: 
https://drive.google.com/drive/u/0/folders/13JyzKDcTnEEyo2IJ6gXmPvTEVVCGS5zE
And the cleaned dataset can be accessed here:
https://drive.google.com/drive/folders/14VW2-a3BWSb_LJa1VsnMAsRkHZgPbDis?usp=sharing

This artificial neural network that was used in this project was inspired by content that was mentioned in the textbook Deep Learning with Python by François Chollet, specifically topics that were covered in Chapter 3: Getting Started with Neural Networks and Chapter 4: Fundamentals of Machine Learning. And jupyter notebooks from homework 01 from the Brown University DATA 2040 course.

# Neural Network Basics
Before I get into the details of explaining the design, processing, and results of my neural network, I wanted to go over some basics of neural networks. The different components to create a neural network include layers, input data, loss function, and the optimizer. The interactions between these various components could be seen in the diagram below.

![](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/NN_Mini_Project/Screen%20Shot%202019-05-15%20at%2015.28.40.png)

This figure illustrates that the input data X, in our case, it is a data frame containing the different variables that help determine the house price, is the beginning of running the neural network. These inputs are fed into the layers, and in turn, these layers assign weights the different variables. These weights determine which combination of variables are best at predicting house prices. Then based on these weights, our neural network gives out predictions house price predictions Y’ that is compared to the actual real house prices Y through a loss function. The loss function, or also known as the objective function, is the quantity that will be minimized during training. This loss function will depend on what Y is being predicted. If the Y being predicted is a regression problem, the loss function used would be the mean squared error (MSE). If the problem were a binary classification problem or a multi-class classification problem, the loss function used would be the cross-entropy or also known as logarithmic loss. This would then produce a loss score which would be given to the optimizer where it will determine how the network will be updated. The optimizer implements a specific variant of stochastic gradient descent (SGD). 

Our neural network uses a mean squared error loss function because we are predicting houses prices, which is a regression problem. And the neural network uses Adam as it optimizer because it combines the best properties from AdaGrad and RMSProp optimizers allowing for it to handle sparse gradients on noisy problems. The details of the exact architecture of our neural network will be discussed in detail in the neural network architecture section below. 

# Neural Network Architecture
The design of the neural network architecture was written from scratch. Before being able to input the data into the neural network models, all the non-numerical variables, all the categorical variables were one-hot encoded. This means that supposed the variable in the dataset asked if the house had a central heating unit with answers of Yes or No. Therefore the response of the variable was transformed, the responses that were Yes were changed to 1, and No was changed to 0. This would allow the input of the neural network to be in the correct format. 

	Initially, two models were created to solve this problem. The general idea for both models was that the neural network should be deep because the general trend of neural network architectures seems to be that deep and thin neural networks work better than wide and short neural networks. This could be seen from GoogLeNet (2014) and ResNet (2015). Therefore this led to the following architectures of the neural network. The code for the implementation of these two models below can be found here: 
https://github.com/Uirseita/DATA2040_Final_Project/tree/master/NN_Mini_Project
	The first model is the baseline model. It has an architecture, as seen in the diagram below.

![](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/NN_Mini_Project/Slide1.png)
![](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/NN_Mini_Project/Screen%20Shot%202019-05-15%20at%2014.09.34.png)

The first neural network model consists of 5 dense layers and 1 dropout layer. The first layer contains 512 nodes. This is then followed by a dropout layer to prevent neural networks from overfitting. This allows for the outputs of a layer under dropout are randomly subsampled. Then two dense layers with 128 nodes each, followed by 1 64 nodes dense layer, and final dense layer with 1 node to output the predicted property price. There are a total of 180,609 parameters.

As mentioned briefly before, the trend in neural network architecture is that the industry saw neural network architectures that were deep and thin tend to perform better and make better predictions. Therefore in model 2, the neural network will be designed to have fewer nodes, but a deeper network. Note that all the dense layers, except for the last one, use a ReLu activation because ReLU is linear for all positive values, and zero for all negative values. This allows it to converge faster, and the slope doesn’t plateau. It also does not suffer from the vanishing gradient problem.
	The diagram for the architecture of the second model is illustrated below.

![](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/NN_Mini_Project/Slide2.png)
![](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/NN_Mini_Project/Screen%20Shot%202019-05-15%20at%2014.09.50.png)

The second model is based on the first model, where the second model consists of 7 dense layers and 1 dropout layer. The initial layer contains 256 nodes. This is then followed by a dropout layer to prevent neural networks from overfitting. Then two dense layers with 128 nodes each, and two 64 nodes dense layers, followed by one 32 nodes dense layer, and a final dense layer with 1 node to output the predicted property price. There are a total of 108,993 parameters, which is less than that of the first model with 180,609 parameters. Note that all the dense layers, except for the last ones use a ReLu activation.

# Neural Network Processing and Results
	After training the model, I ran both models to see which one performed better. Model 1 train and validation loss was shown below. I set the model to run for 20 epochs.

![](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/NN_Mini_Project/Screen%20Shot%202019-05-15%20at%2017.18.18.png)

Model 1 shows that the training loss exponentially decreased during the first, second, and third epoch and then gradually decreased between the fourth and twentieth epoch. For validation error, the loss saw an exponential decrease during the first epoch, and then validation loss decreased slowed with some slight increases along the way, all the way until the twentieth epoch. The validation error stabilized between the 0.65 and 0.70 loss region. The first neural network model was fitted on the validation data and gave a (validation score) mean absolute error of 0.4729. This means that the average error of the predicted values compared to the actual values is 47.29%.

	Model 2 train and validation loss was shown below. I set the model to run for 20 epochs.

![](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/NN_Mini_Project/Screen%20Shot%202019-05-15%20at%2017.18.24.png)

Model 2 shows that the training loss exponentially decreased between the first and fifth epoch and then gradually decreased between the sixth and twentieth epoch. For validation error, the loss saw an exponential decrease during the first and second epoch, and then validation loss decreased slowed with some slight increases along the way, all the way until the twentieth epoch. The validation error stabilized between the 0.60 and 0.70 loss region. The second neural network model was fitted on the validation data and gave a (validation score) mean absolute error of 0.5034. This means that the average error of the predicted values compared to the actual values is 50.34%.

When comparing the first and the second neural network model, we can see that the first model has a lower mean absolute error of 47.29%, while the second neural network model has a mean absolute error of 50.34%. Therefore the first neural network model should be selected because of a lower mean absolute error score. By choosing the first model, it shows that our problem is more suited with a wider and less deep neural network architecture. To better understand if this is true, I should add more nodes in the first few layers and reduce the number of overall layers then re-train the model to compare.

#Links
Notebook (Code): https://github.com/Uirseita/DATA2040_Final_Project/blob/master/NN_Mini_Project/House_Price.ipynb

Initial Dataset:
https://drive.google.com/drive/u/0/folders/13JyzKDcTnEEyo2IJ6gXmPvTEVVCGS5zE

Cleaned Dataset:
https://drive.google.com/drive/folders/14VW2-a3BWSb_LJa1VsnMAsRkHZgPbDis?usp=sharing

