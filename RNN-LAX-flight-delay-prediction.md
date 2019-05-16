# Introduction
The purpose of this project was to extend our flight delay prediction model from DATA 1030 class by using recurrent neural networks (RNNs). In the original project, we used various machine learning methods (such as Random Forest, AdaBoost, Extreme Random Trees, Naive Bayes, and K-NN) to predict whether a given flight would be delayed by more than 15 minutes, using data of all domestic flights from 2016-2017. However, we were not able to use the time-series aspect of the data effectively. Intuitively, knowing data about departing flights which precede a given flight should be informative, for example, when there is a computer glitch that lasts a few hours, which is a scenario not able to be captured by the previous models. Many weather data features, for instance, were not useful in the previous model, because there were not many adverse weather events that had a huge impact on delays (the most impactful were freezing rain and summer thunderstorms). However, being able to contextualize these features in a neighborhood by time could improve the performance of our model.

# Data and Preprocessing
## Data
The data used was a subset of the 2016-2017 domestic flight data from our previous project (we just select the LAX airport for this example due to computational demands, as the entire dataset is over 6 GB, while our subset is 286 MB). Our cleaned dataset (https://www.dropbox.com/s/tx0yvl1mnn8r5h4/cleaned_LAX.csv?dl=0) was created by combining four datasets:
1. Carrier On-Time Performance Report (BTS)

This contains info such as origin, destination, date, time, tail number, delay, taxi time, etc.

2. Aircraft Tail Data (FAA)

This has information on the aircraft age, series/manufacturer, and engine type for 5344 tail numbers in the US. Web scraping via Beautiful Soup was performed to obtain this data, and there were missing/incorrect values, which had to be corrected.

3. Aircraft Seat Configurations (Planespotters)

This has information about number of seats per airplane, and was also obtained via web scraping.

4. Hourly LCD Weather Reports (NOAA)

This contains information on weather types, temperature, pressure, visibility, wind speed and direction, per airport. We matched the WBAN airport codes to merge the weather data with the BTS data.

## Preprocessing
We first sorted the values by date and time, since they were not ordered chronologically. After selecting certain informative features (number of seats, destination passenger count, carrier airline, distance of flight, departure time, origin temperature, origin precipitation, airplane manufacturer) for our X features, we transformed the categorical manufacturer name into a one-hot-encoded matrix. After, we fit a `MinMaxScaler` to standardize the values, so that there would be no vanishing or exploding gradient issues in the neural networks. 

To create the dataset to input into an RNN, we also set a `look_back`, or the number of preceding flights' data to include in the model, making our matrix of X values a 3rd order tensor, with the middle dimension equal to the value of look_back. We create a train/test split with 20% of the observations reserved for validation. After these steps, the data is ready to be input into our models, as `X_train.shape: (338717, 5, 12)` and `y_train.shape: (338717, 5)`. In our RNNs, we use the `X_test` and `y_test` in `validation_data=(X_test, y_test)` in the `model.fit()` function.

# Modelling
## Baseline
We note that 1 - mean(departure delay) = 0.768. In other words, 76.8% of flights are on-time in our data, so the most naive model would be to assume all flights are on-time, which would achieve an accuracy of 76.8%. This is a quick, but reasonable (and actually performed better than some of the previous methods we tried last semester) method to obtain a baseline.

The more sophisticated baseline we started with was a simple neural network with two dense layers of 32 units (`relu` activation and 0.2 dropout rate), with a last dense layer with `look_back` units and `softmax` activation (softmax outputs a probability between 0 and 1 for our binary classification problem, as a vector of length `look_back`). All our models were compiled with the `adam` optimizer and `binary_crossentropy` loss. This was a reasonable baseline because it only took around 1/6 of the time per epoch to train compared to the RNNs, and it was interesting to compare the dense layer NN to the RNNs.

![Figure 1: architecture of baseline NN](https://raw.githubusercontent.com/Uirseita/DATA2040_Final_Project/master/RNN_mini_project/dense_arch.PNG)
> Figure 1: architecture of baseline NN

## RNNs
Next, we proceed with the recurrent neural networks. 

RNN is designed to deal with sequential data like time-series, text sentences, gene sequences and so on. Suppose the input is of the form x1,x2,…,xn, where xn is a d-dimensional point received at the time step t. For example, in a text setting, the vector xt will contain the one-hot-encoded word at the tth time step. The key point about a sequence is that the successive words are dependent on one another. Therefore, it is helpful to receive a particular input xt only after the earlier inputs have already been received and converted into a hidden state. The traditional type of feedforward network in which all inputs feed into the first layer does not achieve this goal. Therefore, the recurrent neural network allows the input xt to interact directly with the hidden state created from the inputs at previous time stamps. 

![Figure 4: architecture of RNN #2](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/RNN_mini_project/rnn2_arch.PNG?raw=true)
> Figure 4: architecture of RNN #2, both GRU layers have 64 units

![Figure : RNN Basics]
(https://github.com/Uirseita/DATA2040_Final_Project/blob/master/RNN_mini_project/RNN figure.PNG?raw=true)
> Figure : RNN Basics


The basic architecture of the recurrent neural network is showed in the figure above. The key point is that there is an input xt at each time step, and a hidden state st that changes at each time stamp as new data points arrive. Each time step also has an output value ot For example, in a time-series setting, the output ot might be the forecasted prediction of xt+1. When used in the text setting of predicting the next word, this approach is referred to as language modeling. In some applications, we do not output ot at each time step, but only at the end of the sequence. For example, if one is trying the classify the attitude of a sentence as “positive” or “negative,” the output will occur only at the final time step.

In practice, the amount of data and the size of the hidden states required for longer sequences may increase in a way that is not realistic. There are practical issues in finding the optimum choices of parameters because of the vanishing and exploding gradient problems. As a result, specialized variants of the recurrent neural network architecture have been proposed, such as the use of LSTM and GRU. They are all designed to better seize long-term dependencies. LSTM structure is more complex than GRU. Specifically, GRU has two gates: the reset gate and the update gate, while LSTM structure has three gates: the input gate, the forget gate and the output gate. GRU has less parameters so it’s easier to converge. But LSTM usually performs better when the dataset is large.


We first try an RNN with two Gated Recurrent Units (GRU), following Cho et al. 2014 and Chung et al. 2014, who first introduce the GRU and then discuss its differences when compared to long short-term memory (LSTM) models. Compared to other RNN layer types, LSTMs and GRUs "effectively create shortcut paths that bypass multiple temporal steps. These shortcuts allow the error to be back-propagated easily without too quickly vanishing [...] as a result of passing through multiple, bounded nonlinearities, thus reducing the difficulty due to vanishing gradients" (Chung et al. 2014). 

The first RNN uses two GRUs, with 32 and 64 units, respectively, with `dropout = 0.1` and `recurrent_dropout = 0.2`, and a final dense layer with `look_back` units and softmax activation. These are reasonable starting values, and Chollet uses similar values in his textbook; we also used these on a homework assignment.

![Figure 2: architecture of RNN #1](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/RNN_mini_project/rnn1_arch.PNG?raw=true)
> Figure 2: architecture of RNN #1, first GRU has 32 units, second has 64

![Figure 3: general architecture of our GRU RNNs, but with specified changes to parameters](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/RNN_mini_project/GRU_architecture.png?raw=true)
> Figure 3: general architecture of our GRU RNNs, but with specified changes to parameters

After running the first RNN, we try increasing the units of the first layer to 64, so that the architecture is as follows. More units allow for more complex adaptations in the network, while having the risk of overfitting, and additional computational demands. By changing this value, we want to investigate whether this trade off is worth it, using these particular parameter values.

![Figure 4: architecture of RNN #2](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/RNN_mini_project/rnn2_arch.PNG?raw=true)
> Figure 4: architecture of RNN #2, both GRU layers have 64 units

Then, for RNN #3, we try making both the `dropout = 0.2`. This has the same architecture as RNN #2, but we only tweak the dropout rates to isolate our comparison. We tweak the dropout rate because dropout is used to prevent overfitting, by preventing co-adaptions on training idea via randomly dropping out units. Since the RNNs can easily overfit, we were curious to see the effects of changing this parameter.

For RNN #4, we change the `recurrent_initializer` to be `'he_normal'` instead of `'glorot_uniform'`, which is the default, Xavier uniform initializer. The reason for this change was to explore the effects of different initialization techniques on the outcomes, since neural networks are sensitive in general to initialization (ie, they can take longer to learn if the initialization scheme is poor).

For the last RNN model, RNN #5, we replace the GRU layers with LSTM layers, with 64 units and the same `dropout=0.2` and `recurrent_initializer='he_normal'` as in RNN #4.

![Figure 5: architecture of RNN #5](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/RNN_mini_project/rnn5_arch.PNG?raw=true)
> Figure 5: architecture of RNN #5, using LSTM

We used a `look_back = 5` for the RNN models, since we tried 10, but it performed worse, as we will discuss in the results section.

Code (RNN.ipynb) and trained models (as .h5) are available in the RNN_mini_project folder of this repository.

# Results
Our naive non-model, or putting all 0s for `DEP_DELAY15`, achieves 76.8% accuracy, so we definitely must improve on this result.

The first neural network, only using dense layers, achieves a validation accuracy of about 83%. This is a more reasonable accuracy for our RNNs.

![Figure 6: results of dense NN](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/RNN_mini_project/dense_results.PNG?raw=true)
> Figure 6: results of dense NN

The first four RNNs performed almost identically, achieving validation accuracies of 85%, significantly improving over the baseline model. Here are the results from RNN #4 (RNN #1, #2, #3 omitted from this wiki page, but available in the repository).

![Figure 7: results of RNN #4, roughly equivalent to RNN #1, #2, #3](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/RNN_mini_project/rnn4_results.PNG?raw=true)
> Figure 7: results of RNN #4, roughly equivalent to RNN #1, #2, #3

The last RNN, RNN #5, used LSTM instead of GRU. The performance of this model was nearly as good as the GRU models (RNN #1-#4), achieving a validation accuracy of 84.5%. While the performance of GRU vs LSTM was approximately the same, the LSTM RNN took an average of 72 seconds per epoch to train, versus 56 seconds per epoch for the first four RNNs, on an i7-4790k CPU. This is almost a 30% increase in time spent training for no performance gain.

We also tried modifying the dataset passed into the RNN (we just used RNN #1) by trying `look_back = 10` instead of `5`. Unfortunately, training time per epoch took almost twice as long, and the validation accuracy was only 79.5%, representing a significant loss in performance compared to the `look_back = 5` RNN #1.

![Figure 8: results of RNN #1 with lookback = 10](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/RNN_mini_project/10lb_acc.png?raw=true)
> Figure 8: results of RNN #1 with lookback = 10

Lastly, we compared the performance of the RNNs to a random forest model (via sklearn). Using `n_estimators = 50` and `max_depth = 50`, with an 80/20 train/test split, the random forest test accuracy score was 86.5%, which means that random forest can provide incredible results in very little time / setup. However, for more complex patterns, or additional data preprocessing (e.g. using more than LAX and adding more features which connect the flights in time series), one might expect the RNNs to outpace the random forest.

# Discussion
In conclusion, we extend our flight delay classifier from last semester, using a data set we created from four sources, to use recurrent neural networks on a subset of the data (LAX airport departures from 2016-2017). This makes sense because flight delays usually occur in waves: if there is an issue with a particular system, the other (later) flights will most likely have an issue as a result of the original problem. This is like dominos falling down, or a traffic jam being created -- they are time dependent, so looking at the neighboring states can give us extra information. This time-dependency indicates using a RNN, which is perfect for time-dependent problems, such as natural language/speech processing, financial analysis, self-driving cars, and music analysis. We use reasonable baselines and improve on these by using five different RNNs, trying GRU and LSTM, as well as different amounts of units per layer, dropout rates, and initialization algorithms. 

A good way to improve the RNNs' performances would be to use flight data from other airports, linking airports' flights with each other in the data being fed through the RNNs. This is beyond the scope of the project, but it makes sense intuitively, since flights late to depart are usually late to arrive (although most airlines leave a buffer, and can regain time during the flight), which can cause that same plane's next flight to be late departing. Therefore, an alternative subset of data to use in the RNNs would be of only a handful of tail numbers (creating a flight graph with less nodes, reducing computational demands). 