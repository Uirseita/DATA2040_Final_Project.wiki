# Introduction
The purpose of this project was to extend our flight delay prediction model from DATA 1030 class. In the original project, we used various machine learning methods (such as Random Forest, AdaBoost, Extreme Random Trees, Naive Bayes, and K-NN) to predict whether a given flight would be delayed by more than 15 minutes, using data of all domestic flights from 2016-2017. However, we were not able to use the time-series aspect of the data effectively. Intuitively, knowing data about departing flights which precede a given flight should be informative, for example, when there is a computer glitch that lasts a few hours, which is a scenario not able to be captured by the previous models. Many weather data features, for instance, were not useful in the previous model, because there were not many adverse weather events that had a huge impact on delays (the most impactful were freezing rain and summer thunderstorms). However, being able to contextualize these features in a neighborhood by time could improve the performance of our model.

# Data and Preprocessing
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
We first sorted the values by date and time, since they were not ordered chronologically. After selecting certain informative features (number of seats, destination passenger count, carrier airline, distance of flight, departure time, origin temperature, origin precipitation, airplane manufacturer) for our X features, we transformed the categorical manufacturer name into a one-hot-encoded matrix. After, we fit a MinMaxScaler to standardize the values, so that there would be no vanishing or exploding gradient issues in the models.

# Model
The model

# Results
Results

# Discussion
Discussing