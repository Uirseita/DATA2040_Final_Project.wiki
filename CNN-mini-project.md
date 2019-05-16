# <center>DATA 2040 Final Project (CNN)</center>
Qingyu Ye

## Introduction

This CNN mini project is part of the DATA 2040 Final Project. The code could be found in my Github public repository (https://github.com/Uirseita/DATA2040_Final_Project).  
This project is a transfer learning project. The pre-trained model could be found in the blog post - https://sefiks.com/2018/09/03/face-recognition-with-facenet-in-keras/. 
This model is an image embedding model, an implementation of FaceNet. The most part of the architecture is convolutional neural networks (CNN) with inception cells with residuals. The detailed architecture is InceptionResNet-V1 (https://arxiv.org/abs/1602.07261). It takes an input of (160, 160, 3) RGB image and generates an output of a 128-dimensional vector as a vector embedding of the input image. In the 128D vector space, the vectors of images of the same person are closer to each other; the vectors of images of different persons are far away. 

CNN is designed to deal with grid-structured inputs like image data, which have spatial dependencies in local regions of the grid. It can be seen as an improvement of traditional neural network which includes some new layers to capture features based on spatial distances. It can also be used on sequential data like time series and test settings since sequences can also be seen as special cases of grid-structured inputs. A major property of image data is that it usually shows some kind of translation invariance. Convolutional neural networks can be used to perform shift-invariant classifications based on the hierarchical structure. It tends to create similar feature values from local regions with similar patterns.

![](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/CNN_mini_project/images/CNN_figure.png)

**Figure 1. The architecture of a basic CNN**

A typical CNN consists of an input layer, several convolutional layers, several Pooling layers, and the full-connected dense layers. The input layer preprocesses the raw image data. In the convolutional layers, each neuron is treated as a filter. The receptive field slides through and the filter performs calculation locally. The Pooling layers subsample the output from the convolutional layers. It can reduce the amount of data being processed but still retain useful information. It can also be regarded as image compression. In image processing, the front feature map of convolution neural network usually extracts the high and low-frequency features of the image, while the pooled feature map shows the edge features of the input image. CNN has multiple applications in image classification, object recognition, action recognition and so on.

![](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/CNN_mini_project/images/InceptionResNetv1.png)

**Figure 2. The architecture of InceptionResNet-V1**

## Model Modification and Re-training

My modification to the architecture is adding a dense layer with 512 neurons with LeakyRelu activation (α=0.1) before the dense layer with 128 neurons, and an l2 normalization layer before the dense layer to make sure the output vector has length 1. I make these modifications because if I change the convolutional part of the pre-trained model, the re-training process will take much longer. So I decided to add an extra dense layer. The normalization is to better fit the Euclidean distance of test in LFW dataset. 
The training of this image embedding model is an implementation of one-shot learning with Siamese Network (modified Notebook 2.1 in https://github.com/Golbstein/keras-face-recognition). Siamese network is parallelization of three exactly the same neural networks. A triplet of anchor, positive and negative sample is selected. These three samples are passed to the encoder, generates three output vectors. The goal of the encoder is to minimize the distance between the anchor and the positive and maximize the distance between the anchor and the negative. So a triplet loss (Equation 1) is used. 

![](https://latex.codecogs.com/png.latex?L%3D%5Csum_%7Bi%3D1%7D%5EN%20%5B%7C%5Cmathbf%7Bv%7D_i%28%5Ctext%7Banchor%7D%29-%5Cmathbf%7Bv%7D_i%28%5Ctext%7Bpositive%7D%29%7C%5E2-%5Cmathbf%7Bv%7D_i%28%5Ctext%7Banchor%7D%29-%5Cmathbf%7Bv%7D_i%28%5Ctext%7Bnegative%7D%29%7C%5E2&plus;%5Calpha%5D_&plus;)

**Equation 1. Triplet loss function**

The original training dataset is VGGFace2 (https://www.robots.ox.ac.uk/~vgg/data/vgg_face2/) which has 3.31 million faces of 9131 identities. The new training dataset I use is aligned celebrity dataset (http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) which has about 200,000 faces of over 8000 identities. The test dataset is Labeled Faces in the Wild (LFW) dataset (http://vis-www.cs.umass.edu/lfw/).  
Before training the model, I did some data preprocessing to crop faces (modified https://gist.github.com/tilfin/98bbba47fdc4ac10c4069cce5fabd834) from training images and reshape to (160, 160, 3) to fit the input shape of the model. Only the parameters in the dense layers are set to be trainable. 
I did the train test split and trained the modified model for 5 epochs. Each epoch takes about 1.5 hours. The lowest validation loss is 0.0290 in the fourth epoch (Figure 3). But the validation loss tends to increase a little starting from the second epoch. So the model is overfitting. This means the extra dense layer is redundant. 

![](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/CNN_mini_project/images/train_validation_loss.png)

**Figure 3. Train and validation loss**

## Model Testing

When testing on the LFW dataset (modified https://github.com/serengil/tensorflow-101/blob/master/python/facenet.ipynb), I wrote a function to find the best decision threshold for Euclidean distance and cosine proximity respectively. When the number of sampled pairs is 600. The best threshold for Euclidean is 0.94, the best accuracy is 0.9183 (Figure 4). The best threshold for Euclidean is 0.35, the best accuracy is 0.9168 (Figure 5). In the test result of the original pre-trained model which I did in Project One, the best accuracy is 0.98. So the modified model performed worse than the original model which also indicates the extra dense layer is redundant. When tested on all 6000 pairs using Euclidean distance as metrics, the test accuracy is 0.9028 which is also worse than the original model (0.9585). 

![](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/CNN_mini_project/images/threshold_Euclidean_distance.png)

**Figure 4. The accuracy curve and ROC curve of Euclidean distance metrics**

 ![](https://github.com/Uirseita/DATA2040_Final_Project/blob/master/CNN_mini_project/images/threshold_cosine_proximity.png)

**Figure 5. The accuracy curve and ROC curve of cosine proximity metrics**

## Summary

In conclusion, I changed the architecture of a pre-trained image embedding model, trained on a new dataset and tested on another dataset. The test performance is worse than the original model probably because of overfitting. It is also possible that the pre-trained convolutional part is not suitable for the new training dataset. If I re-train the whole model, it may perform better, but I don't have enough computational resource to do that. 
 

