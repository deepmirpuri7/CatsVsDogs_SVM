#Hello this is deep
#This is a simple program that will classify images of cats and dogs using an SVM
#download the data from https://www.kaggle.com/datasets/tongpython/cat-and-dog
#make sure to put the data the data>train folder
#IF THE LIMIT IS SET TO 2000, MAKE SURE TO ADD 1000/1000 images of cats and dogs to train the model
#this is a temporary model, you need to train each time to get an output, will work on a permanent model later
import os
import cv2
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

IMG_SIZE = 64
DATA_PATH = "data/catsdogs"
LIMIT = 2000 #i changed this to 2000 

X, y = [], []
files = os.listdir(DATA_PATH)[:LIMIT] #put a "#" infront of the limit to remove any limits

for file in tqdm(files):
    label = 0 if 'cat' in file else 1
    path = os.path.join(DATA_PATH, file)
    img = cv2.imread(path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    X.append(img.flatten())
    y.append(label)

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = SVC(kernel='linear')
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions, target_names=['Cat', 'Dog']))

def predict_image(path, model, img_size=64):
    img = cv2.imread(path)
    img = cv2.resize(img, (img_size, img_size)).flatten().reshape(1, -1)
    prediction = model.predict(img)
    return 'Dog' if prediction[0] == 1 else 'Cat'
    

print(predict_image("data/catsdogs/dog.134.jpg", model))##sample