from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import os

labels=[]
msgs=[]
with open("SMSSpamCollection", "r") as file:
    for str in file:
        label, msg = str.strip().split("\t",1)
        labels.append(label)
        msgs.append(msg)

train_labels=labels[:int(len(labels) * 0.8)]
train_msgs=msgs[:int(len(labels) * 0.8)]
test_label=labels[int(len(labels) * 0.8):]
test_msgs=msgs[int(len(labels) * 0.8):]

vectorizer=TfidfVectorizer()
msgs_train = vectorizer.fit_transform(train_msgs)
msgs_test = vectorizer.transform(test_msgs)

bayes_model=MultinomialNB()
bayes_model.fit(msgs_train,train_labels)
preds=bayes_model.predict(msgs_test)

print("Naive Bayes:")
print(classification_report(test_label, preds))

log_regr_model=LogisticRegression()
log_regr_model.fit(msgs_train,train_labels)
preds2=log_regr_model.predict(msgs_test)

print("Logistic Regression:")
print(classification_report(test_label, preds2))

svm_model=SVC()
svm_model.fit(msgs_train,train_labels)
preds3=svm_model.predict(msgs_test)

print("SVM:")
print(classification_report(test_label, preds3))