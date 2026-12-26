from sklearn import tree
from sklearn.metrics import accuracy_score

# [height, weight, shoe_size]
X = [[181, 80, 44], [177, 70, 43], [160, 60, 38], 
     [154, 54, 37], [166, 65, 40], [190, 90, 47], 
     [175, 64, 39], [177, 70, 40], [159, 55, 37]]
X_test = [[171, 75, 42], [181, 85, 43]]

Y = ['male', 'male', 'female', 'female', 'male', 'male', 'female', 'female',
     'female']
Y_test =[ 'male', 'male']

print('DecisionTreeClassifier')
clf = tree.DecisionTreeClassifier()
clf.fit(X,Y)
prediction = clf.predict(X_test)
print(prediction)
print(accuracy_score(Y_test, prediction))   
print("_ " * 15)

# challenge was: to find result for three more

#ExtraTreeClassifier
print('ExtraTreeClassifier')
clf = tree.ExtraTreeClassifier()
clf = clf.fit(X,Y)
prediction = clf.predict(X_test)
print(prediction)
print(accuracy_score(Y_test, prediction))   
print("_ " * 15)

#KNeighborsClassifier obtained from documentation of sklearn
#this is K NEIGHBOURS<supervised> not K means clustering 
from sklearn.neighbors import KNeighborsClassifier
print('KNeighborsClassifier')
clf = KNeighborsClassifier()
clf = clf.fit(X,Y)
prediction = clf.predict(X_test)
print(prediction)
print(accuracy_score(Y_test, prediction))   
print("_ " * 15)

# RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
print('RandomForestClassifier')
clf = RandomForestClassifier()
clf = clf.fit(X,Y)
prediction = clf.predict(X_test)
print(prediction)
print(accuracy_score(Y_test, prediction))   
print("_ " * 15)