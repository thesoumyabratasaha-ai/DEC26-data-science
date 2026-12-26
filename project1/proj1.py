from sklearn import tree

# [height, weight, shoe_size]
X = [[181, 80, 44], [177, 70, 43], [160, 60, 38], 
     [154, 54, 37], [166, 65, 40], [190, 90, 47], 
     [175, 64, 39], [177, 70, 40], [159, 55, 37],
     [171, 75, 42], [181, 85, 43]]

Y = ['male', 'male', 'female', 'female', 'male', 'male', 'female', 'female',
     'female', 'male', 'male']

clf = tree.DecisionTreeClassifier() # clf is an instance of DTC, tree is the module, DTClas.. is class
# *methods need paranthesis()...

clf = clf.fit(X,Y) #.fit method trains clf on dataset, takes two parameters

prediction = clf.predict([[100,82,38]])
# var to stor prediction, predict method runs the tree on the given input 

print(prediction)

#challenge was: to find result for three more
# ['BaseDecisionTree', 'DecisionTreeClassifier', 'DecisionTreeRegressor', 'ExtraTreeClassifier', 'ExtraTreeRegressor']

# BaseDecisionTree
clf2=tree.BaseDecisionTree()
clf2=clf.fit(X,Y)

#region for visualization

import matplotlib.pyplot as plt

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
#fig is the canvas, add_subplot creates area where stuff will be plotted
#1,1,1, means one row , one coloumn, one plot number

for i in range(len(X)):
    if Y[i] == 'male':
        ax.scatter(X[i][0], X[i][1], X[i][2], c='blue')
    else:
        ax.scatter(X[i][0], X[i][1], X[i][2], c='red')
#if else based plotting of points

#setting labels
ax.set_xlabel('Height')
ax.set_ylabel('Weight')
ax.set_zlabel('Shoe Size')

#prints plot
plt.show()
#endregion