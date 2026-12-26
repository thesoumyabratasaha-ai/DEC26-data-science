import inspect
from sklearn import tree #<--module name here

classes = [name for name, obj in inspect.getmembers(tree, inspect.isclass)]
print(classes)