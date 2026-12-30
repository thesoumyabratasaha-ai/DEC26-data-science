import numpy as np
from lightfm.datasets import fetch_movielens 
from lightfm import LightFM
from lightfm.evaluation import precision_at_k

# movielesn is a data set
data = fetch_movielens(min_rating = 4.0)
#fetch_movielens-> gives a dictionary with
# labels 'train', 'test', 'item_features', 'item_feature_labels', 'item_labels'

# models=['logistic','bpr',]
model = LightFM(loss='logistic')          #create model
# warp is a loss function both collaborative and content based (hybrid)
# a recommender sys with the loss function as warp

print('_ '*10)
print("Training started")

model.fit(data['train'], epochs=30, num_threads=1)# train model

print("Training completed")
print('_ '*10)

# epochs meaning iterations and numthread meaning using two cpu threads

def sample_recommendation(model,data, user_ids):
    
    n_users, n_items = data['train'].shape

    #generate recommendations for each user we input
    for user_id in user_ids:

        # movies a user already likes
        known_positives = data['item_labels'][data['train'].tocsr()[user_id].indices]
        
        # movies our model predicts they will like
        scores = model.predict(user_id, np.arange(n_items))
        
        #rank them in order of most liked to least
        top_items = data['item_labels'][np.argsort(-scores)]

        #print out the results
        print("User %s" % user_id)
        print("     Known positives:")

        for x in known_positives[:3]:
            print("        %s" % x)

        print("     Recommended:")

        for x in top_items[:3]:
            print("        %s" % x)
            
sample_recommendation(model, data, [3, 25, 450])     

precision = precision_at_k(model, data['test'], k=10).mean()
print("Precision@10:", precision)