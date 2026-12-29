# create your own bluesky account
# update username and password

from atproto import Client
from textblob import TextBlob
import csv

client = Client() # client is object, CLient class
client.login("username","password") 
# update username and password here

# update topic
response = client.app.bsky.feed.search_posts(
    {"q": "topic", "limit": 100}
)

posts = [post.record.text for post in response.posts]

for text in posts:
    print(text)
    analysis=TextBlob(text) #NLP 
    print(analysis.sentiment) #using TextBlob for sentiment analysis
    print("\n")

# update topic to whatever sentiment you are analyzing
with open("topic", mode="w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["text", "polarity", "subjectivity"])
    
    for text in posts:
        analysis = TextBlob(text)
        writer.writerow([
            text,
            f"{analysis.sentiment.polarity:.2f}",
            f"{analysis.sentiment.subjectivity:.2f}"
        ])
    
# polarity      -> positive and negative
# subjectivity  -> how factual vs opition