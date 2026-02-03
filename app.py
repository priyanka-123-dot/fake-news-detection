import pickle

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

news = input("Enter news text: ")

vector = vectorizer.transform([news])
prediction = model.predict(vector)

if prediction[0] == 1:
    print("REAL NEWS 🟢")
else:
    print("FAKE NEWS 🔴")
