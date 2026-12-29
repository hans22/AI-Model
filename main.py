import sys

from ai_model.data import load_data
from ai_model.model import NaiveBayes

def main():
    model = NaiveBayes()
    model.train(load_data())
    text = " ".join(sys.argv[1:]) or "good and helpful"
    print(model.predict(text))

if __name__ == "__main__":
    main()
