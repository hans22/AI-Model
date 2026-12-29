import unittest

from ai_model.data import load_data
from ai_model.model import NaiveBayes

class ModelTest(unittest.TestCase):
    def test_predict(self):
        model = NaiveBayes()
        model.train(load_data())
        self.assertEqual(model.predict("love this great thing"), "positive")
        self.assertEqual(model.predict("awful and bad"), "negative")
