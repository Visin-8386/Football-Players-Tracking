import pytest
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.classifier import TeamClassifier

def test_is_green():
    classifier = TeamClassifier()
    # Green color (BGR: 0, 200, 0)
    assert classifier.is_green((0, 200, 0)) == True
    # Blue color (BGR: 200, 0, 0)
    assert classifier.is_green((200, 0, 0)) == False
    # Red color (BGR: 0, 0, 200)
    assert classifier.is_green((0, 0, 200)) == False

def test_classifier_init():
    classifier = TeamClassifier()
    assert classifier.n_clusters == 3
    assert classifier.initialized == False
